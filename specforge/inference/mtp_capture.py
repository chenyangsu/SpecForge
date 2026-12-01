"""Frozen, text-only native Qwen3.5/3.6 MTP feature capture on canonical MTPDraftModel.

Reads only the native MTP and embedding weights from the target checkpoint via
SpecForge's selective TensorStore and executes canonical MTPDraftModel, never
SGLang runner internals.

Shifted capture contract:
- Row ``a`` consumes ``input_ids[a]`` and ``target_hidden[a - 1]`` with causal
  MTP attention, producing the post-final-norm MTP state predicting ``a + 1``.
- Row ``0`` is zero padding and is masked out of DMTP anchor selection.
- Position IDs follow SGLang's shifted-prefill convention (``0 .. L - 2`` for
  rows ``1 .. L - 1``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from specforge.checkpoint.formats.native.models.qwen3_5 import (
    MTP_WEIGHT_PREFIXES,
    build_native_mtp_config,
)
from specforge.checkpoint.resolve import resolve_directory
from specforge.checkpoint.target import resolve_target_tensor
from specforge.checkpoint.tensors import TensorStore
from specforge.checkpoint.weight_plan import validate_unquantized
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.layers.attention.masks import AttentionLayout, PaddingMask
from specforge.modeling.draft.layers.inputs import LayerInputs
from specforge.modeling.draft.models import MTPDraftModel

logger = logging.getLogger(__name__)

VALID_MTP_ATTENTION_BACKENDS = ("auto", "fa", "sdpa")


def _import_flash_attn_varlen() -> None:
    from flash_attn import flash_attn_varlen_func  # noqa: F401


def _select_backend(
    device: torch.device, dtype: torch.dtype, requested: str = "auto"
) -> str:
    if requested not in VALID_MTP_ATTENTION_BACKENDS:
        raise ValueError(
            f"unsupported MTP attention backend {requested!r}; "
            f"expected one of {VALID_MTP_ATTENTION_BACKENDS}"
        )
    if requested == "sdpa":
        return "sdpa"
    if requested == "fa":
        if device.type != "cuda" or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                "MTP attention backend 'fa' requires CUDA with float16 or bfloat16, "
                f"got device={device}, dtype={dtype}"
            )
        _import_flash_attn_varlen()
        return "fa"
    if device.type == "cuda" and dtype in (torch.float16, torch.bfloat16):
        try:
            _import_flash_attn_varlen()
        except Exception as exc:
            logger.warning(
                "flash_attn unavailable for FrozenMTPCapture (%s); falling back to sdpa",
                exc,
            )
            return "sdpa"
        return "fa"
    return "sdpa"


def _source_key_for_mtp_param(name: str) -> str:
    for draft_prefix, native_prefix in MTP_WEIGHT_PREFIXES:
        if name.startswith(draft_prefix):
            return native_prefix + name[len(draft_prefix) :]
    raise ValueError(f"unexpected canonical MTPDraftModel parameter: {name}")


class FrozenMTPCapture:
    """Frozen canonical MTPDraftModel producing shifted post-norm MTP features."""

    def __init__(
        self,
        model: MTPDraftModel,
        *,
        device: torch.device,
        dtype: torch.dtype,
        backend: str,
    ):
        self.model = model.eval().requires_grad_(False)
        self.device = device
        self.dtype = dtype
        self.backend = backend
        self.hidden_size = model.config.draft.hidden_size

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        device: str | torch.device,
        dtype: torch.dtype,
        cache_dir: str | Path | None = None,
        revision: str | None = None,
        backend: str = "auto",
    ) -> "FrozenMTPCapture":
        root = resolve_directory(path, cache_dir=cache_dir, revision=revision)
        raw_config = json.loads((root / "config.json").read_text(encoding="utf-8"))
        draft_config = build_native_mtp_config(raw_config)
        text_config = raw_config.get("text_config", raw_config)

        target_device = torch.device(device)
        resolved_backend = _select_backend(target_device, dtype, backend)

        # Construct on meta so the vocab lm_head is never allocated in GPU memory.
        model = MTPDraftModel(
            SpecForgeDraftConfig(draft=draft_config),
            backend=resolved_backend,
            device="meta",
            dtype=dtype,
        )
        model.lm_head = None

        store = TensorStore(root)
        refs = store.refs()
        embed_ref = resolve_target_tensor(store, text_config, "embed_tokens")

        weights = {}
        missing = []
        expected_keys = set()
        for param_name in model.state_dict():
            src_key = _source_key_for_mtp_param(param_name)
            expected_keys.add(src_key)
            ref = refs.get(src_key)
            if ref is None:
                missing.append(src_key)
                continue
            validate_unquantized(param_name, ref)
            weights[param_name] = ref.read().to(device=target_device, dtype=dtype)
        if missing:
            raise ValueError(
                f"checkpoint {root} is missing native MTP tensors: {sorted(missing)}"
            )
        unexpected = sorted(
            key for key in refs if key.startswith("mtp.") and key not in expected_keys
        )
        if unexpected:
            raise ValueError(
                f"checkpoint {root} contains unsupported native MTP tensors: "
                f"{unexpected}"
            )

        model.load_state_dict(weights, strict=True, assign=True)
        # BoundEmbedding is excluded from state_dict(); materialize and bind it directly.
        model.embed_tokens.to_empty(device=target_device)
        model.embed_tokens.load_target_weight(embed_ref.read().to(dtype=dtype))
        logger.info(
            "FrozenMTPCapture loaded from %s (device=%s, dtype=%s, backend=%s)",
            root,
            target_device,
            dtype,
            resolved_backend,
        )
        return cls(model, device=target_device, dtype=dtype, backend=resolved_backend)

    @torch.no_grad()
    def warmup(self) -> None:
        """Run one tiny forward so kernel or ABI errors fail during startup."""
        dummy_ids = torch.zeros(2, device=self.device, dtype=torch.long)
        dummy_hidden = torch.zeros(
            (2, self.hidden_size), device=self.device, dtype=self.dtype
        )
        self(dummy_ids, dummy_hidden)

    @torch.no_grad()
    def __call__(
        self, input_ids: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if input_ids.ndim != 1 or target_hidden.ndim != 2:
            raise ValueError("MTP capture expects one unpadded text sequence")
        if len(input_ids) != len(target_hidden):
            raise ValueError("MTP input_ids and target hidden lengths differ")
        if target_hidden.shape[1] != self.hidden_size:
            raise ValueError(
                f"MTP target hidden width {target_hidden.shape[1]} != {self.hidden_size}"
            )
        seq_len = len(input_ids)
        output = torch.zeros(
            (seq_len, self.hidden_size), device=self.device, dtype=self.dtype
        )
        if seq_len <= 1:
            return output

        # SGLang shifted-prefill convention: row a uses token a, target[a - 1], position a - 1.
        shifted_len = seq_len - 1
        positions = torch.arange(
            shifted_len, device=self.device, dtype=torch.long
        ).unsqueeze(0)
        valid = torch.ones((1, shifted_len), device=self.device, dtype=torch.bool)
        layout = AttentionLayout(
            query_positions=positions,
            key_positions=positions,
            visibility=PaddingMask(valid, valid),
            active_queries=valid,
        )
        layer_inputs = (LayerInputs(position_ids=positions, attention_layout=layout),)
        result = self.model(
            input_ids[1:].to(device=self.device, dtype=torch.long).unsqueeze(0),
            target_hidden[:-1].to(device=self.device, dtype=self.dtype).unsqueeze(0),
            layer_inputs,
            output_logits=False,
        )
        output[1:] = result.hidden_states[0]
        return output


__all__ = [
    "FrozenMTPCapture",
    "VALID_MTP_ATTENTION_BACKENDS",
    "build_native_mtp_config",
]
