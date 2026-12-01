"""End-to-end DMTP capture tests: FrozenMTPCapture, plugin, adapter, offline & training."""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from scripts.prepare_hidden_states import HiddenStatesGenerator
from specforge.algorithms.common.providers import OfflineCaptureLayout
from specforge.algorithms.metrics.blocks import compute_walk_accepted_length_terms
from specforge.algorithms.objectives import build_objective_model
from specforge.algorithms.objectives.inputs import (
    host_anchor_inputs,
    prepare_anchor_capacity,
    prepare_blocks,
)
from specforge.application.composition import resolve_run
from specforge.checkpoint.formats.native.models.qwen3_5 import build_native_mtp_config
from specforge.config.draft.architecture.block import ExternalFirstBlockSpec
from specforge.config.draft.architecture.dmtp import MTPFeatureSpec
from specforge.config.draft.conv import GroupedCausalConvSpec
from specforge.config.draft.layer import LayerSpec
from specforge.config.draft.norm import RMSNormSpec
from specforge.inference.adapters.server_capture import (
    ServerCaptureFailure,
    ServerCaptureSchema,
    SGLangServerCaptureAdapter,
)
from specforge.inference.capture import CaptureConfig
from specforge.inference.mtp_capture import (
    FrozenMTPCapture,
    _select_backend,
    _source_key_for_mtp_param,
)
from specforge.modeling.draft.hf_config import SpecForgeDraftConfig
from specforge.modeling.draft.models import MTPDraftModel, build_draft_model
from specforge.offline_capture import OfflineCaptureClient
from specforge.runtime.contracts import PromptTask
from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore
from tests.test_modeling.test_canonical_dmtp import model_config as dmtp_model_config
from tests.test_runtime.test_canonical_training import run_config, target_directory
from tests.test_runtime.test_server_capture import _FakeMooncakeStore, _request_specs
from tests.test_runtime.test_sglang_capture_plugin import (
    _forward_batch,
    _host_copy,
    _logits_output,
    _req,
    _runtime,
    _spec,
)

sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "plugins/sglang-spec-capture")
)
from specforge_sglang_capture.sink import SpecCaptureSink


def _dmtp_server_capture_draft():
    """DMTP draft whose mtp_features width matches target_directory's hidden_size=32."""
    draft = dmtp_model_config()
    return replace(
        draft,
        spec_config=replace(
            draft.spec_config,
            mtp_features=replace(
                draft.spec_config.mtp_features,
                hidden_size=draft.spec_config.target_features.hidden_size,
            ),
        ),
    )


def _write_synthetic_qwen35_checkpoint(
    root: Path,
    *,
    rope_parameters: dict | None = None,
    attn_output_gate: bool = True,
    seed: int = 0,
    extra_tensors: dict[str, torch.Tensor] | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Create a tiny dense Qwen3.5/3.6 native MTP checkpoint with non-zero weights."""
    hidden = 32
    vocab = 64
    intermediate = 64
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8
    text_cfg = {
        "model_type": "qwen3_5_text",
        "hidden_size": hidden,
        "vocab_size": vocab,
        "intermediate_size": intermediate,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "max_position_embeddings": 128,
        "attn_output_gate": attn_output_gate,
        "attention_dropout": 0.0,
        "mtp_num_hidden_layers": 1,
        "rope_parameters": rope_parameters
        or {
            "rope_type": "mrope",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [2, 1, 1],
            "mrope_interleaved": True,
        },
    }
    raw_cfg = {"model_type": "qwen3_5", "text_config": text_cfg}
    (root / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")

    gen = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=gen, dtype=torch.float32) * 0.25

    q_out = num_heads * head_dim * (2 if attn_output_gate else 1)
    kv_out = num_kv_heads * head_dim
    tensors = {
        "model.language_model.embed_tokens.weight": rand(vocab, hidden),
        "mtp.pre_fc_norm_embedding.weight": rand(hidden),
        "mtp.pre_fc_norm_hidden.weight": rand(hidden),
        "mtp.fc.weight": rand(hidden, 2 * hidden),
        "mtp.layers.0.input_layernorm.weight": rand(hidden),
        "mtp.layers.0.self_attn.q_proj.weight": rand(q_out, hidden),
        "mtp.layers.0.self_attn.k_proj.weight": rand(kv_out, hidden),
        "mtp.layers.0.self_attn.v_proj.weight": rand(kv_out, hidden),
        "mtp.layers.0.self_attn.o_proj.weight": rand(hidden, num_heads * head_dim),
        "mtp.layers.0.self_attn.q_norm.weight": rand(head_dim),
        "mtp.layers.0.self_attn.k_norm.weight": rand(head_dim),
        "mtp.layers.0.post_attention_layernorm.weight": rand(hidden),
        "mtp.layers.0.mlp.gate_proj.weight": rand(intermediate, hidden),
        "mtp.layers.0.mlp.up_proj.weight": rand(intermediate, hidden),
        "mtp.layers.0.mlp.down_proj.weight": rand(hidden, intermediate),
        "mtp.norm.weight": rand(hidden),
    }
    if extra_tensors:
        tensors.update(extra_tensors)
    save_file(tensors, str(root / "model.safetensors"))
    return raw_cfg, tensors


def _rmsnorm_plus_one(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    x_fp32 = x.float()
    rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x_fp32 * rms * (1.0 + weight.float())


def _apply_half_split_rope(
    x: torch.Tensor, positions: torch.Tensor, *, theta: float, partial_factor: float
) -> torch.Tensor:
    """Independent half-split (NeoX) partial RoPE in float32 for text positions."""
    head_dim = x.shape[-1]
    rot_dim = int(head_dim * partial_factor)
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rot_dim, 2, dtype=torch.float32) / rot_dim)
    )
    freqs = torch.outer(positions.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos()[None, :, :]  # [1, L, rot_dim]
    sin = emb.sin()[None, :, :]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    half = rot_dim // 2
    rotated = torch.cat((-x_rot[..., half:], x_rot[..., :half]), dim=-1)
    return torch.cat((x_rot * cos + rotated * sin, x_pass), dim=-1)


def _reference_qwen35_mtp(
    tensors: dict[str, torch.Tensor],
    raw_cfg: dict,
    input_ids: torch.Tensor,
    target_hidden: torch.Tensor,
) -> torch.Tensor:
    """Independent fp32 reference for shifted Qwen3.5/3.6 native MTP capture."""
    text = raw_cfg["text_config"]
    hidden_size = int(text["hidden_size"])
    eps = float(text["rms_norm_eps"])
    num_heads = int(text["num_attention_heads"])
    num_kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    gated = bool(text["attn_output_gate"])
    rope = text["rope_parameters"]
    theta = float(rope["rope_theta"])
    partial = float(rope["partial_rotary_factor"])

    seq_len = len(input_ids)
    out = torch.zeros((seq_len, hidden_size), dtype=torch.float32)
    if seq_len <= 1:
        return out

    # Shifted inputs: row a consumes token a, target_hidden[a - 1], position a - 1.
    shifted_len = seq_len - 1
    emb = F.embedding(
        input_ids[1:].long(),
        tensors["model.language_model.embed_tokens.weight"].float(),
    )
    hid = target_hidden[:-1].float()
    norm_emb = _rmsnorm_plus_one(emb, tensors["mtp.pre_fc_norm_embedding.weight"], eps)
    norm_hid = _rmsnorm_plus_one(hid, tensors["mtp.pre_fc_norm_hidden.weight"], eps)
    h = F.linear(
        torch.cat((norm_emb, norm_hid), dim=-1), tensors["mtp.fc.weight"].float()
    )

    # Attention sublayer
    residual = h
    x = _rmsnorm_plus_one(h, tensors["mtp.layers.0.input_layernorm.weight"], eps)
    q_all = F.linear(x, tensors["mtp.layers.0.self_attn.q_proj.weight"].float())
    q_all = q_all.view(shifted_len, num_heads, head_dim * (2 if gated else 1))
    if gated:
        q, gate = q_all.chunk(2, dim=-1)
        gate = gate.reshape(shifted_len, num_heads * head_dim)
    else:
        q, gate = q_all, None
    q = q.transpose(0, 1)  # [H, L, D]
    k = (
        F.linear(x, tensors["mtp.layers.0.self_attn.k_proj.weight"].float())
        .view(shifted_len, num_kv_heads, head_dim)
        .transpose(0, 1)
    )
    v = (
        F.linear(x, tensors["mtp.layers.0.self_attn.v_proj.weight"].float())
        .view(shifted_len, num_kv_heads, head_dim)
        .transpose(0, 1)
    )
    q = _rmsnorm_plus_one(q, tensors["mtp.layers.0.self_attn.q_norm.weight"], eps)
    k = _rmsnorm_plus_one(k, tensors["mtp.layers.0.self_attn.k_norm.weight"], eps)
    positions = torch.arange(shifted_len, dtype=torch.long)
    q = _apply_half_split_rope(q, positions, theta=theta, partial_factor=partial)
    k = _apply_half_split_rope(k, positions, theta=theta, partial_factor=partial)
    repeat = num_heads // num_kv_heads
    k = k.repeat_interleave(repeat, dim=0)
    v = v.repeat_interleave(repeat, dim=0)
    scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(head_dim)
    causal = torch.triu(torch.ones((shifted_len, shifted_len), dtype=torch.bool), 1)
    scores = scores.masked_fill(causal[None], float("-inf"))
    attn = torch.matmul(F.softmax(scores, dim=-1), v)
    attn = attn.transpose(0, 1).reshape(shifted_len, num_heads * head_dim)
    if gate is not None:
        attn = attn * torch.sigmoid(gate)
    h = residual + F.linear(
        attn, tensors["mtp.layers.0.self_attn.o_proj.weight"].float()
    )

    # MLP sublayer
    residual = h
    x = _rmsnorm_plus_one(
        h, tensors["mtp.layers.0.post_attention_layernorm.weight"], eps
    )
    gate_act = F.silu(F.linear(x, tensors["mtp.layers.0.mlp.gate_proj.weight"].float()))
    up_act = F.linear(x, tensors["mtp.layers.0.mlp.up_proj.weight"].float())
    h = residual + F.linear(
        gate_act * up_act, tensors["mtp.layers.0.mlp.down_proj.weight"].float()
    )

    out[1:] = _rmsnorm_plus_one(h, tensors["mtp.norm.weight"], eps)
    return out


class FrozenMTPCaptureTest(unittest.TestCase):
    def test_matches_independent_fp32_reference_across_gates_and_ropes(self):
        rope_cases = (
            {
                "rope_type": "mrope",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
            },
            {
                "rope_type": "mrope",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
                "mrope_section": [1, 1, 0],
                "mrope_interleaved": False,
            },
            {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.5,
            },
        )
        for attn_output_gate in (True, False):
            for rope in rope_cases:
                with (
                    self.subTest(gate=attn_output_gate, rope=rope["rope_type"]),
                    tempfile.TemporaryDirectory() as tmp,
                ):
                    root = Path(tmp)
                    raw_cfg, tensors = _write_synthetic_qwen35_checkpoint(
                        root,
                        rope_parameters=rope,
                        attn_output_gate=attn_output_gate,
                        seed=13,
                    )
                    capture = FrozenMTPCapture.from_pretrained(
                        root, device="cpu", dtype=torch.float32
                    )
                    self.assertIsNone(capture.model.lm_head)
                    self.assertEqual(capture.backend, "sdpa")
                    capture.warmup()
                    ids = torch.tensor([3, 7, 11, 15, 19, 23], dtype=torch.long)
                    hidden = torch.randn(len(ids), 32, dtype=torch.float32)
                    expected = _reference_qwen35_mtp(tensors, raw_cfg, ids, hidden)
                    actual = capture(ids, hidden)
                    self.assertTrue(torch.equal(actual[0], torch.zeros(32)))
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

                    # Causal invariance: prefix of length n must match actual[n - 1].
                    for n in (2, 4, len(ids)):
                        prefix = capture(ids[:n], hidden[:n])
                        torch.testing.assert_close(
                            prefix[-1], actual[n - 1], atol=1e-5, rtol=1e-5
                        )
                    self.assertTrue(
                        torch.equal(capture(ids[:1], hidden[:1]), torch.zeros(1, 32))
                    )

    def test_reference_catches_alignment_and_weight_mapping_mutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_cfg, tensors = _write_synthetic_qwen35_checkpoint(root, seed=21)
            capture = FrozenMTPCapture.from_pretrained(
                root, device="cpu", dtype=torch.float32
            )
            ids = torch.tensor([2, 9, 17, 25, 33, 41], dtype=torch.long)
            hidden = torch.randn(len(ids), 32, dtype=torch.float32)
            reference = _reference_qwen35_mtp(tensors, raw_cfg, ids, hidden)
            torch.testing.assert_close(
                capture(ids, hidden), reference, atol=1e-5, rtol=1e-5
            )

            # Mutated token alignment (ids[a - 1] instead of ids[a]) fails loudly.
            bad_token_shift = torch.cat((ids[:1], ids[:-1]))
            self.assertGreater(
                (capture(bad_token_shift, hidden) - reference).abs().max().item(), 1e-2
            )
            # Mutated hidden alignment (hidden[a] instead of hidden[a - 1]) fails loudly.
            bad_hidden_shift = torch.cat((hidden[1:], hidden[-1:]))
            self.assertGreater(
                (capture(ids, bad_hidden_shift) - reference).abs().max().item(), 1e-2
            )

            # Swapping any semantically paired native weights breaks agreement.
            swaps = (
                ("mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_hidden.weight"),
                (
                    "mtp.layers.0.mlp.gate_proj.weight",
                    "mtp.layers.0.mlp.up_proj.weight",
                ),
                (
                    "mtp.layers.0.self_attn.k_proj.weight",
                    "mtp.layers.0.self_attn.v_proj.weight",
                ),
                (
                    "mtp.layers.0.input_layernorm.weight",
                    "mtp.layers.0.post_attention_layernorm.weight",
                ),
            )
            for first, second in swaps:
                with self.subTest(swap=(first, second)):
                    mutated = dict(tensors)
                    mutated[first], mutated[second] = tensors[second], tensors[first]
                    mut_dir = root / f"swap_{first}_{second}".replace(".", "_")
                    mut_dir.mkdir()
                    (mut_dir / "config.json").write_text(
                        json.dumps(raw_cfg), encoding="utf-8"
                    )
                    save_file(mutated, str(mut_dir / "model.safetensors"))
                    mutated_cap = FrozenMTPCapture.from_pretrained(
                        mut_dir, device="cpu", dtype=torch.float32
                    )
                    self.assertGreater(
                        (mutated_cap(ids, hidden) - reference).abs().max().item(),
                        1e-2,
                    )

    def test_real_qwen3_5_4b_fixture_keys_and_shapes_match_loader(self):
        fixture_dir = Path(__file__).resolve().parents[1] / "fixtures/native/qwen3_5_4b"
        raw_cfg = json.loads((fixture_dir / "config.json").read_text(encoding="utf-8"))
        headers = json.loads((fixture_dir / "headers.json").read_text(encoding="utf-8"))
        draft_cfg = build_native_mtp_config(raw_cfg)
        model = MTPDraftModel(
            SpecForgeDraftConfig(draft=draft_cfg),
            backend="sdpa",
            device="meta",
            dtype=torch.bfloat16,
        )
        model.lm_head = None

        mapped = {
            _source_key_for_mtp_param(name): list(param.shape)
            for name, param in model.state_dict().items()
        }
        fixture_mtp = {
            key: meta["shape"]
            for key, meta in headers.items()
            if key.startswith("mtp.")
        }
        self.assertEqual(len(fixture_mtp), 15)
        self.assertEqual(mapped, fixture_mtp)
        self.assertEqual(
            headers["model.language_model.embed_tokens.weight"]["shape"],
            [draft_cfg.vocab_size, draft_cfg.hidden_size],
        )

    def test_rejects_unexpected_extra_mtp_tensors_and_non_causal_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_qwen35_checkpoint(
                root,
                extra_tensors={"mtp.layers.1.input_layernorm.weight": torch.ones(32)},
            )
            with self.assertRaisesRegex(ValueError, "unsupported native MTP tensors"):
                FrozenMTPCapture.from_pretrained(
                    root, device="cpu", dtype=torch.float32
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for FA2 check")
    def test_cuda_bfloat16_matches_cpu_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_cfg, tensors = _write_synthetic_qwen35_checkpoint(root, seed=7)
            cuda_cap = FrozenMTPCapture.from_pretrained(
                root, device="cuda:0", dtype=torch.bfloat16
            )
            cuda_cap.warmup()
            ids = torch.tensor([3, 7, 11, 15, 19, 23], dtype=torch.long)
            hidden = torch.randn(len(ids), 32, dtype=torch.float32)
            expected = _reference_qwen35_mtp(tensors, raw_cfg, ids, hidden)
            actual = cuda_cap(
                ids.cuda(), hidden.to(device="cuda:0", dtype=torch.bfloat16)
            )
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(actual[0].cpu(), torch.zeros(32, dtype=torch.bfloat16))
            )
            torch.testing.assert_close(
                actual.float().cpu(), expected, atol=5e-2, rtol=5e-2
            )

    def test_attention_backend_selection_and_cache_revision_forwarding(self):
        self.assertEqual(
            _select_backend(torch.device("cpu"), torch.float32, "auto"), "sdpa"
        )
        self.assertEqual(
            _select_backend(torch.device("cpu"), torch.float32, "sdpa"), "sdpa"
        )
        with self.assertRaisesRegex(ValueError, "unsupported MTP attention backend"):
            _select_backend(torch.device("cpu"), torch.float32, "bogus")
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            _select_backend(torch.device("cpu"), torch.float32, "fa")
        with (
            patch(
                "specforge.inference.mtp_capture._import_flash_attn_varlen",
                side_effect=ImportError("broken ABI"),
            ),
            self.assertLogs("specforge.inference.mtp_capture", level="WARNING"),
        ):
            self.assertEqual(
                _select_backend(torch.device("cuda:0"), torch.bfloat16, "auto"),
                "sdpa",
            )
        with patch(
            "specforge.inference.mtp_capture._import_flash_attn_varlen",
            side_effect=ImportError("broken ABI"),
        ):
            with self.assertRaisesRegex(ImportError, "broken ABI"):
                _select_backend(torch.device("cuda:0"), torch.bfloat16, "fa")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_synthetic_qwen35_checkpoint(root)
            with patch(
                "specforge.inference.mtp_capture.resolve_directory", return_value=root
            ) as resolve:
                cap = FrozenMTPCapture.from_pretrained(
                    "org/qwen3.6-27b",
                    device="cpu",
                    dtype=torch.float32,
                    cache_dir="/tmp/hf-cache",
                    revision="rev-123",
                    backend="sdpa",
                )
            resolve.assert_called_once_with(
                "org/qwen3.6-27b", cache_dir="/tmp/hf-cache", revision="rev-123"
            )
            self.assertEqual(cap.backend, "sdpa")

    def test_rejects_unsupported_native_configs(self):
        base = {
            "text_config": {
                "model_type": "qwen3_5_text",
                "hidden_size": 32,
                "vocab_size": 64,
                "intermediate_size": 64,
                "hidden_act": "silu",
                "rms_norm_eps": 1e-6,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "max_position_embeddings": 128,
                "attn_output_gate": True,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                },
            }
        }
        cases = [
            {"quantization_config": {"quant_method": "fp8"}},
            {"text_config": {**base["text_config"], "num_experts": 8}},
            {"text_config": {**base["text_config"], "mtp_num_hidden_layers": 2}},
            {
                "text_config": {
                    **base["text_config"],
                    "mtp_use_dedicated_embeddings": True,
                }
            },
            {"text_config": {**base["text_config"], "model_type": "llama"}},
            {"text_config": {**base["text_config"], "is_causal": False}},
        ]
        for override in cases:
            cfg = {**base, **override}
            with self.assertRaises(ValueError):
                build_native_mtp_config(cfg)


class DMTPCapturePluginTest(unittest.TestCase):
    def test_sink_publishes_mtp_feature(self):
        from tests.test_runtime.test_sglang_capture_plugin_sink import _BufferStore

        sink = SpecCaptureSink([1])
        self.addCleanup(sink._executor.shutdown)
        store = _BufferStore()
        spec = _spec("s")
        spec["features"] = {"mtp_hidden": "mtp_hidden_states"}
        hidden = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        with patch.object(sink, "_connect", return_value=store):
            result = sink.put_samples([(spec, None, None, hidden)])[0]
        self.assertEqual(result["features"]["mtp_hidden_states"]["shape"], [1, 3, 4])
        self.assertEqual(next(iter(store.values.values())), hidden.numpy().tobytes())

    def test_mixed_requests_keep_mtp_rows_and_copy_ownership(self):
        runtime = _runtime()
        calls = []

        def teacher(ids, hidden):
            calls.append(ids.clone())
            return hidden + 100

        runtime.mtp_capture = teacher
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("normal", 2), _req("dmtp", 3, spec)])
        logits = _logits_output(5)
        output = runtime.observer.after_forward(
            batch, _forward_batch([2, 3]), logits, can_run_graph=True
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].tolist(), [0, 1, 2])
        expected = logits.last_hidden_states[2:].clone() + 100
        logits.last_hidden_states.zero_()
        output.copy_to_host(_host_copy).consume(batch, [])
        samples, _ = runtime.sink.submissions[0]
        torch.testing.assert_close(samples[0][3], expected)

    def test_mtp_forward_exception_isolated_to_failing_request(self):
        runtime = _runtime()

        def flaky(ids, hidden):
            if len(ids) == 3:
                raise RuntimeError("simulated CUDA OOM")
            return hidden + 7

        runtime.mtp_capture = flaky
        bad_spec = _spec("bad")
        bad_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        ok_spec = _spec("ok")
        ok_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("bad", 3, bad_spec), _req("ok", 2, ok_spec)])
        logits = _logits_output(5)
        expected_ok = logits.last_hidden_states[3:].clone() + 7
        with self.assertLogs("specforge_sglang_capture.capture", level="ERROR"):
            output = runtime.observer.after_forward(
                batch, _forward_batch([3, 2]), logits, can_run_graph=False
            )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("simulated CUDA OOM", runtime.results["bad"]["error"])
        self.assertEqual(len(runtime.sink.submissions), 1)
        samples, _ = runtime.sink.submissions[0]
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0][0]["sample_id"], "ok")
        torch.testing.assert_close(samples[0][3], expected_ok)

    def test_mtp_oom_is_isolated_while_programming_errors_propagate(self):
        runtime = _runtime()

        def oom_on_first(ids, hidden):
            if ids.numel() == 3:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return hidden + 5

        runtime.mtp_capture = oom_on_first
        bad_spec = _spec("bad")
        bad_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        ok_spec = _spec("ok")
        ok_spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("bad", 3, bad_spec), _req("ok", 2, ok_spec)])
        with self.assertLogs("specforge_sglang_capture.capture", level="ERROR"):
            output = runtime.observer.after_forward(
                batch, _forward_batch([3, 2]), _logits_output(5), can_run_graph=False
            )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("CUDA out of memory", runtime.results["bad"]["error"])
        self.assertEqual(len(runtime.sink.submissions), 1)
        self.assertEqual(runtime.sink.submissions[0][0][0][0]["sample_id"], "ok")

        runtime_bug = _runtime()
        runtime_bug.mtp_capture = lambda ids, hidden: (_ for _ in ()).throw(
            TypeError("bug")
        )
        spec = _spec("req")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        with self.assertRaises(TypeError):
            runtime_bug.observer.after_forward(
                SimpleNamespace(reqs=[_req("req", 2, spec)]),
                _forward_batch([2]),
                _logits_output(2),
                can_run_graph=False,
            )

    def test_missing_mtp_capability_and_multimodal_fail_request(self):
        runtime = _runtime()
        spec = _spec("dmtp")
        spec["features"]["mtp_hidden"] = "mtp_hidden_states"
        batch = SimpleNamespace(reqs=[_req("dmtp", 3, spec)])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("mtp_hidden", str(runtime.results["dmtp"]))
        self.assertEqual(runtime.sink.submissions, [])

        # Multimodal request is rejected even when mtp_capture is loaded.
        runtime.results.clear()
        runtime.mtp_capture = lambda ids, hidden: hidden
        mm_req = _req("mm", 3, spec)
        mm_req.multimodal_inputs = {"images": ["fake"]}
        batch = SimpleNamespace(reqs=[mm_req])
        output = runtime.observer.after_forward(
            batch, _forward_batch([3]), _logits_output(3), can_run_graph=False
        )
        output.copy_to_host(_host_copy).consume(batch, [])
        self.assertIn("text-only", str(runtime.results["mm"]))
        self.assertEqual(runtime.sink.submissions, [])

    def test_install_uses_boolean_env_forwards_download_dir_revision_and_warms_up(self):
        import os

        import specforge_sglang_capture as plugin
        from specforge_sglang_capture import capture as plugin_capture

        class _Mode:
            NULL = "null"

        def _fake_sglang_modules(attn_tp_rank):
            disagg_mod = types.ModuleType("sglang.srt.disaggregation.mode")
            disagg_mod.DisaggregationMode = _Mode
            rt_mod = types.ModuleType("sglang.srt.runtime_context")
            rt_mod.get_exec = lambda: SimpleNamespace(
                features=SimpleNamespace(
                    aux_hidden_state_capture="dflash",
                    return_hidden_states_mode="full",
                    return_aux_hidden_state_layer_ids=[1],
                )
            )
            rt_mod.get_parallel = lambda: SimpleNamespace(attn_tp_rank=attn_tp_rank)
            rt_mod.get_schedule = lambda: SimpleNamespace(chunked_prefill_size=-1)
            return {
                "sglang": types.ModuleType("sglang"),
                "sglang.srt": types.ModuleType("sglang.srt"),
                "sglang.srt.disaggregation": types.ModuleType(
                    "sglang.srt.disaggregation"
                ),
                "sglang.srt.disaggregation.mode": disagg_mod,
                "sglang.srt.runtime_context": rt_mod,
            }

        class _Runner:
            forward_observer = None

            def __init__(self, model_path, revision=None):
                self.model_config = SimpleNamespace(
                    model_path=model_path, revision=revision
                )
                self.device = torch.device("cpu")
                self.dtype = torch.float32

        def _scheduler(model_path, *, download_dir=None, revision=None):
            return SimpleNamespace(
                disaggregation_mode=_Mode.NULL,
                server_args=SimpleNamespace(download_dir=download_dir),
                tp_worker=SimpleNamespace(model_runner=_Runner(model_path, revision)),
                defer_response=lambda *a, **k: None,
                output_streamer=SimpleNamespace(spec_capture_results=None),
            )

        # Non-writer TP rank skips loading FrozenMTPCapture while recording enabled flag.
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=1)),
            patch.dict("os.environ", {"SPECFORGE_SPEC_CAPTURE_MTP": "1"}),
            patch(
                "specforge.inference.mtp_capture.FrozenMTPCapture.from_pretrained",
                side_effect=AssertionError("non-writer must not load MTP"),
            ),
        ):
            non_writer_sched = _scheduler("/tmp/target")
            rt = plugin_capture.install(non_writer_sched)
            self.addCleanup(rt.sink._executor.shutdown)
            self.assertIsNone(rt.mtp_capture)
            self.assertTrue(rt.mtp_hidden_enabled)

        warmed = []

        class _FakeCapture:
            backend = "sdpa"

            def warmup(self):
                warmed.append(True)

        sentinel = _FakeCapture()
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=0)),
            patch.dict(
                "os.environ",
                {
                    "SPECFORGE_SPEC_CAPTURE_MTP": "1",
                    "SPECFORGE_MTP_ATTENTION_BACKEND": "sdpa",
                },
            ),
            patch(
                "specforge.inference.mtp_capture.FrozenMTPCapture.from_pretrained",
                return_value=sentinel,
            ) as loader,
        ):
            sched = _scheduler(
                "org/target", download_dir="/cache/hf", revision="abc123"
            )
            rt = plugin_capture.install(sched)
            self.addCleanup(rt.sink._executor.shutdown)
            self.assertIs(rt.mtp_capture, sentinel)
            self.assertEqual(warmed, [True])
            loader.assert_called_once_with(
                "org/target",
                device=torch.device("cpu"),
                dtype=torch.float32,
                cache_dir="/cache/hf",
                revision="abc123",
                backend="sdpa",
            )

        # /server_info reads from runtime state, not os.environ.
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("SPECFORGE_SPEC_CAPTURE_MTP", None)
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, sched)
            self.assertIs(state.internal_state["spec_capture_mtp_hidden"], True)
            self.assertEqual(
                state.internal_state["spec_capture_mtp_attention_backend"], "sdpa"
            )

        # A runtime installed without SPECFORGE_SPEC_CAPTURE_MTP does not advertise it
        # even if the environment variable is later mutated.
        with (
            patch.dict(sys.modules, _fake_sglang_modules(attn_tp_rank=0)),
            patch.dict("os.environ", {"SPECFORGE_SPEC_CAPTURE_MTP": "0"}),
        ):
            plain_sched = _scheduler("/tmp/target")
            plain_rt = plugin_capture.install(plain_sched)
            self.addCleanup(plain_rt.sink._executor.shutdown)
        with patch.dict("os.environ", {"SPECFORGE_SPEC_CAPTURE_MTP": "1"}):
            state = SimpleNamespace(internal_state={})
            plugin._capture_internal_state(state, plain_sched)
            self.assertNotIn("spec_capture_mtp_hidden", state.internal_state)
            self.assertNotIn("spec_capture_mtp_attention_backend", state.internal_state)


class DMTPAdapterAndOfflinePipelineTest(unittest.TestCase):
    def test_adapter_validates_capability_repeatedly_and_under_explicit_plugin(self):
        backend = _FakeMooncakeStore()
        store = MooncakeFeatureStore(
            store=backend,
            store_id="dmtp-test",
            receive_buffers="pageable",
            retain_on_release=False,
        )
        schema = ServerCaptureSchema(
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(
                ("input_ids", "input_ids", ()),
                ("loss_mask", "loss_mask", ()),
            ),
            mtp_hidden_feature="mtp_hidden_states",
        )
        capture = CaptureConfig.from_strategy(
            required_features=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "mtp_hidden_states",
            ),
            aux_hidden_state_layer_ids=(1,),
            target_repr=None,
            target_hidden_size=4,
            mtp_hidden_size=4,
        )
        task = PromptTask(
            task_id="t0",
            run_id="r",
            source_id="src",
            payload={"input_ids": [1, 2, 3], "loss_mask": [0, 1, 1]},
            max_length=3,
        )
        no_mtp_info = {"internal_states": [{"spec_capture_backend": "plugin"}]}
        mtp_info = {
            "internal_states": [
                {"spec_capture_backend": "plugin", "spec_capture_mtp_hidden": True}
            ]
        }

        # T1: auto adapter does not mutate server_capture on failure; 2nd call still fails.
        post_calls = []
        auto_adapter = SGLangServerCaptureAdapter(
            "http://capture",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="auto",
            server_info_fn=lambda *_: no_mtp_info,
            post_fn=lambda *a, **k: post_calls.append(a),
        )
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "SPECFORGE_SPEC_CAPTURE_MTP=1"):
                auto_adapter.produce_refs([task], capture=capture)
        self.assertEqual(auto_adapter.server_capture, "auto")
        self.assertEqual(post_calls, [])

        # T1: explicit server_capture="plugin" also checks /server_info before /generate.
        plugin_adapter = SGLangServerCaptureAdapter(
            "http://capture",
            store,
            run_id="r",
            algorithm="dflash",
            schema=schema,
            server_capture="plugin",
            server_info_fn=lambda *_: no_mtp_info,
            post_fn=lambda *a, **k: post_calls.append(a),
        )
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "SPECFORGE_SPEC_CAPTURE_MTP=1"):
                plugin_adapter.produce_refs([task], capture=capture)
        self.assertEqual(post_calls, [])

        sink = SpecCaptureSink(aux_layer_ids=[1])
        sink._store = backend
        self.addCleanup(sink._executor.shutdown)

        # Shape mismatches (non-3D, batch != 1, wrong width, missing mtp_hidden_size)
        # must return non-retryable ServerCaptureFailure and abort Mooncake keys.
        def _run_bad_meta(mutator, expected_regex, *, cap=capture):
            def post_mutated(url, json_body, timeout):
                spec = _request_specs(json_body)[0]
                res = sink.put_samples(
                    [(spec, torch.zeros(3, 4), None, torch.zeros(3, 4))]
                )[0]
                mutator(res)
                return [{"meta_info": {"spec_capture": res}}]

            bad_adapter = SGLangServerCaptureAdapter(
                "http://capture",
                store,
                run_id="r",
                algorithm="dflash",
                schema=schema,
                server_capture="plugin",
                server_info_fn=lambda *_: mtp_info,
                post_fn=post_mutated,
            )
            res = bad_adapter.produce_refs([task], capture=cap)[0]
            self.assertIsInstance(res, ServerCaptureFailure)
            self.assertFalse(res.retryable)
            self.assertRegex(res.reason, expected_regex)
            store.drain_pending_removals()
            self.assertEqual(backend._d, {})

        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update(
                {"shape": [1, 3, 4, 1]}
            ),
            r"must be \[1, sequence, hidden_size\]",
        )
        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update({"shape": [2, 3, 4]}),
            r"must be \[1, sequence, hidden_size\]",
        )
        _run_bad_meta(
            lambda r: r["features"]["mtp_hidden_states"].update({"shape": [1, 3, 8]}),
            r"mtp last-dim 8 != expected 4",
        )
        # T8: capture.mtp_hidden_size must be explicit (no silent target_hidden_size fallback).
        no_mtp_size = CaptureConfig.from_strategy(
            required_features=(
                "input_ids",
                "loss_mask",
                "hidden_states",
                "mtp_hidden_states",
            ),
            aux_hidden_state_layer_ids=(1,),
            target_repr=None,
            target_hidden_size=4,
            mtp_hidden_size=None,
        )
        _run_bad_meta(
            lambda r: None,
            r"without capture\.mtp_hidden_size configured",
            cap=no_mtp_size,
        )

    def test_offline_client_rejects_missing_mtp_server_info(self):
        layout = OfflineCaptureLayout(
            capture_method="dflash",
            aux_feature="hidden_states",
            last_hidden_feature=None,
            passthrough=(("input_ids", "input_ids"), ("loss_mask", "loss_mask")),
            mtp_hidden_feature="mtp_hidden_states",
        )
        info = {
            "model_path": "target",
            "internal_states": [
                {
                    "spec_capture_backend": "plugin",
                    "spec_capture_method": "dflash",
                    "spec_capture_aux_layer_ids": [1],
                }
            ],
        }
        with self.assertRaisesRegex(ValueError, "SPECFORGE_SPEC_CAPTURE_MTP=1"):
            OfflineCaptureClient(
                ["http://capture"],
                target_model_path="target",
                capture_layers=[1],
                layout=layout,
                target_hidden_size=4,
                mtp_hidden_size=4,
                server_info_fn=lambda *_: info,
            )

    def test_capture_contract_launch_plan_and_preflight_probe_mtp_module(self):
        from specforge.launch_plan import _managed_preflight, build_launch_plan
        from specforge.training.capture_contract import resolve_server_capture_contract

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            data_file = root / "train.jsonl"
            data_file.write_text('{"conversations": []}\n', encoding="utf-8")

            # T8: mismatched mtp_features.hidden_size (48 != target 32) fails at contract resolution.
            bad_cfg = run_config(
                target,
                dmtp_model_config(),
                initialization={},
                data={"train_data_path": str(data_file), "dataloader_num_workers": 0},
                deployment={
                    "mode": "disaggregated",
                    "trainer": {"nnodes": 1, "nproc_per_node": 1},
                    "disaggregated": {
                        "control_dir": str(root / "bad-control"),
                        "backend": "mooncake",
                        "server_urls": ["http://127.0.0.1:30000"],
                    },
                },
            )
            bad_resolved = resolve_run(bad_cfg)
            with self.assertRaisesRegex(ValueError, r"mtp_features\.hidden_size"):
                resolve_server_capture_contract(
                    bad_resolved.config, algorithm=bad_resolved.algorithm
                )

            draft = _dmtp_server_capture_draft()
            cfg = run_config(
                target,
                draft,
                initialization={},
                data={
                    "train_data_path": str(data_file),
                    "dataloader_num_workers": 0,
                },
                deployment={
                    "mode": "disaggregated",
                    "trainer": {"nnodes": 1, "nproc_per_node": 1},
                    "disaggregated": {
                        "control_dir": str(root / "control"),
                        "backend": "mooncake",
                        "managed_local": {
                            "trainer_cuda_visible_devices": ["1"],
                            "mooncake": {"protocol": "tcp"},
                            "capture_servers": [
                                {"port": 30000, "cuda_visible_devices": ["0"]}
                            ],
                        },
                    },
                },
            )
            resolved = resolve_run(cfg)
            contract = resolve_server_capture_contract(
                resolved.config, algorithm=resolved.algorithm
            )
            self.assertEqual(
                contract.mtp_hidden_size, draft.spec_config.mtp_features.hidden_size
            )

            probed_modules = []

            def record_probe(_command, modules):
                probed_modules.append(tuple(modules))
                return []

            plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={},
                capture_module_probe=record_probe,
            )
            self.assertEqual(len(probed_modules), 1)
            self.assertIn(
                "specforge.inference.mtp_capture:FrozenMTPCapture",
                probed_modules[0],
            )
            server_services = [
                s
                for s in plan.services
                if s.command.label.startswith("capture-server-")
            ]
            self.assertEqual(len(server_services), 1)
            self.assertEqual(
                server_services[0].command.env["SPECFORGE_SPEC_CAPTURE_MTP"],
                "1",
            )

            # T7: missing FrozenMTPCapture in a split capture env fails auto detection
            # and explicit plugin preflight with the pip install --no-deps -e . hint.
            missing_plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={},
                capture_module_probe=lambda _cmd, mods: [
                    m for m in mods if "mtp_capture" in m
                ],
            )
            self.assertIsNotNone(missing_plan.server_capture_error)
            self.assertIn(
                "pip install --no-deps -e .", missing_plan.server_capture_error
            )

            explicit_plan = build_launch_plan(
                resolved.config,
                algorithm=resolved.algorithm,
                config_path=str(root / "cfg.yaml"),
                env={"DISAGG_SERVER_CAPTURE": "plugin"},
            )
            with (
                patch(
                    "specforge.launch_plan.shutil.which",
                    return_value="/bin/mooncake_master",
                ),
                patch(
                    "specforge.launch_plan.importlib.util.find_spec",
                    return_value=object(),
                ),
                patch(
                    "specforge.launch_plan._missing_capture_modules",
                    return_value=["specforge.inference.mtp_capture:FrozenMTPCapture"],
                ) as missing_probe,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, r"pip install --no-deps -e \."
                ):
                    _managed_preflight(explicit_plan)
            self.assertIn(
                "specforge.inference.mtp_capture:FrozenMTPCapture",
                missing_probe.call_args.args[1],
            )

    def test_offline_capture_to_canonical_dmtp_training_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = target_directory(root / "target")
            draft = _dmtp_server_capture_draft()
            cfg = run_config(target, draft, initialization={})
            resolved = resolve_run(cfg)
            offline_provider = resolved.algorithm.providers.offline_for("text")
            layout = offline_provider.capture_layout
            self.assertIsInstance(layout, OfflineCaptureLayout)
            self.assertEqual(layout.mtp_hidden_feature, "mtp_hidden_states")

            backend = _FakeMooncakeStore()
            sink = SpecCaptureSink(aux_layer_ids=[1, 3])
            sink._store = backend
            self.addCleanup(sink._executor.shutdown)
            store = MooncakeFeatureStore(
                store=backend,
                store_id="dmtp-offline",
                receive_buffers="pageable",
                retain_on_release=False,
            )

            hidden_width = draft.spec_config.target_features.hidden_size
            mtp_width = draft.spec_config.mtp_features.hidden_size

            def post_fn(url, json_body, timeout):
                body = json_body
                specs = _request_specs(body)
                samples = []
                for spec, ids in zip(specs, body["input_ids"], strict=True):
                    n = len(ids)
                    aux = torch.randn(n, hidden_width * 2, dtype=torch.float32)
                    mtp = torch.randn(n, mtp_width, dtype=torch.float32)
                    mtp[0].zero_()
                    samples.append((spec, aux, None, mtp))
                return [
                    {"meta_info": {"spec_capture": res}}
                    for res in sink.put_samples(samples)
                ]

            server_info = {
                "model_path": str(target),
                "internal_states": [
                    {
                        "spec_capture_backend": "plugin",
                        "spec_capture_method": layout.capture_method,
                        "spec_capture_aux_layer_ids": [1, 3],
                        "spec_capture_mtp_hidden": True,
                    }
                ],
            }
            with patch.dict(
                "os.environ",
                {"MOONCAKE_PROTOCOL": "tcp", "SGLANG_SPEC_CAPTURE_GPU_PUT": "0"},
            ):
                client = OfflineCaptureClient(
                    ["http://capture"],
                    target_model_path=str(target),
                    capture_layers=[1, 3],
                    layout=layout,
                    target_hidden_size=hidden_width,
                    mtp_hidden_size=mtp_width,
                    store=store,
                    server_info_fn=lambda *_: server_info,
                    post_fn=post_fn,
                )
                self.addCleanup(client.close)
                out_dir = root / "captured"
                row = {
                    "input_ids": torch.arange(1, 10, dtype=torch.long).unsqueeze(0),
                    "loss_mask": torch.tensor(
                        [[0, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
                    ),
                    "attention_mask": torch.ones((1, 9), dtype=torch.long),
                }
                with HiddenStatesGenerator(client, layout, num_io_threads=1) as gen:
                    gen.generate(
                        data_loader=[[row]],
                        output_path=str(out_dir),
                        start_idx=0,
                    )

            saved = torch.load(
                out_dir / "rows_0-2000" / "data_0.ckpt", weights_only=True
            )
            self.assertEqual(
                set(saved.keys()),
                {"input_ids", "loss_mask", "hidden_states", "mtp_hidden_states"},
            )

            # Feed the persisted offline record straight into canonical DMTP training.
            normalizer = offline_provider.build_normalizer(32)
            collator = offline_provider.build_collator()
            batch = collator([normalizer(saved)])
            model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
            runtime = build_objective_model(model, options={"num_anchors": 2})
            before = model.mtp_fusion.fc.weight.detach().clone()
            out = runtime(batch, step=0, total_steps=1)
            self.assertTrue(torch.isfinite(out.loss))
            out.loss.backward()
            self.assertGreater(model.mtp_fusion.fc.weight.grad.abs().sum().item(), 0.0)
            with torch.no_grad():
                model.mtp_fusion.fc.weight -= 1e-2 * model.mtp_fusion.fc.weight.grad
            self.assertFalse(torch.equal(before, model.mtp_fusion.fc.weight))


class DMTPObjectiveDiagnosticsAndAnchorTest(unittest.TestCase):
    def test_dmtp_diagnostics_use_dmtp_names_and_t1_conditioned_walk_step(self):
        # Walk with anchors [1, 3, 4, 6] and suffix counts [1, 2, 0, 2]:
        # - Visit anchor 1: count=1 -> step = 1 + 2 = 3, resume_at = 1 + 3 = 4.
        # - Skip anchor 3 (< 4).
        # - Visit anchor 4: count=0 -> step = 0 + 2 = 2, resume_at = 4 + 2 = 6.
        # - Visit anchor 6: count=2 -> step = 2 + 2 = 4, resume_at = 6 + 4 = 10.
        # Total = 3 + 2 + 4 = 9 over 3 visited anchors.
        anchors = torch.tensor([[1, 3, 4, 6]], dtype=torch.long)
        accepted = torch.tensor([[1.0, 2.0, 0.0, 2.0]], dtype=torch.float32)
        valid = torch.tensor([[True, True, True, True]])
        num, den = compute_walk_accepted_length_terms(
            accepted, anchors, valid, step_offset=2
        )
        self.assertAlmostEqual(num.item(), 9.0)
        self.assertAlmostEqual(den.item(), 3.0)

        # End-to-end DMTPObjective diagnostics emit dmtp/* (never dflash/*).
        torch.manual_seed(0)
        draft = _dmtp_server_capture_draft()
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(model, options={"num_anchors": 4})
        seq_len = 10
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        result = runtime(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        ratio_keys = set(result.ratios.keys())
        sum_keys = set(result.sums.keys())
        self.assertFalse(any(k.startswith("dflash/") for k in ratio_keys | sum_keys))
        self.assertIn("dmtp/hard_label/t1_conditioned_walk_accepted_length", ratio_keys)
        self.assertIn(
            "dmtp/hard_label/t1_conditioned_unary_greedy_accepted_length", ratio_keys
        )
        self.assertIn("dmtp/hard_label/block_count", sum_keys)
        walk_num, walk_den = result.ratios[
            "dmtp/hard_label/t1_conditioned_walk_accepted_length"
        ]
        # Every visited DMTP round advances at least 2 tokens conditioned on T1.
        self.assertGreaterEqual(walk_num.item() / walk_den.item(), 2.0)

    def test_dual_anchor_dflash2_dmtp_objective_alignment_selector_and_diagnostics(
        self,
    ):
        from specforge.modeling.draft.layers.attention.masks import dense_attention_mask

        torch.manual_seed(3)
        base = _dmtp_server_capture_draft()
        draft = replace(
            base,
            conv_configs={"conv": GroupedCausalConvSpec(kernel_size=2, group_size=8)},
            layer_configs={
                "full_dense": LayerSpec(
                    attention="full", mlp="dense", sublayer_conv="conv"
                )
            },
            spec_config=replace(
                base.spec_config,
                block=ExternalFirstBlockSpec(
                    block_size=5, mtp_drop_anchor=False, mtp_t1_input_slot=1
                ),
                mtp_features=MTPFeatureSpec(
                    hidden_size=32,
                    conditioning="residual_lowrank",
                    residual_rank=8,
                    residual_eps=1e-6,
                ),
                selector_rank=8,
                selector_top_k=4,
            ),
        )
        seq_len = 12
        batch = {
            "input_ids": torch.arange(seq_len, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.tensor(
                [[0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]], dtype=torch.long
            ),
            "hidden_states": torch.randn(1, seq_len, 64),
            "mtp_hidden_states": torch.randn(1, seq_len, 32),
        }
        block = draft.spec_config.block
        blocks = prepare_blocks(
            draft,
            batch,
            num_anchors=3,
            input_offset=block.input_offset,
            label_offset=block.input_offset,
            context_offset=draft.spec_config.context_end_offset,
            known_prefix_tokens=block.known_prefix_tokens,
            min_anchor=1,
        )
        # Dual-anchor layout: slot 0 = A, slot 1 = T1, slots 2..4 = MASK.
        block_ids = blocks.input_ids.reshape_as(blocks.labels)
        self.assertTrue(torch.equal(block_ids[..., 0], blocks.anchors))
        self.assertTrue(torch.equal(block_ids[..., 1], blocks.anchors + 1))
        self.assertTrue(
            torch.all(
                block_ids[..., 2:] == draft.spec_config.target_features.mask_token_id
            )
        )
        # Only suffix slots 2..4 are supervised; predecessor of slot 2 is T1 (anchor + 1).
        self.assertFalse(blocks.weights[..., :2].any())
        self.assertTrue(blocks.weights[..., 2:].any())
        self.assertTrue(torch.equal(blocks.predecessors[..., 2], blocks.anchors + 1))
        # Target context stops strictly before A (keys 0 .. anchor - 1).
        visible = dense_attention_mask(
            blocks.layer_inputs[0].attention_layout,
            is_causal=False,
            sliding_window=None,
        )[0, 0]
        for idx, anchor in enumerate(blocks.anchors[0].tolist()):
            self.assertTrue(visible[idx * 5, :anchor].all())
            self.assertFalse(visible[idx * 5, anchor:seq_len].any())

        # Full objective forward/backward trains backbone, fusion, mtp_fusion, and selector.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        runtime = build_objective_model(model, options={"num_anchors": 3})
        result = runtime(batch, step=0, total_steps=2, collect_detailed_metrics=True)
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        for name in (
            "mtp_fusion.up.weight",
            "candidate_selector.successor_codebook",
            "backbone.layers.0.attention_conv.kernel_projection.weight",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)
        # After one step moves zero-initialized factors off zero, upstream factors train too.
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param -= 1e-2 * param.grad
                    param.grad = None
        step1 = runtime(batch, step=1, total_steps=2, collect_detailed_metrics=False)
        step1.loss.backward()
        for name in (
            "mtp_fusion.down.weight",
            "candidate_selector.hidden_projection.weight",
            "candidate_selector.predecessor_codebook",
        ):
            param = model.get_parameter(name)
            self.assertIsNotNone(param.grad, name)
            self.assertGreater(param.grad.abs().sum().item(), 0.0, name)

        # Diagnostics use dmtp/* with prediction_start=2 (position_1..position_3 only).
        all_keys = set(result.ratios.keys()) | set(result.sums.keys())
        self.assertFalse(any(k.startswith(("dflash/", "dflash2/")) for k in all_keys))
        self.assertIn(
            "dmtp/hard_label/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dmtp/selector/t1_conditioned_walk_accepted_length", result.ratios
        )
        self.assertIn(
            "dmtp/selector/t1_conditioned_greedy_accepted_length", result.ratios
        )
        self.assertIn("dmtp/selector/loss", result.ratios)
        self.assertIn("position_1/hard_label/unary_top1_accuracy", result.ratios)
        self.assertIn("position_3/hard_label/unary_top1_accuracy", result.ratios)
        self.assertNotIn("position_4/hard_label/unary_top1_accuracy", result.ratios)
        for key in (
            "dmtp/hard_label/t1_conditioned_walk_accepted_length",
            "dmtp/selector/t1_conditioned_walk_accepted_length",
        ):
            num, den = result.ratios[key]
            self.assertGreater(den.item(), 0.0, key)
            self.assertGreaterEqual(num.item() / den.item(), 2.0, key)

    def test_dmtp_never_selects_anchor_zero_even_when_loss_mask_zero_is_one(self):
        draft = _dmtp_server_capture_draft()
        batch = {
            "input_ids": torch.arange(8, dtype=torch.long).unsqueeze(0),
            "loss_mask": torch.ones((1, 8), dtype=torch.long),
            "hidden_states": torch.randn(1, 8, 64),
            "mtp_hidden_states": torch.randn(1, 8, 32),
        }
        # Anchor capacity with min_anchor=1 drops pair (0, 1): 6 pairs instead of 7.
        cap = prepare_anchor_capacity(batch, draft, min_anchor=1)
        self.assertEqual(cap["anchor_capacity"].numel(), 6)

        # Device-side prepare_blocks never picks anchor 0.
        blocks = prepare_blocks(
            draft,
            batch,
            num_anchors=16,
            input_offset=1,
            label_offset=1,
            context_offset=-1,
            min_anchor=1,
        )
        kept = blocks.anchors[blocks.keep]
        self.assertEqual(kept.tolist(), [1, 2, 3, 4, 5, 6])

        # Host-side host_anchor_inputs never picks anchor 0 either.
        drawn = host_anchor_inputs(
            batch,
            num_anchors=16,
            seed=42,
            sample_ids=["s0"],
            epoch=0,
            min_anchor=1,
        )
        self.assertEqual(
            drawn["anchors"][drawn["anchor_keep"]].tolist(), [1, 2, 3, 4, 5, 6]
        )

        # ObjectiveModel.host_inputs propagates DMTP's min_anchor=1 for both modes.
        model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        dev_runtime = build_objective_model(model, options={"num_anchors": 16})
        self.assertEqual(
            dev_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)[
                "anchor_capacity"
            ].numel(),
            6,
        )
        host_runtime = build_objective_model(
            model,
            options={"num_anchors": 16},
            anchor_sampling="host",
            anchor_seed=42,
        )
        host_out = host_runtime.host_inputs(batch, sample_ids=["s0"], epoch=0)
        self.assertEqual(
            host_out["anchors"][host_out["anchor_keep"]].tolist(), [1, 2, 3, 4, 5, 6]
        )

    def test_dmtp_chunked_loss_matches_unchunked_loss_grads_and_diagnostics(self):
        from specforge.algorithms.objectives.predictions import block_chunk_size

        torch.manual_seed(11)
        draft = _dmtp_server_capture_draft()
        unchunked_model = build_draft_model(draft, backend="sdpa", dtype=torch.float32)
        chunked_model = copy.deepcopy(unchunked_model)
        seq_len = 16
        batch = {
            "input_ids": torch.randint(0, draft.vocab_size, (2, seq_len)),
            "loss_mask": torch.ones((2, seq_len), dtype=torch.long),
            "hidden_states": torch.randn((2, seq_len, draft.hidden_size * 2)),
            "mtp_hidden_states": torch.randn(
                (2, seq_len, draft.spec_config.mtp_features.hidden_size)
            ),
        }
        batch["loss_mask"][:, 0] = 0
        drawn = host_anchor_inputs(
            batch, num_anchors=6, seed=99, sample_ids=["a", "b"], epoch=0, min_anchor=1
        )
        batch["anchors"] = drawn["anchors"]
        batch["anchor_keep"] = drawn["anchor_keep"]

        default_rt = build_objective_model(unchunked_model, options={"num_anchors": 6})
        prediction_batch = default_rt.objective(
            default_rt, batch, step=0, total_steps=1
        )
        self.assertEqual(prediction_batch.chunk_size, block_chunk_size(batch))

        rt_unchunked = build_objective_model(
            unchunked_model,
            options={"num_anchors": 6},
            loss={"execution": {"chunk_size": 0}},
        )
        rt_chunked = build_objective_model(
            chunked_model,
            options={"num_anchors": 6},
            loss={"execution": {"chunk_size": 2}},
        )
        out_u = rt_unchunked(
            batch, step=0, total_steps=1, collect_detailed_metrics=True
        )
        out_c = rt_chunked(batch, step=0, total_steps=1, collect_detailed_metrics=True)
        torch.testing.assert_close(out_c.loss, out_u.loss, atol=1e-6, rtol=1e-6)
        out_u.loss.backward()
        out_c.loss.backward()
        for (name, p_u), (_, p_c) in zip(
            unchunked_model.named_parameters(),
            chunked_model.named_parameters(),
            strict=True,
        ):
            if p_u.grad is None:
                self.assertIsNone(p_c.grad, name)
                continue
            torch.testing.assert_close(
                p_c.grad, p_u.grad, atol=1e-5, rtol=1e-5, msg=name
            )
        self.assertEqual(set(out_c.ratios), set(out_u.ratios))
        for key in out_u.ratios:
            for actual, expected in zip(
                out_c.ratios[key], out_u.ratios[key], strict=True
            ):
                torch.testing.assert_close(
                    actual, expected, atol=1e-5, rtol=1e-5, msg=key
                )
        self.assertEqual(set(out_c.sums), set(out_u.sums))
        for key in out_u.sums:
            torch.testing.assert_close(
                out_c.sums[key], out_u.sums[key], atol=1e-5, rtol=1e-5, msg=key
            )

    @unittest.skipUnless(
        torch.cuda.is_available()
        and importlib.util.find_spec("liger_kernel") is not None,
        "requires CUDA and liger_kernel",
    )
    def test_dmtp_liger_kernels_match_eager_forward_and_backward(self):
        from specforge.modeling.draft.layers.kernels import (
            configure_kernels,
            liger_hidden_act,
        )

        device = torch.device("cuda:0")
        for weight_offset in (0, 1):
            for dtype, tol in ((torch.float32, 1e-5), (torch.bfloat16, 1e-2)):
                with self.subTest(weight_offset=weight_offset, dtype=dtype):
                    torch.manual_seed(7)
                    draft = replace(
                        _dmtp_server_capture_draft(),
                        norm_config=RMSNormSpec(
                            eps=1e-6, weight_offset=weight_offset, has_weight=True
                        ),
                    )
                    eager_model = build_draft_model(
                        draft, backend="sdpa", device=device, dtype=dtype
                    )
                    liger_model = copy.deepcopy(eager_model)
                    self.assertEqual(liger_hidden_act(liger_model), "silu")
                    configure_kernels(liger_model, use_liger=True)
                    self.assertIsNotNone(
                        liger_model.mtp_fusion.pre_fc_norm_embedding.liger_norm
                    )
                    self.assertIsNotNone(
                        liger_model.mtp_fusion.pre_fc_norm_hidden.liger_norm
                    )

                    seq_len = 16
                    batch = {
                        "input_ids": torch.randint(
                            0, draft.vocab_size, (2, seq_len), device=device
                        ),
                        "loss_mask": torch.ones(
                            (2, seq_len), device=device, dtype=torch.long
                        ),
                        "hidden_states": torch.randn(
                            (2, seq_len, draft.hidden_size * 2),
                            device=device,
                            dtype=dtype,
                        ),
                        "mtp_hidden_states": torch.randn(
                            (2, seq_len, draft.spec_config.mtp_features.hidden_size),
                            device=device,
                            dtype=dtype,
                        ),
                    }
                    batch["loss_mask"][:, 0] = 0
                    drawn = host_anchor_inputs(
                        batch,
                        num_anchors=6,
                        seed=42,
                        sample_ids=["a", "b"],
                        epoch=0,
                        min_anchor=1,
                    )
                    batch["anchors"] = drawn["anchors"].to(device)
                    batch["anchor_keep"] = drawn["anchor_keep"].to(device)

                    eager_rt = build_objective_model(
                        eager_model, options={"num_anchors": 6}
                    )
                    liger_rt = build_objective_model(
                        liger_model, options={"num_anchors": 6}
                    )
                    eager_out = eager_rt(batch, step=0, total_steps=1)
                    liger_out = liger_rt(batch, step=0, total_steps=1)
                    torch.testing.assert_close(
                        liger_out.loss.float(),
                        eager_out.loss.float(),
                        atol=tol,
                        rtol=tol,
                    )
                    eager_out.loss.backward()
                    liger_out.loss.backward()
                    for (name, p_e), (_, p_l) in zip(
                        eager_model.named_parameters(),
                        liger_model.named_parameters(),
                        strict=True,
                    ):
                        if p_e.grad is None:
                            self.assertIsNone(p_l.grad, name)
                            continue
                        torch.testing.assert_close(
                            p_l.grad.float(),
                            p_e.grad.float(),
                            atol=tol,
                            rtol=tol,
                            msg=name,
                        )


if __name__ == "__main__":
    unittest.main()
