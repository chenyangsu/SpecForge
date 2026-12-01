"""DMTP supervises the suffix after the externally supplied first candidate."""

from dataclasses import dataclass

import torch

from specforge.data.loss_mask import has_consecutive_supervised_tokens

from ..base import check_options
from ..configuration import LossDefinition
from ..diagnostics import block_diagnostics, diagnostic_requirements, report_token_loss
from ..execution import accepted_draft_tokens
from ..inputs import gather, prepare_anchor_capacity, prepare_blocks
from ..losses import TokenLoss, decay_weighting
from ..plan import LossPlan, LossTerm
from ..predictions import PredictionBatch, block_chunk_size
from ..projection import LinearProjection
from ..registry import TrainingRequirements, register_protocol
from .dflash import COMMON_MODULES


@register_protocol(
    "dmtp",
    resolve_requires=diagnostic_requirements,
    runtime_name="dflash",
    training=TrainingRequirements(
        host_inputs=prepare_anchor_capacity,
        samples_anchors=True,
        min_anchor=1,
        capture_method="dflash",
        minimum_loss_tokens=2,
        loss_mask_filter=has_consecutive_supervised_tokens,
        dataloader_workers=8,
        liger_by_default=True,
    ),
    architectures=("DMTPDraftModel",),
    inputs=("input_ids", "hidden_states", "mtp_hidden_states", "loss_mask"),
    provides=(
        "logits",
        "labels",
        "teacher_logits",
        "chain_positions",
        "acceptance_chain",
    ),
    trains=COMMON_MODULES + ("mtp_fusion", "candidate_selector"),
)
@dataclass
class DMTPObjective:
    num_anchors: int = 512
    teacher_metrics: bool = False
    metric_top_k: int = 16
    loss_decay_gamma: float | None = None
    selector_warmup_steps: int | None = None
    selector_ramp_steps: int | None = None
    selector_warmup_ratio: float = 0.0
    selector_ramp_ratio: float = 0.0
    selector_stop_gradient: bool = False

    @property
    def loss_terms(self):
        return {
            "token": LossDefinition(self.default_loss),
            "selector": LossDefinition(
                TokenLoss("ce"), modules=("candidate_selector",)
            ),
        }

    #: Options that only select what is logged; not part of the resume record.
    logging_options = ("teacher_metrics", "metric_top_k")
    default_loss = TokenLoss(kind="ce")
    default_weighting_options = ("loss_decay_gamma",)

    @property
    def default_weighting(self):
        return decay_weighting(self.loss_decay_gamma)

    def __post_init__(self):
        check_options(
            counts={"num_anchors": self.num_anchors, "metric_top_k": self.metric_top_k},
            positive={"loss_decay_gamma": self.loss_decay_gamma},
            probabilities={
                "selector_warmup_ratio": self.selector_warmup_ratio,
                "selector_ramp_ratio": self.selector_ramp_ratio,
            },
            zero_counts={
                "selector_warmup_steps": self.selector_warmup_steps,
                "selector_ramp_steps": self.selector_ramp_steps,
            },
        )
        for name in ("warmup", "ramp"):
            if getattr(self, f"selector_{name}_steps") is not None and getattr(
                self, f"selector_{name}_ratio"
            ):
                raise ValueError(f"selector {name} must use steps or ratio, not both")
        if type(self.selector_stop_gradient) is not bool:
            raise ValueError("selector_stop_gradient must be boolean")

    def selector_scale(self, step, total_steps):
        if (self.selector_warmup_ratio or self.selector_ramp_ratio) and not total_steps:
            raise ValueError("selector ratio schedule requires total_steps")
        warmup = self.selector_warmup_steps
        ramp = self.selector_ramp_steps
        if warmup is None:
            warmup = int((total_steps or 0) * self.selector_warmup_ratio)
        if ramp is None:
            ramp = int((total_steps or 0) * self.selector_ramp_ratio)
        if step < warmup:
            return 0.0
        return min((step - warmup + 1) / ramp, 1.0) if ramp else 1.0

    def __call__(self, runtime, batch, *, step=0, total_steps=None, **context):
        model = runtime.draft_model
        spec = model.config.draft.spec_config
        block = spec.block
        blocks = prepare_blocks(
            model.config.draft,
            batch,
            num_anchors=self.num_anchors,
            input_offset=block.input_offset,
            label_offset=block.input_offset,
            context_offset=spec.context_end_offset,
            known_prefix_tokens=block.known_prefix_tokens,
            min_anchor=1,
        )
        mtp = gather(
            batch["mtp_hidden_states"],
            blocks.anchors + 1 + spec.mtp_features.token_offset,
        )
        output = model(
            blocks.input_ids,
            batch["hidden_states"],
            blocks.layer_inputs,
            mtp_features=mtp,
            block_keep_mask=blocks.keep,
            output_logits=False,
        )
        selector = model.candidate_selector
        projection = (
            LinearProjection(model.project, model.lm_head)
            if model.unary_logits_transform_is_identity()
            else None
        )

        if selector is None:

            def compute(calc):
                calc.run((0,))
                report_token_loss(calc)
                calc.numerators[1] = calc.numerators[0].new_zeros(())

            predictions = runtime.block_predictions(
                output,
                blocks,
                batch,
                compute=compute,
                plan=LossPlan((LossTerm(), LossTerm("selector", 0.0))),
                projection=projection,
            )
            selector_alpha = None
        else:
            scale = self.selector_scale(step, total_steps)

            def compute(calc):
                top_k = spec.selector_top_k
                predictions, labels = calc.predictions, calc.labels
                if calc.request.terms[0].loss.kind in ("ce", "ce_l1"):
                    calc.run((0,), top_k=top_k)
                    stats = calc.statistics[0]
                    ids, unary = stats["topk_ids"], stats["topk_values"]
                else:
                    calc.run((0,))
                    terms = calc.evaluate(
                        "candidates",
                        TokenLoss(kind="ce"),
                        calc.outputs()["logits"],
                        labels,
                        top_k=top_k,
                        term_index=0,
                    )
                    ids = terms.statistics["topk_ids"]
                    unary = terms.statistics["topk_values"]
                report_token_loss(calc)
                hidden = predictions.hidden
                if self.selector_stop_gradient:
                    unary, hidden = unary.detach(), hidden.detach()
                scores = selector.score_candidates(
                    candidate_ids=ids,
                    unary_logits=unary,
                    hidden_states=hidden,
                    predecessor_ids=predictions.context_inputs["predecessors"],
                )
                covered = ids == labels[..., None]
                selector_loss = calc.evaluate_term(
                    1,
                    scores,
                    covered.long().argmax(-1),
                    teacher=(
                        calc.teacher.gather(-1, ids)
                        if calc.teacher is not None
                        else None
                    ),
                ).values * covered.any(-1)
                calc.add(1, selector_loss)
                if predictions.acceptance_slots is not None:
                    with torch.no_grad():
                        selected = ids.gather(
                            -1, scores.argmax(-1, keepdim=True)
                        ).squeeze(-1)
                        calc.ratios["accepted_draft_tokens"] = accepted_draft_tokens(
                            selected == labels,
                            calc.request.terms[0].mask > 0,
                            predictions.acceptance_slots,
                        )

            predictions = runtime.block_predictions(
                output,
                blocks,
                batch,
                compute=compute,
                plan=LossPlan((LossTerm(), LossTerm("selector", scale))),
                context_inputs={"predecessors": blocks.predecessors},
                projection=projection,
            )
            coefficient = runtime.loss_configuration.terms["selector"].coefficient
            selector_alpha = coefficient * scale if coefficient > 0 else None

        chunk_size = block_chunk_size(batch)
        return PredictionBatch(
            (predictions,),
            diagnostics=block_diagnostics(
                runtime,
                predictions,
                blocks,
                enabled=context.get("collect_detailed_metrics", True),
                chunk_size=chunk_size,
                teacher_metrics=self.teacher_metrics,
                top_k=self.metric_top_k,
                selector=selector,
                selector_alpha=selector_alpha,
                metric_prefix="dmtp",
                walk_step=2,
                prediction_start=block.known_prefix_tokens,
            ),
            chunk_size=chunk_size,
        )
