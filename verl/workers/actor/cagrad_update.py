"""Memory-bounded two-objective actor update for Solver CAGrad."""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict

import torch
import torch.distributed as dist

from ...protocol import DataProto
from ...trainer import core_algos
from ...utils import torch_functional as VF
from ...utils.py_functional import append_to_dict
from .cagrad import CAGradCoefficients, two_task_cagrad_coefficients
from .retention_projection import retention_projection_coefficients


def _select_objective(data: DataProto, objective: str) -> DataProto:
    labels = data.non_tensor_batch.get("cagrad_objective")
    if labels is None:
        raise ValueError("CAGrad actor batch is missing cagrad_objective labels")
    indices_np = [index for index, label in enumerate(labels) if str(label) == objective]
    if not indices_np:
        raise ValueError(f"CAGrad actor batch has no {objective} trajectories")
    indices = torch.tensor(indices_np, dtype=torch.long, device=data.batch.device)
    return DataProto(
        batch=data.batch[indices],
        non_tensor_batch={key: value[indices_np] for key, value in data.non_tensor_batch.items()},
        meta_info=data.meta_info,
    )


def _backward_objective(actor, data: DataProto, *, objective: str, temperature: float) -> Dict[str, Any]:
    micro_batch_size = actor.config.micro_batch_size_per_device_for_update
    if len(data) % micro_batch_size:
        raise ValueError(
            f"{objective} CAGrad trajectories ({len(data)}) must be divisible by "
            f"micro batch size ({micro_batch_size})"
        )
    micro_batches = data.split(micro_batch_size)
    gradient_accumulation = len(micro_batches)
    metrics = defaultdict(list)
    for micro_batch in micro_batches:
        model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
        responses = model_inputs["responses"]
        response_length = responses.size(1)
        attention_mask = model_inputs["attention_mask"]
        response_mask = attention_mask[:, -response_length:]
        log_probs = actor._forward_micro_batch(model_inputs, temperature=temperature)
        entropy_loss = -VF.masked_mean(log_probs, response_mask)

        if objective == "stable":
            objective_loss = -VF.masked_mean(log_probs, response_mask) * actor.config.cagrad_stable_loss_coef
            batch_metrics = {
                "actor/cagrad_stable_loss": objective_loss.detach().item(),
                "actor/cagrad_stable_entropy": entropy_loss.detach().item(),
            }
        else:
            pg_loss, pg_clipfrac_higher, pg_clipfrac_lower, ppo_kl = core_algos.compute_policy_loss(
                old_log_probs=model_inputs["old_log_probs"],
                log_probs=log_probs,
                advantages=model_inputs["advantages"],
                response_mask=response_mask,
                clip_ratio_low=actor.config.clip_ratio_low,
                clip_ratio_high=actor.config.clip_ratio_high,
                clip_ratio_dual=actor.config.clip_ratio_dual,
            )
            objective_loss = pg_loss
            batch_metrics = {
                "actor/pg_loss": pg_loss.detach().item(),
                "actor/pg_clipfrac_higher": pg_clipfrac_higher.detach().item(),
                "actor/pg_clipfrac_lower": pg_clipfrac_lower.detach().item(),
                "actor/entropy_loss": entropy_loss.detach().item(),
                "actor/ppo_kl": ppo_kl.detach().item(),
            }
            if "ref_log_probs" in model_inputs:
                kld = core_algos.compute_kl(
                    log_probs=log_probs,
                    ref_log_probs=model_inputs["ref_log_probs"],
                    kl_penalty=actor.config.kl_penalty,
                )
                kl_loss = VF.masked_mean(kld, response_mask)
                objective_loss = objective_loss + kl_loss * actor.config.kl_coef
                batch_metrics["actor/kl_loss"] = kl_loss.detach().item()
                batch_metrics["actor/kl_coef"] = actor.config.kl_coef

        (objective_loss / gradient_accumulation).backward()
        append_to_dict(metrics, batch_metrics)
    return metrics


def _snapshot_gradients(actor):
    return [
        parameter.grad.detach().clone() if parameter.grad is not None else None
        for parameter in actor.actor_module.parameters()
    ]


def _combine_gradients(actor, plastic_gradients) -> Dict[str, float]:
    parameters = list(actor.actor_module.parameters())
    device = next(
        (gradient.device for gradient in plastic_gradients if gradient is not None),
        next(parameter.device for parameter in parameters),
    )
    products = torch.zeros(3, dtype=torch.float64, device=device)
    for parameter, plastic_gradient in zip(parameters, plastic_gradients):
        stable_gradient = parameter.grad
        plastic_float = plastic_gradient.detach().float() if plastic_gradient is not None else None
        stable_float = stable_gradient.detach().float() if stable_gradient is not None else None
        if plastic_float is not None:
            products[0] += torch.sum(plastic_float * plastic_float, dtype=torch.float64)
        if plastic_float is not None and stable_float is not None:
            products[1] += torch.sum(plastic_float * stable_float, dtype=torch.float64)
        if stable_float is not None:
            products[2] += torch.sum(stable_float * stable_float, dtype=torch.float64)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(products, op=dist.ReduceOp.SUM)

    method = getattr(actor.config, "solver_gradient_method", "cagrad")
    projection = method == "retention_projection"
    if projection:
        coefficients = retention_projection_coefficients(*(float(x.item()) for x in products))
    elif method == "retention_nll_add":
        pp, ps, ss = (float(x.item()) for x in products)
        if not all(math.isfinite(x) for x in (pp, ps, ss)):
            raise ValueError("Additive NLL gradients must be finite")
        pn, sn = math.sqrt(max(pp, 0.0)), math.sqrt(max(ss, 0.0))
        coefficients = CAGradCoefficients(
            plastic=1.0, stable=1.0, plastic_weight=1.0, stable_weight=1.0,
            cosine=max(-1.0, min(1.0, ps / max(pn * sn, 1e-12))),
            plastic_norm=pn, stable_norm=sn,
            combined_norm=math.sqrt(max(pp + 2.0 * ps + ss, 0.0)),
        )
    elif method == "cagrad":
        coefficients = two_task_cagrad_coefficients(
            float(products[0].item()),
            float(products[1].item()),
            float(products[2].item()),
            conflict_aversion=actor.config.cagrad_conflict_aversion,
            rescale=actor.config.cagrad_rescale,
            normalize_gradients=actor.config.cagrad_normalize_gradients,
        )
    else:
        raise ValueError(f"Unknown Solver gradient method: {method}")
    actual_projection_dot = torch.zeros((), dtype=torch.float64, device=device) if projection else None
    for parameter, plastic_gradient in zip(parameters, plastic_gradients):
        stable_gradient = parameter.grad
        if projection and stable_gradient is not None:
            stable_reference = stable_gradient.detach().float().clone()
        else:
            stable_reference = None
        if plastic_gradient is None and stable_gradient is None:
            continue
        if stable_gradient is None:
            parameter.grad = plastic_gradient.mul(coefficients.plastic)
        elif plastic_gradient is None:
            stable_gradient.mul_(coefficients.stable)
        else:
            stable_gradient.mul_(coefficients.stable).add_(plastic_gradient, alpha=coefficients.plastic)
        if stable_reference is not None:
            actual_projection_dot += torch.sum(parameter.grad.detach().float() * stable_reference, dtype=torch.float64)
    if projection and dist.is_available() and dist.is_initialized():
        dist.all_reduce(actual_projection_dot, op=dist.ReduceOp.SUM)
    metrics = {
        "actor/cagrad_plastic_grad_norm": coefficients.plastic_norm,
        "actor/cagrad_stable_grad_norm": coefficients.stable_norm,
        "actor/cagrad_combined_grad_norm": coefficients.combined_norm,
        "actor/cagrad_gradient_cosine": coefficients.cosine,
        "actor/cagrad_conflict": float(coefficients.cosine < 0.0),
        "actor/cagrad_plastic_weight": (1.0 if projection else coefficients.plastic_weight),
        "actor/cagrad_stable_weight": (0.0 if projection else coefficients.stable_weight),
        "actor/cagrad_plastic_coefficient": coefficients.plastic,
        "actor/cagrad_stable_coefficient": coefficients.stable,
        "actor/cagrad_normalized": float(not projection and actor.config.cagrad_normalize_gradients),
        "actor/cagrad_effective_plastic_norm": coefficients.plastic * coefficients.plastic_norm,
        "actor/cagrad_effective_stable_norm": coefficients.stable * coefficients.stable_norm,
    }
    if method == "retention_nll_add":
        metrics.update({
            "actor/retention_nll_add_enabled": 1.0,
            "actor/retention_projection_enabled": 0.0,
            "actor/retention_nll_alpha": actor.config.cagrad_stable_loss_coef,
        })
    if projection:
        metrics.update({
            "actor/retention_projection_enabled": 1.0,
            "actor/retention_projection_applied": float(coefficients.stable > 0),
            "actor/retention_projection_dot_before": coefficients.dot_before,
            "actor/retention_projection_dot_after": coefficients.dot_after,
            "actor/retention_projection_actual_dot_after": float(actual_projection_dot.item()),
            "actor/retention_projection_correction_norm": coefficients.stable * coefficients.stable_norm,
        })
    return metrics


def update_policy_cagrad(actor, data: DataProto) -> Dict[str, Any]:
    """Backward plastic/stable separately, combine local FSDP shards, then step."""

    temperature = data.meta_info["temperature"]
    select_keys = ["responses", "input_ids", "attention_mask", "position_ids", "old_log_probs", "advantages"]
    if actor.config.use_kl_loss and not actor.config.disable_kl:
        select_keys.append("ref_log_probs")
    selected = data.select(select_keys, ["cagrad_objective"])
    mini_batches = selected.split(actor.config.global_batch_size_per_device)
    metrics = defaultdict(list)
    for _ in range(actor.config.ppo_epochs):
        for mini_batch in mini_batches:
            plastic_batch = _select_objective(mini_batch, "plastic")
            stable_batch = _select_objective(mini_batch, "stable")

            actor.actor_optimizer.zero_grad(set_to_none=True)
            plastic_metrics = _backward_objective(
                actor, plastic_batch, objective="plastic", temperature=temperature
            )
            plastic_gradients = _snapshot_gradients(actor)

            actor.actor_optimizer.zero_grad(set_to_none=True)
            stable_metrics = _backward_objective(
                actor, stable_batch, objective="stable", temperature=temperature
            )
            cagrad_metrics = _combine_gradients(actor, plastic_gradients)
            grad_norm = actor._optimizer_step()

            for source in (plastic_metrics, stable_metrics):
                for key, values in source.items():
                    metrics[key].extend(values)
            append_to_dict(metrics, cagrad_metrics)
            append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
    return metrics
