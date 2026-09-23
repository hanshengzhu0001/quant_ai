"""Bounded, explicit optimizer checks independent of Trainer loss logging."""

from __future__ import annotations

import math
from collections import Counter


def parameter_group(name):
    if "lora_A" in name:
        return "lora_A"
    if "lora_B" in name:
        return "lora_B"
    if "score" in name:
        return "head"
    return "other"


def optimizer_membership(model, optimizer):
    expected = {id(p): name for name, p in model.named_parameters() if p.requires_grad}
    actual = [p for group in optimizer.param_groups for p in group["params"]]
    counts = Counter(id(p) for p in actual)
    return {
        "missing": [name for key, name in expected.items() if key not in counts],
        "duplicate_parameter_count": sum(count > 1 for count in counts.values()),
        "unexpected_parameter_count": sum(id(p) not in expected for p in actual),
        "trainable_tensor_count": len(expected),
    }


def trace_updates(model, batches, *, steps=5, learning_rate=2e-5, callback=None):
    """Accumulate equal-sized microbatches using explicit FP32 mean CE.

    Mutates only the supplied diagnostic model. Caller must load a disposable copy.
    Learning rate is a fixed diagnostic setting, not a claimed repair.
    """
    import torch

    if not batches or steps < 1:
        raise ValueError("At least one batch and one step are required")
    sizes = [len(batch["labels"]) for batch in batches]
    if len(set(sizes)) != 1:
        raise ValueError("Use equal-sized microbatches for this accumulation control")
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params.values(), lr=learning_rate, weight_decay=0.0)
    membership = optimizer_membership(model, optimizer)
    if membership["missing"] or membership["duplicate_parameter_count"]:
        raise ValueError("Optimizer membership check failed")
    history = []
    model.train()
    for step in range(steps):
        before = {name: p.detach().float().cpu().clone() for name, p in params.items()}
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for batch in batches:
            output = model(**batch)
            ce = torch.nn.functional.cross_entropy(output.logits.float(), batch["labels"])
            if not torch.isfinite(ce):
                raise ValueError("Non-finite cross-entropy")
            losses.append(float(ce.detach()))
            (ce / len(batches)).backward()
        groups = {}
        for name, p in params.items():
            group = groups.setdefault(parameter_group(name), {
                "tensors": 0, "missing_gradients": 0, "nonfinite_gradients": 0,
                "gradient_squared_norm": 0.0, "update_squared_norm": 0.0,
            })
            group["tensors"] += 1
            if p.grad is None:
                group["missing_gradients"] += 1
            elif not torch.isfinite(p.grad).all():
                group["nonfinite_gradients"] += 1
            else:
                group["gradient_squared_norm"] += float(p.grad.detach().float().square().sum())
        if any(group["nonfinite_gradients"] for group in groups.values()):
            raise ValueError("Non-finite gradients; optimizer step cancelled")
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), 1.0))
        if not math.isfinite(norm):
            raise ValueError("Non-finite global gradient norm")
        optimizer.step()
        for name, p in params.items():
            delta = p.detach().float().cpu() - before[name]
            groups[parameter_group(name)]["update_squared_norm"] += float(delta.square().sum())
        for group in groups.values():
            group["gradient_norm"] = math.sqrt(group.pop("gradient_squared_norm"))
            group["update_norm"] = math.sqrt(group.pop("update_squared_norm"))
        row = {"step": step + 1, "mean_microbatch_ce": sum(losses) / len(losses),
               "microbatch_ce": losses, "pre_clip_global_norm": norm, "groups": groups}
        history.append(row)
        if callback:
            callback(row)
    active = {
        name: any(row["groups"].get(name, {}).get("update_norm", 0) > 0 for row in history)
        for name in ("head", "lora_A", "lora_B")
    }
    return {"optimizer_membership": membership, "history": history,
            "group_updated": active, "all_expected_groups_updated": all(active.values()),
            "note": "Zero initial LoRA-A gradient can be normal with zero-initialized LoRA-B; "
                    "check updates over multiple steps. Passing does not prove learnability."}


def compare_logits(reference, restored, *, atol=0.02, rtol=0.01):
    import numpy as np

    reference, restored = np.asarray(reference), np.asarray(restored)
    if reference.shape != restored.shape or reference.ndim != 2:
        raise ValueError("Logit shapes differ or are not matrices")
    if not np.isfinite(reference).all() or not np.isfinite(restored).all():
        raise ValueError("Non-finite logits")
    return {"passed": bool(np.allclose(reference, restored, atol=atol, rtol=rtol)),
            "max_abs_difference": float(np.max(np.abs(reference - restored))),
            "argmax_agreement": float((reference.argmax(1) == restored.argmax(1)).mean()),
            "atol": atol, "rtol": rtol}
