"""Explicit classification CE and numerical Trainer accumulation controls."""

from __future__ import annotations

import copy
import inspect
import tempfile


def classification_trainer_class():
    """Lazy import keeps ordinary data tools independent of Transformers."""
    import torch
    from transformers import Trainer

    class ClassificationTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            # The loss below is a microbatch mean, not a sum normalized across
            # the accumulation window. Trainer must apply accumulation scaling.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            inputs = dict(inputs)
            labels = inputs.pop("labels")
            inputs.pop("num_items_in_batch", None)
            outputs = model(**inputs)
            logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels)
            return (loss, outputs) if return_outputs else loss

    return ClassificationTrainer


def accumulation_audit():
    """Compare two SGD updates and their gradients to explicit full-window CE.

    Equal-sized CPU microbatches, deterministic order, no clipping or scheduler
    decay. SGD exposes gradient scaling that adaptive optimizers can obscure.
    A kwargs wrapper models a mean-loss implementation accepting unused kwargs.
    """
    import accelerate
    import torch
    import transformers
    from torch.utils.data import SequentialSampler
    from transformers import Trainer, TrainingArguments

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 5)

        def forward(self, input_ids, labels=None, **kwargs):
            logits = self.linear(input_ids)
            result = {"logits": logits}
            if labels is not None:
                result["loss"] = torch.nn.functional.cross_entropy(logits, labels)
            return result

    class RecordingSGD(torch.optim.SGD):
        def __init__(self, params):
            super().__init__(params, lr=.01)
            self.gradients = []

        def step(self, closure=None):
            self.gradients.append(torch.cat([
                p.grad.detach().flatten().cpu().clone()
                for group in self.param_groups for p in group["params"]
            ]))
            return super().step(closure)

    generator = torch.Generator().manual_seed(3407)
    x = torch.randn(32, 4, generator=generator)
    y = torch.arange(32) % 5
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3407)
        initial = Tiny().state_dict()
    results = []
    for accumulation in (1, 16):
        count = accumulation * 2
        reference = Tiny()
        reference.load_state_dict(initial)
        reference_optimizer = RecordingSGD(reference.parameters())
        for start in range(0, count, accumulation):
            reference_optimizer.zero_grad()
            reference(input_ids=x[start:start+accumulation],
                      labels=y[start:start+accumulation])["loss"].backward()
            reference_optimizer.step()
        for mode, parent in (("stock", Trainer), ("explicit_ce", classification_trainer_class())):
            class OrderedTrainer(parent):
                def _get_train_sampler(self, *args, **kwargs):
                    return SequentialSampler(self.train_dataset)

            model = Tiny()
            model.load_state_dict(copy.deepcopy(initial))
            optimizer = RecordingSGD(model.parameters())
            dataset = [{"input_ids": x[i], "labels": y[i]} for i in range(count)]
            with tempfile.TemporaryDirectory(prefix="quant-ai-accumulation-") as directory:
                trainer = OrderedTrainer(
                    model=model,
                    args=TrainingArguments(
                        output_dir=directory, use_cpu=True, max_steps=2,
                        per_device_train_batch_size=1,
                        gradient_accumulation_steps=accumulation,
                        learning_rate=.01, lr_scheduler_type="constant", max_grad_norm=0,
                        save_strategy="no", logging_strategy="no", report_to="none",
                        disable_tqdm=True, seed=3407, dataloader_pin_memory=False,
                    ),
                    train_dataset=dataset, optimizers=(optimizer, None),
                )
                trainer.train()
                gradient_match = len(optimizer.gradients) == 2 and all(
                    torch.allclose(a, b, atol=1e-6, rtol=1e-5)
                    for a, b in zip(optimizer.gradients, reference_optimizer.gradients, strict=True)
                )
                weight_difference = max(float((a-b).abs().max()) for a, b in zip(
                    model.parameters(), reference.parameters(), strict=True,
                ))
                results.append({
                    "mode": mode, "accumulation": accumulation,
                    "accepts_loss_kwargs": trainer.model_accepts_loss_kwargs,
                    "gradient_match": gradient_match,
                    "max_parameter_difference": weight_difference,
                    "passed": gradient_match and weight_difference < 1e-6,
                    "first_gradient_norm_ratio": float(optimizer.gradients[0].norm()
                        / reference_optimizer.gradients[0].norm()),
                })
    return {
        "transformers": transformers.__version__, "torch": torch.__version__,
        "accelerate": accelerate.__version__,
        "trainer_training_step_source": inspect.getsource(Trainer.training_step),
        "cases": results,
        "explicit_ce_passed": all(row["passed"] for row in results if row["mode"] == "explicit_ce"),
        "scope": "Numerical control for this installed Trainer; not proof of the historic runtime "
                 "or of the exact Qwen/PEFT loss path. Equal microbatch sizes only.",
    }
