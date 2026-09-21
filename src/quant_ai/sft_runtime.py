"""Runtime helpers for reproducible decision-only QLoRA evaluation."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from quant_ai.sft_dataset import DECISION_LABELS
from quant_ai.sft_metrics import classification_metrics


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        return


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def score_decision_labels(
    model: Any, tokenizer: Any, prompt: list[dict[str, str]]
) -> dict[str, float]:
    """Score exact labels without materializing sequence-wide vocabulary logits."""
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    device = next(model.parameters()).device
    prompt_ids = prompt_ids.to(device)
    scores = []
    for label in DECISION_LABELS:
        candidate = tokenizer(
            label, add_special_tokens=False, return_tensors="pt"
        ).input_ids[0].to(device)
        # The final input token predicts nothing we need. Omitting it means the
        # last N logits predict exactly the N candidate tokens. Qwen's
        # logits_to_keep avoids allocating [sequence, vocabulary] logits.
        input_ids = torch.cat((prompt_ids[0], candidate[:-1])).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        with torch.inference_mode():
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                logits_to_keep=int(candidate.shape[0]),
            ).logits[0]
        token_log_probs = torch.log_softmax(logits.float(), dim=-1)
        indexes = torch.arange(candidate.shape[0], device=device)
        scores.append(token_log_probs[indexes, candidate].mean())
        del input_ids, attention_mask, logits, token_log_probs
    probabilities = torch.softmax(torch.stack(scores), dim=0).detach().cpu().tolist()
    return dict(zip(DECISION_LABELS, probabilities, strict=True))


def evaluate_records(model: Any, tokenizer: Any, records: list[dict[str, Any]]) -> dict[str, Any]:
    targets, probabilities, predictions = [], [], []
    for record in records:
        target = record["completion"][0]["content"]
        row = score_decision_labels(model, tokenizer, record["prompt"])
        prediction = max(row, key=row.get)
        targets.append(target)
        probabilities.append(row)
        predictions.append(
            {
                "sample_id": record["sample_id"],
                "target": target,
                "prediction": prediction,
                "probabilities": row,
            }
        )
    return {
        "metrics": classification_metrics(targets, probabilities),
        "predictions": predictions,
        "scoring": (
            "Softmax over mean conditional token log-likelihood for the five exact labels."
        ),
    }
