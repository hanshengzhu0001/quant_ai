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
    """Return normalized candidate-label likelihoods in one batched forward pass."""
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    device = next(model.parameters()).device
    prompt_ids = prompt_ids.to(device)
    candidates = [
        tokenizer(label, add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)
        for label in DECISION_LABELS
    ]
    lengths = [prompt_ids.shape[1] + candidate.shape[0] for candidate in candidates]
    maximum = max(lengths)
    pad_id = tokenizer.pad_token_id
    input_ids = torch.full(
        (len(candidates), maximum), pad_id, dtype=torch.long, device=device
    )
    attention_mask = torch.zeros_like(input_ids)
    for index, candidate in enumerate(candidates):
        sequence = torch.cat((prompt_ids[0], candidate))
        input_ids[index, : sequence.shape[0]] = sequence
        attention_mask[index, : sequence.shape[0]] = 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    token_log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    next_tokens = input_ids[:, 1:]
    selected = token_log_probs.gather(-1, next_tokens.unsqueeze(-1)).squeeze(-1)
    scores = []
    prompt_length = prompt_ids.shape[1]
    for index, candidate in enumerate(candidates):
        start = prompt_length - 1
        end = start + candidate.shape[0]
        scores.append(selected[index, start:end].mean())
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
