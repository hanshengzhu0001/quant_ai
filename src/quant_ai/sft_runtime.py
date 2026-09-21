"""Runtime helpers for reproducible decision-only QLoRA evaluation."""

from __future__ import annotations

import json
import random
import re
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


def completion_token_ids(
    tokenizer: Any, prompt: list[dict[str, str]], label: str
) -> tuple[Any, Any]:
    """Return prompt and exact chat-templated assistant continuation token IDs."""
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )[0]
    full_ids = tokenizer.apply_chat_template(
        [*prompt, {"role": "assistant", "content": label}],
        tokenize=True,
        add_generation_prompt=False,
        return_tensors="pt",
    )[0]
    if full_ids.shape[0] <= prompt_ids.shape[0] or not torch.equal(
        full_ids[: prompt_ids.shape[0]], prompt_ids
    ):
        raise ValueError("Chat template does not preserve the generation-prompt prefix")
    return prompt_ids, full_ids[prompt_ids.shape[0] :]


def _score_candidates(
    model: Any,
    prompt_ids: Any,
    candidates: list[Any],
    *,
    length_normalize: bool,
) -> Any:
    import torch

    device = next(model.parameters()).device
    prompt_ids = prompt_ids.to(device)
    scores = []
    for candidate in candidates:
        candidate = candidate.to(device)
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
        selected = token_log_probs[indexes, candidate]
        scores.append(selected.mean() if length_normalize else selected.sum())
        del input_ids, attention_mask, logits, token_log_probs
    return torch.stack(scores)


def score_decision_labels(
    model: Any, tokenizer: Any, prompt: list[dict[str, str]]
) -> dict[str, float]:
    """Score complete chat answers, including the assistant end marker."""
    import torch

    pairs = [completion_token_ids(tokenizer, prompt, label) for label in DECISION_LABELS]
    prompt_ids = pairs[0][0]
    if any(not torch.equal(pair[0], prompt_ids) for pair in pairs[1:]):
        raise ValueError("Candidate prompts differ")
    scores = _score_candidates(
        model, prompt_ids, [pair[1] for pair in pairs], length_normalize=False
    )
    probabilities = torch.softmax(scores, dim=0).detach().cpu().tolist()
    return dict(zip(DECISION_LABELS, probabilities, strict=True))


def score_legacy_label_means(
    model: Any, tokenizer: Any, prompt: list[dict[str, str]]
) -> dict[str, float]:
    """Reproduce v1 evaluation: raw label mean likelihood without end marker."""
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )[0]
    candidates = [
        tokenizer(label, add_special_tokens=False, return_tensors="pt").input_ids[0]
        for label in DECISION_LABELS
    ]
    scores = _score_candidates(model, prompt_ids, candidates, length_normalize=True)
    probabilities = torch.softmax(scores, dim=0).detach().cpu().tolist()
    return dict(zip(DECISION_LABELS, probabilities, strict=True))


def greedy_decision(model: Any, tokenizer: Any, prompt: list[dict[str, str]]) -> dict[str, Any]:
    import torch

    prompt_ids = tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(next(model.parameters()).device)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=prompt_ids,
            attention_mask=torch.ones_like(prompt_ids),
            do_sample=False,
            max_new_tokens=12,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(generated[0, prompt_ids.shape[1] :], skip_special_tokens=True).strip()
    match = re.search(r"(?<![A-Z_])(STRONG_SELL|STRONG_BUY|SELL|HOLD|BUY)(?![A-Z_])", text)
    return {"prediction": match.group(1) if match else None, "text": text}


def tokenization_audit(
    tokenizer: Any, records: list[dict[str, Any]], *, max_length: int = 4096
) -> dict[str, Any]:
    labels = {}
    first_prompt = records[0]["prompt"]
    for label in DECISION_LABELS:
        prompt_ids, continuation = completion_token_ids(tokenizer, first_prompt, label)
        raw = tokenizer(label, add_special_tokens=False).input_ids
        labels[label] = {
            "raw_token_ids": raw,
            "raw_tokens": tokenizer.convert_ids_to_tokens(raw),
            "continuation_token_ids": continuation.tolist(),
            "continuation_tokens": tokenizer.convert_ids_to_tokens(continuation.tolist()),
        }
    lengths = []
    for record in records:
        label = record["completion"][0]["content"]
        prompt_ids, continuation = completion_token_ids(tokenizer, record["prompt"], label)
        full_length = int(prompt_ids.shape[0] + continuation.shape[0])
        retained = max(0, min(int(continuation.shape[0]), max_length - int(prompt_ids.shape[0])))
        lengths.append(
            {
                "sample_id": record["sample_id"],
                "prompt_tokens": int(prompt_ids.shape[0]),
                "completion_tokens": int(continuation.shape[0]),
                "full_tokens": full_length,
                "retained_completion_tokens": retained,
                "truncated": full_length > max_length,
                "completion_fully_retained": retained == int(continuation.shape[0]),
            }
        )
    return {
        "max_length": max_length,
        "label_tokenization": labels,
        "records": lengths,
        "summary": {
            "count": len(lengths),
            "truncated": sum(item["truncated"] for item in lengths),
            "completion_not_fully_retained": sum(
                not item["completion_fully_retained"] for item in lengths
            ),
            "maximum_full_tokens": max(item["full_tokens"] for item in lengths),
            "minimum_retained_completion_tokens": min(
                item["retained_completion_tokens"] for item in lengths
            ),
        },
    }


def evaluate_records(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    scorer: Any = score_decision_labels,
) -> dict[str, Any]:
    targets, probabilities, predictions = [], [], []
    for record in records:
        target = record["completion"][0]["content"]
        row = scorer(model, tokenizer, record["prompt"])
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
            "Softmax over conditional likelihood for the five constrained answers."
        ),
    }


def evaluate_greedy_records(
    model: Any, tokenizer: Any, records: list[dict[str, Any]]
) -> dict[str, Any]:
    targets, probability_rows, outputs = [], [], []
    for record in records:
        target = record["completion"][0]["content"]
        generated = greedy_decision(model, tokenizer, record["prompt"])
        prediction = generated["prediction"]
        probabilities = {
            label: float(label == prediction) if prediction else 1 / len(DECISION_LABELS)
            for label in DECISION_LABELS
        }
        targets.append(target)
        probability_rows.append(probabilities)
        outputs.append(
            {
                "sample_id": record["sample_id"],
                "target": target,
                **generated,
            }
        )
    return {
        "metrics": classification_metrics(targets, probability_rows),
        "outputs": outputs,
        "invalid_outputs": sum(item["prediction"] is None for item in outputs),
    }
