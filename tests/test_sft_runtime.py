from types import SimpleNamespace

import pytest
import torch
from torch import nn

from quant_ai.sft_runtime import (
    completion_token_ids,
    score_decision_labels,
    tokenization_audit,
)


class FakeTokenizer:
    labels = {"STRONG_SELL": 10, "SELL": 11, "HOLD": 12, "BUY": 13, "STRONG_BUY": 14}

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, return_tensors
    ):
        assert tokenize and return_tensors == "pt"
        prefix = [1, 2, 3]
        if add_generation_prompt:
            return torch.tensor([prefix])
        return torch.tensor([[*prefix, self.labels[messages[-1]["content"]], 99]])

    def __call__(self, label, *, add_special_tokens=False, return_tensors=None):
        values = [self.labels[label]]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([values]))
        return SimpleNamespace(input_ids=values)

    def convert_ids_to_tokens(self, values):
        return [f"token-{value}" for value in values]


class FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, *, input_ids, attention_mask, logits_to_keep):
        assert input_ids.ndim == 2
        assert attention_mask.shape == input_ids.shape
        logits = torch.zeros((1, logits_to_keep, 120), device=input_ids.device)
        return SimpleNamespace(logits=logits)


def test_complete_answer_includes_chat_end_marker():
    tokenizer = FakeTokenizer()
    prompt = [{"role": "user", "content": "facts"}]
    prompt_ids, continuation = completion_token_ids(tokenizer, prompt, "BUY")
    assert prompt_ids.tolist() == [1, 2, 3]
    assert continuation.tolist() == [13, 99]


def test_complete_answer_scoring_accepts_one_dimensional_prompt():
    result = score_decision_labels(
        FakeModel(), FakeTokenizer(), [{"role": "user", "content": "facts"}]
    )
    assert set(result) == set(FakeTokenizer.labels)
    assert sum(result.values()) == pytest.approx(1.0)


def test_tokenization_audit_detects_completion_truncation():
    records = [
        {
            "sample_id": "AAPL.2024-01-01",
            "prompt": [{"role": "user", "content": "facts"}],
            "completion": [{"role": "assistant", "content": "BUY"}],
        }
    ]
    audit = tokenization_audit(FakeTokenizer(), records, max_length=4)
    assert audit["summary"]["truncated"] == 1
    assert audit["summary"]["completion_not_fully_retained"] == 1
    assert audit["label_tokenization"]["BUY"]["continuation_token_ids"] == [13, 99]
