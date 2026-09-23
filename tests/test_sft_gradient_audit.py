from types import SimpleNamespace

import numpy as np
import pytest

from quant_ai.sft_gradient_audit import compare_logits, optimizer_membership, trace_updates


def test_logit_parity_checks_values_and_shapes():
    x = np.eye(5)
    assert compare_logits(x, x)["passed"]
    assert not compare_logits(x, x + 1)["passed"]
    with pytest.raises(ValueError, match="shapes"):
        compare_logits(x, x[:1])


def test_lora_a_can_start_zero_but_update_on_later_steps():
    torch = pytest.importorskip("torch")

    class TinyAdapter(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lora_A = torch.nn.Linear(5, 2, bias=False)
            self.lora_B = torch.nn.Linear(2, 5, bias=False)
            torch.nn.init.zeros_(self.lora_B.weight)
            self.score = torch.nn.Linear(5, 5)

        def forward(self, input_ids, labels):
            return SimpleNamespace(logits=self.score(
                input_ids + self.lora_B(self.lora_A(input_ids)),
            ))

    torch.manual_seed(3)
    model = TinyAdapter()
    optimizer = torch.optim.Adam(model.score.parameters())
    assert optimizer_membership(model, optimizer)["missing"]
    batches = [{"input_ids": torch.eye(5)[i:i+1], "labels": torch.tensor([i])}
               for i in range(5)]
    report = trace_updates(model, batches, steps=3, learning_rate=.001)
    assert report["history"][0]["groups"]["lora_A"]["gradient_norm"] == 0
    assert report["all_expected_groups_updated"]
    assert not report["optimizer_membership"]["missing"]
