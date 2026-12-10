import math

from quant_ai import memory_probe as mp


def tok(t, lp, top):
    return {"token": t, "logprob": lp, "top_logprobs": [{"token": a, "logprob": b} for a, b in top]}


def test_parse_recall_takes_final_label_and_its_probabilities():
    choice = {"message": {"content": "Thinking about up or down... unknown"},
              "logprobs": {"content": [tok("up", -1, []), tok(" unknown", -0.1,
                                        [(" unknown", -0.1), ("up", -2.5), (" Unknown", -4.0)])]}}
    answer, probs = mp.parse_recall(choice)
    assert answer == "unknown"
    assert math.isclose(probs["unknown"], math.exp(-0.1) + math.exp(-4.0))
    assert math.isclose(probs["up"], math.exp(-2.5))


def test_name_match():
    assert mp.name_match('{"company": "Meritage Homes Corp"}', "Meritage Homes Corporation")
    assert not mp.name_match('{"company": "unknown"}', "Meritage Homes Corporation")
    assert not mp.name_match("no json", "Meritage Homes Corporation")
