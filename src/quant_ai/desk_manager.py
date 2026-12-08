"""Optional GLM allocation challenger for a sealed weekly paper decision."""

import argparse
import fcntl
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from quant_ai.course_glm import COURSE_MODEL, course_generator
from quant_ai.model_desk import VERSION, persist, shadow_session


class Proposal(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trend_weight_pct: Literal[40, 50, 60]
    cited_metric: Literal["trend_net_63", "pullback_net_63"]
    rationale: str = Field(min_length=1, max_length=300)


PACKET_KEYS = ("trend", "pullback", "trend_net_63", "pullback_net_63")


def allocation_prompt(packet):
    """The registered glm-allocation-v1 prompt. Shared by the forward arm and offline replay."""
    return (
        "Allocate between two registered SPY models for the next weekly rebalance. "
        "Trend targets 50% above its 200-session average. Pullback targets 50% after a "
        "negative five-session return. Otherwise each targets cash. The packet contains "
        "current target fractions and 63-session standalone net returns. Use only this "
        "packet. Choose trend budget percent 40, 50 or 60 and cite a supplied metric. "
        "The engine assigns the remainder to pullback. Give one short reason.\n"
        + json.dumps(packet, sort_keys=True)
    )


def propose(receipt_path, generate, *, clock=lambda: datetime.now(timezone.utc)):
    """One response per sealed date. Equal weights were committed at capture."""
    raw = receipt_path.read_bytes()
    book = json.loads(raw)
    if book["mode"] != "shadow" or book["version"] != VERSION:
        raise ValueError("Expected a forward model desk receipt")
    day = book["decision_session"]
    if receipt_path.stem != day or receipt_path.parent.name != "shadow":
        raise ValueError("Unexpected forward receipt location")
    fingerprint = hashlib.sha256(raw).hexdigest()
    folder = receipt_path.parent.parent / "glm"
    folder.mkdir(exist_ok=True)
    path = folder / receipt_path.name
    with (folder / f"{day}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            result = json.loads(path.read_text())
            if result["receipt_sha256"] != fingerprint:
                raise ValueError("Sealed model input changed")
            return result
        now = clock()
        next_open = shadow_session(day, now)
        if next_open != book["next_open"] or pd.Timestamp(book["observed_at"]) > now:
            raise ValueError("Invalid forward clock")
        source = book["input"]
        if hashlib.sha256(Path(source["path"]).read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Input price snapshot changed")
        scores = book["target_fractions_and_scores"]
        packet = {k: scores[k] for k in PACKET_KEYS}
        prompt = allocation_prompt(packet)
        weight = 0.5
        result = dict(
            receipt_sha256=fingerprint,
            prompt=prompt,
            model=COURSE_MODEL,
            version="glm-allocation-v1",
            decision_session=day,
            next_open=next_open,
            orders_sent=0,
            fallback="equal",
            started=now.isoformat(),
        )
        try:
            proposal = generate(prompt)
            result["proposal"] = proposal.model_dump()
            if clock() >= pd.Timestamp(next_open):
                result["status"] = "late_fallback"
            else:
                weight = proposal.trend_weight_pct / 100
                result["status"] = "proposed"
        except (RuntimeError, ValueError, TimeoutError) as exc:
            result.update(status="error_fallback", error_type=type(exc).__name__)
        result.update(
            trend_weight=weight,
            target_fraction=weight * packet["trend"] + (1 - weight) * packet["pullback"],
            finished=clock().isoformat(),
        )
        persist(path, (json.dumps(result, indent=2, allow_nan=False) + "\n").encode())
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()

    def generate(prompt):
        from quant_ai.course_glm import resolve_course_key

        key = resolve_course_key()
        if not key:
            raise SystemExit("Set COURSE_API_KEY or the course config in ~/.claude/settings.json")
        return course_generator(key)("model allocator", prompt, Proposal)

    result = propose(args.receipt, generate)
    print(result["decision_session"], result["status"], result["target_fraction"])


if __name__ == "__main__":
    main()
