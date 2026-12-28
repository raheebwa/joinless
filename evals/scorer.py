# SPDX-License-Identifier: MIT
"""Score a prediction file against labels its author cannot read.

Runs as the scorer's own OS user. Answers with aggregate counts only, never with which
pairs were wrong, and appends every submission to a log, so the number of attempts is
part of the published result rather than something to take on trust.

    runuser -u scorer -- python -I evals/scorer.py VAULT BENCHMARK NOTE < predictions.jsonl

One JSON object per line: {"pair_id": ..., "match": 0|1, "unsure": optional 0|1}.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import UTC, datetime
from pathlib import Path

BUDGET = 10


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def interval(
    outcomes: list[tuple[int, int]], rounds: int = 1000
) -> tuple[float, float]:
    """95% bootstrap interval for F1 over (label, answer) pairs."""
    rng = random.Random(0)
    values = []
    for _ in range(rounds):
        sample = rng.choices(outcomes, k=len(outcomes))
        tp = sum(a & b for a, b in sample)
        values.append(
            f1(tp, sum(b for _, b in sample) - tp, sum(a for a, _ in sample) - tp)
        )
    values.sort()
    return values[int(0.025 * rounds)], values[int(0.975 * rounds) - 1]


def score(
    labels: dict[str, int], answers: dict[str, tuple[int, int]]
) -> dict[str, object]:
    if set(labels) != set(answers):
        missing, extra = (
            len(set(labels) - set(answers)),
            len(set(answers) - set(labels)),
        )
        raise SystemExit(f"rejected: {missing} pair(s) unanswered, {extra} unknown")
    outcomes = [(labels[k], answers[k][0]) for k in labels]
    tp = sum(a & b for a, b in outcomes)
    fp = sum(b for _, b in outcomes) - tp
    fn = sum(a for a, _ in outcomes) - tp
    low, high = interval(outcomes)
    sure = [(labels[k], answers[k][0]) for k in labels if not answers[k][1]]
    sure_tp = sum(a & b for a, b in sure)
    return {
        "pairs": len(outcomes),
        "precision": round(100 * tp / max(tp + fp, 1), 2),
        "recall": round(100 * tp / max(tp + fn, 1), 2),
        "f1": round(100 * f1(tp, fp, fn), 2),
        "f1_ci95": [round(100 * low, 2), round(100 * high, 2)],
        "unsure": len(outcomes) - len(sure),
        "f1_when_sure": round(
            100
            * f1(
                sure_tp,
                sum(b for _, b in sure) - sure_tp,
                sum(a for a, _ in sure) - sure_tp,
            ),
            2,
        ),
    }


def main(argv: list[str]) -> None:
    vault, benchmark, note = Path(argv[0]), argv[1], argv[2]
    raw = sys.stdin.read()
    log = vault / "submissions.jsonl"
    past = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    used = sum(json.loads(line)["benchmark"] == benchmark for line in past)
    if used >= BUDGET:
        raise SystemExit(f"rejected: the budget of {BUDGET} submissions is spent")
    labels = json.loads(
        (vault / "labels" / f"{benchmark}.json").read_text(encoding="utf-8")
    )
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    answers = {r["pair_id"]: (int(r["match"]), int(r.get("unsure", 0))) for r in rows}
    entry = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "benchmark": benchmark,
        "attempt": used + 1,
        "note": note,
        "sha256": hashlib.sha256(raw.encode()).hexdigest(),
        **score(labels, answers),
    }
    with log.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    print(json.dumps(entry))


if __name__ == "__main__":
    main(sys.argv[1:])
