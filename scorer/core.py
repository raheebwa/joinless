# SPDX-License-Identifier: MIT
"""Validation, scoring and the append-only ledger."""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path

from scorer.paths import data_root, ledger_path, vault_root

DECISIONS = {"match": 1, "non-match": 0, "unsure": None}


class Refused(Exception):
    """The predictions file is not acceptable; nothing was scored or recorded."""


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise Refused(f"{path.name} line {n}: not JSON ({exc.msg})") from None
            if not isinstance(row, dict):
                raise Refused(f"{path.name} line {n}: not a JSON object")
            rows.append(row)
    return rows


def benchmarks() -> list[str]:
    root = vault_root()
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if (p / "test_labels.jsonl").is_file())


def test_pair_ids(bench: str) -> list[str]:
    """Pair ids from the builder-visible test file (no labels needed)."""
    path = data_root() / bench / "test.jsonl"
    if not path.is_file():
        raise Refused(f"unknown benchmark {bench!r}: {path} not found")
    return [r["pair_id"] for r in _read_jsonl(path)]


def validate(bench: str, pred_path: Path, expected_ids: list[str]) -> dict[str, dict]:
    """Return predictions keyed by pair_id, or raise Refused."""
    if not pred_path.is_file():
        raise Refused(f"{pred_path} not found")
    expected = set(expected_ids)
    preds: dict[str, dict] = {}
    with_decision = 0
    for n, row in enumerate(_read_jsonl(pred_path), 1):
        pid = row.get("pair_id")
        if not isinstance(pid, str):
            raise Refused(f"line {n}: pair_id missing or not a string")
        if pid not in expected:
            raise Refused(f"line {n}: pair_id {pid!r} is not a {bench} test pair")
        if pid in preds:
            raise Refused(f"line {n}: pair_id {pid!r} appears twice")
        label = row.get("label")
        if type(label) is not int or label not in (0, 1):
            raise Refused(f"line {n}: label must be 0 or 1, got {label!r}")
        if "decision" in row:
            decision = row["decision"]
            if decision not in DECISIONS:
                raise Refused(f"line {n}: decision must be match, non-match or unsure")
            forced = DECISIONS[decision]
            if forced is not None and forced != label:
                raise Refused(
                    f"line {n}: decision {decision!r} contradicts label {label}"
                )
            with_decision += 1
        if "probability" in row:
            p = row["probability"]
            if (
                type(p) not in (int, float)
                or isinstance(p, bool)
                or not math.isfinite(p)
                or not 0.0 <= p <= 1.0
            ):
                raise Refused(f"line {n}: probability must be a number in [0, 1]")
        preds[pid] = row
    missing = expected - preds.keys()
    if missing:
        raise Refused(
            f"{len(missing)} test pairs have no prediction, e.g. {min(missing)!r}"
        )
    if with_decision not in (0, len(preds)):
        raise Refused("decision must be given on every line or on none")
    return preds


def prf(gold: list[int], pred: list[int]) -> dict[str, float | int]:
    tp = sum(g == 1 and p == 1 for g, p in zip(gold, pred, strict=True))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, pred, strict=True))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, pred, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(gold),
        "precision": round(100 * precision, 2),
        "recall": round(100 * recall, 2),
        "f1": round(100 * f1, 2),
    }


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score(bench: str, preds: dict[str, dict]) -> dict:
    labels = {
        r["pair_id"]: int(r["label"])
        for r in _read_jsonl(vault_root() / bench / "test_labels.jsonl")
    }
    if labels.keys() != preds.keys():
        raise Refused("vault and test file disagree on pair ids; refusing to score")
    ids = list(labels)
    out: dict = {
        "full": prf([labels[i] for i in ids], [preds[i]["label"] for i in ids])
    }
    subsets = {}
    sub_dir = vault_root() / bench / "subsets"
    for sub in sorted(sub_dir.glob("*.txt")) if sub_dir.is_dir() else []:
        sids = [
            s.strip() for s in sub.read_text(encoding="utf-8").splitlines() if s.strip()
        ]
        if not set(sids) <= labels.keys():
            raise Refused(f"subset {sub.stem} names pairs outside the test set")
        subsets[sub.stem] = prf(
            [labels[i] for i in sids], [preds[i]["label"] for i in sids]
        )
    out["subsets"] = subsets
    if all("decision" in p for p in preds.values()):
        answered = [i for i in ids if preds[i]["decision"] != "unsure"]
        gold = [labels[i] for i in answered]
        pred = [preds[i]["label"] for i in answered]
        errors = sum(g != p for g, p in zip(gold, pred, strict=True))
        out["decisions"] = {
            "unsure_share": round(100 * (len(ids) - len(answered)) / len(ids), 2),
            "answered": prf(gold, pred),
            "errors_per_1000_answered": round(1000 * errors / len(answered), 2)
            if answered
            else None,
        }
    return out


def append_ledger(entry: dict) -> None:
    path = ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(entry, sort_keys=True) + "\n"
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)


def submit(bench: str, pred_path: Path, note: str, engine_commit: str | None) -> dict:
    if not note.strip():
        raise Refused("--note must say what this submission is")
    if bench not in benchmarks():
        raise Refused(f"no vault for benchmark {bench!r}")
    preds = validate(bench, pred_path, test_pair_ids(bench))
    metrics = score(bench, preds)
    entry = {
        "utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "bench": bench,
        "note": note,
        "engine_commit": engine_commit,
        "predictions_sha256": _sha256(pred_path),
        "metrics": metrics,
    }
    append_ledger(entry)
    return entry


def ledger_counts() -> dict[str, int]:
    path = ledger_path()
    counts: dict[str, int] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                bench = json.loads(line).get("bench", "?")
                counts[bench] = counts.get(bench, 0) + 1
    return counts
