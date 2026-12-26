# SPDX-License-Identifier: MIT
"""Map the MatchGPT reduced test sets (Peeters et al., arXiv 2310.11244) to our pair_ids.

The MatchGPT task files hold only serialized text, not record ids. Two methods:

* WDC Products: each example is matched by text against the full test set, rebuilding
  the serialization of ``prep_em_tasks.ipynb`` from our records; every example must hit
  exactly one test pair.
* DeepMatcher sets: ``downsample_deepmatcher_tasks.ipynb`` takes all positives (or
  ``positives.sample(250, random_state=42)`` if more) then
  ``negatives.sample(1000, random_state=42)`` from the test set in file order. That is
  reproduced here (pandas' sample is ``RandomState(seed).permutation(n)[:k]``), and
  example i must then equal reproduced pair i by text, which also settles examples
  whose text occurs more than once in the test set.

In both, each example's target must equal our label. If any check fails nothing is
written for that benchmark and the problem is reported. Run isolated, like ``scorer.prepare``::

    python -I -c "import sys; sys.path.insert(0, '<repo>'); \\
        from scorer.map_matchgpt import main; main(['<matchgpt>/LLMForEM/tasks'])"
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from scorer.paths import data_root, vault_root

SUBSET_NAME = "matchgpt-sampled"
TASKS = {
    "abt-buy": "abt-buy-sampled-gs_general-simple-force.json",
    "amazon-google": "amazon-google-sampled-gs_general-simple-force.json",
    "walmart-amazon": "walmart-amazon-sampled-gs_general-simple-force.json",
    "dblp-scholar": "dblp-scholar-sampled-gs_general-simple-force.json",
    "wdc-products": "wdcproducts-80cc-seen-sampled-250-gs-2_general-simple-force.json",
}
# Fields and word limits in the order MatchGPT serializes them.
LAYOUT: dict[str, list[tuple[str, int | None]]] = {
    "abt-buy": [("name", 50), ("price", None)],
    "amazon-google": [("manufacturer", 5), ("title", 50), ("price", None)],
    "walmart-amazon": [("brand", 5), ("title", 50), ("modelno", 10), ("price", None)],
    "dblp-scholar": [("authors", 50), ("title", 50), ("venue", 10), ("year", None)],
    "wdc-products": [("brand", 5), ("title", 50), ("priceCurrency", 5), ("price", 5)],
}
_NUM = re.compile(r"^\d+(?:\.\d+)?$")
_INPUT = re.compile(r"^Entity 1: '(.*)'\nEntity 2: '(.*)'$", re.DOTALL)


def _norm(text: str) -> str:
    # pandas turned some prices and years into floats (``6.5600000000000005``, ``2003.0``)
    out = []
    for tok in text.lower().split():
        if _NUM.match(tok) and "." in tok:
            tok = f"{float(tok):.6f}".rstrip("0").rstrip(".")
        out.append(tok)
    return " ".join(out)


def _serialize(rec: dict, layout: list[tuple[str, int | None]]) -> str:
    parts = []
    for field, limit in layout:
        value = rec.get(field) or ""
        if limit is not None:
            value = " ".join(value.split(" ")[:limit]).strip()
        parts.append(value)
    return _norm(" ".join(parts))


def _rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _sample(n: int, k: int, seed: int = 42) -> list[int]:
    import numpy as np  # only this offline mapping step needs numpy

    return [int(x) for x in np.random.RandomState(seed).permutation(n)[:k]]


def map_bench(bench: str, task_file: Path) -> tuple[list[str] | None, dict]:
    d = data_root() / bench
    left = {r["id"]: r for r in _rows(d / "left.jsonl")}
    right = {r["id"]: r for r in _rows(d / "right.jsonl")}
    labels = {
        r["pair_id"]: r["label"]
        for r in _rows(vault_root() / bench / "test_labels.jsonl")
    }
    test = _rows(d / "test.jsonl")
    key = {
        r["pair_id"]: (
            _serialize(left[r["left_id"]], LAYOUT[bench]),
            _serialize(right[r["right_id"]], LAYOUT[bench]),
        )
        for r in test
    }
    examples = json.loads(task_file.read_text(encoding="utf-8"))["examples"]
    texts = []
    for ex in examples:
        m = _INPUT.match(ex["input"])
        texts.append((_norm(m.group(1)), _norm(m.group(2))) if m else None)
    report: dict[str, Any] = {
        "method": "",
        "examples": len(examples),
        "text_mismatch": 0,
        "ambiguous": 0,
        "label_disagree": 0,
        "duplicates": 0,
    }
    if bench == "wdc-products":
        report["method"] = "text"
        index: dict[tuple[str, str], list[str]] = defaultdict(list)
        for pid, k in key.items():
            index[k].append(pid)
        mapped = []
        for t in texts:
            hits = index.get(t, []) if t else []
            if len(hits) != 1:
                report["text_mismatch" if not hits else "ambiguous"] += 1
                continue
            mapped.append(hits[0])
    else:
        report["method"] = "reproduced sampling, checked by text"
        pos = [r["pair_id"] for r in test if labels[r["pair_id"]] == 1]
        neg = [r["pair_id"] for r in test if labels[r["pair_id"]] == 0]
        if len(pos) > 250:
            pos = [pos[i] for i in _sample(len(pos), 250)]
        mapped = pos + [neg[i] for i in _sample(len(neg), 1000)]
        if len(mapped) != len(examples):
            report["text_mismatch"] = abs(len(mapped) - len(examples))
        report["text_mismatch"] += sum(
            key[p] != t for p, t in zip(mapped, texts, strict=False)
        )
    report["label_disagree"] = sum(
        labels[p] != ex["target_scores"]["Yes"]
        for p, ex in zip(mapped, examples, strict=False)
    )
    report["duplicates"] = len(mapped) - len(set(mapped))
    ok = (
        len(mapped) == len(examples)
        and report["text_mismatch"] == 0
        and report["ambiguous"] == 0
        and report["label_disagree"] == 0
        and report["duplicates"] == 0
    )
    return (mapped if ok else None), report


def main(argv: list[str]) -> int:
    tasks = Path(argv[0])
    status = 0
    for bench, name in TASKS.items():
        mapped, report = map_bench(bench, tasks / name)
        if mapped is None:
            status = 1
            print(f"{bench}: NOT MAPPED {report}")
            continue
        out = vault_root() / bench / "subsets" / f"{SUBSET_NAME}.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(p + "\n" for p in mapped), encoding="utf-8")
        print(f"{bench}: mapped {len(mapped)} pairs -> {out} {report}")
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
