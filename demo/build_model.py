# SPDX-License-Identifier: MIT
"""Fit the general-purpose demo model that the try-it page runs in the browser.

Every record is flattened to one text field (all values but the id, joined), so the
model applies to any two lists whatever their columns. It is fitted on the training
pairs of the four DeepMatcher benchmarks and calibrated on their validation pairs;
test pairs are never read. The output is a pickle, so it must be built with the same
scikit-learn version the page's Pyodide ships (see demo/README.md).

    python demo/build_model.py /root/jl-data demo/site/model.jl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from joinless.engine import FieldSpec, Matcher, Schema

SOURCES = ("abt-buy", "amazon-google", "walmart-amazon", "dblp-scholar")


def flatten(record: dict[str, Any]) -> str:
    return " ".join(
        str(v) for k, v in record.items() if k != "id" and v not in (None, "")
    )


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(data: Path, out: Path) -> None:
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    train: list[tuple[str, str, int]] = []
    valid: list[tuple[str, str, int]] = []
    for bench in SOURCES:
        root = data / bench
        for side, rows in (("left", left), ("right", right)):
            for r in _read(root / f"{side}.jsonl"):
                rows.append({"id": f"{bench}:{r['id']}", "record": flatten(r)})
        for name, pairs in (("train", train), ("valid", valid)):
            for p in _read(root / f"{name}.jsonl"):
                pairs.append(
                    (f"{bench}:{p['left_id']}", f"{bench}:{p['right_id']}", int(p["label"]))
                )
    matcher = Matcher(Schema([FieldSpec("record", kind="text")]))
    matcher.fit(left, right, train, valid)
    matcher.save(out)
    print(matcher.thresholds)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
