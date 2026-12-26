# SPDX-License-Identifier: MIT
"""Fit the general-purpose demo model that the try-it page runs in the browser.

Every record is flattened to one text field (all values but the id, joined), so the
model applies to any two lists whatever their columns. It is fitted on the training
pairs of the Abt-Buy product benchmark and calibrated on its validation pairs; test
pairs are never read. The output is a pickle, so it must be built with the same
scikit-learn version the page's Pyodide ships (see demo/README.md).

Sources and settings were chosen by leave-one-benchmark-out transfer, not by the
page's sample (``benchmarks/public/experiments/transfer.md``):

- label memory and the entity classifier are off. Both describe the records of the
  training lists, and a pasted list holds none of them; with them on, the model
  answered 41-46% of the pairs of an unseen benchmark ``unsure`` in short lists.
- Abt-Buy alone. Adding Amazon-Google or Walmart-Amazon did not raise F1 on the
  benchmark left out, and adding WDC Products lowered it on every other one.

    python demo/build_model.py /root/jl-data demo/site/model.jl
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from joinless.engine import FieldSpec, Matcher, Schema

SOURCES = ("abt-buy",)
OPTIONS: dict[str, Any] = {"known_entities": False, "entity_classifier": False}


def flatten(record: dict[str, Any]) -> str:
    return " ".join(
        str(v) for k, v in record.items() if k != "id" and v not in (None, "")
    )


def _read(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main(data: Path, out: Path, sources: tuple[str, ...] = SOURCES) -> None:
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    train: list[tuple[str, str, int]] = []
    valid: list[tuple[str, str, int]] = []
    for bench in sources:
        root = data / bench
        for side, rows in (("left", left), ("right", right)):
            for r in _read(root / f"{side}.jsonl"):
                rows.append({"id": f"{bench}:{r['id']}", "record": flatten(r)})
        for name, pairs in (("train", train), ("valid", valid)):
            for p in _read(root / f"{name}.jsonl"):
                pairs.append(
                    (
                        f"{bench}:{p['left_id']}",
                        f"{bench}:{p['right_id']}",
                        int(p["label"]),
                    )
                )
    matcher = Matcher(Schema([FieldSpec("record", kind="text")]), **OPTIONS)
    matcher.fit(left, right, train, valid)
    matcher.save(out)
    print(matcher.thresholds)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), tuple(sys.argv[3:]) or SOURCES)
