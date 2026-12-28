# SPDX-License-Identifier: MIT
"""Split public benchmarks into what builders may read and what only the scorer may.

Run as the scorer's own OS user. The raw downloads and every test label stay in the
vault (mode 0700); the published side receives train and validation pairs with labels,
and test pairs with neither a label nor any field that gives one away.

    runuser -u scorer -- python -I evals/seal.py VAULT PUBLISHED
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import zipfile
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

Row = dict[str, Any]

TABULAR = ("abt-buy", "amazon-google", "walmart-amazon", "dblp-scholar")
WDC_FIELDS = ("brand", "title", "description", "price", "priceCurrency")
WDC_DEV = {
    "train": "000un_train_large",
    "valid": "000un_valid_large",
    "train_medium": "000un_train_medium",
    "valid_medium": "000un_valid_medium",
    "train_small": "000un_train_small",
    "valid_small": "000un_valid_small",
}
WDC_TESTS = {"wdc-seen": "000un_gs", "wdc-half": "050un_gs", "wdc-unseen": "100un_gs"}


def _order(row: Row) -> str:
    # The source files group rows in ways that can track the label. Ordering by a hash
    # of the identifier leaves nothing to read from position.
    return hashlib.sha256(str(row["pair_id"]).encode()).hexdigest()


def tabular_rows(folder: Path, split: str) -> Iterator[Row]:
    tables = {}
    for side in ("tableA", "tableB"):
        with (folder / f"{side}.csv").open(newline="", encoding="utf-8") as handle:
            tables[side] = {r["id"]: r for r in csv.DictReader(handle)}
    with (folder / f"{split}.csv").open(newline="", encoding="utf-8") as handle:
        for pair in csv.DictReader(handle):
            left, right = pair["ltable_id"], pair["rtable_id"]
            yield {
                "pair_id": f"{left}#{right}",
                "left_id": left,
                "right_id": right,
                "left": {k: v for k, v in tables["tableA"][left].items() if k != "id"},
                "right": {
                    k: v for k, v in tables["tableB"][right].items() if k != "id"
                },
                "label": int(pair["label"]),
            }


def wdc_rows(archive: zipfile.ZipFile, stem: str, *, clusters: bool) -> Iterator[Row]:
    raw = gzip.decompress(archive.read(f"wdcproducts80cc20rnd{stem}.json.gz"))
    for line in raw.decode("utf-8").splitlines():
        source = json.loads(line)
        row: Row = {
            "pair_id": source["pair_id"],
            "left_id": str(source["id_left"]),
            "right_id": str(source["id_right"]),
            "label": int(source["label"]),
        }
        for side in ("left", "right"):
            row[side] = {k: str(source[f"{k}_{side}"] or "") for k in WDC_FIELDS}
            if clusters:
                row[f"{side}_cluster"] = source[f"cluster_id_{side}"]
        yield row


def publish(rows: Iterable[Row], target: Path) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def seal(rows: list[Row], name: str, vault: Path, published: Path) -> None:
    labels = {row["pair_id"]: row["label"] for row in rows}
    if len(labels) != len(rows):
        # Some public test files repeat a pair; the published score counts every row.
        for index, row in enumerate(rows):
            row["pair_id"] = f"{row['pair_id']}#{index}"
        labels = {row["pair_id"]: row["label"] for row in rows}
    (vault / "labels").mkdir(exist_ok=True)
    (vault / "labels" / f"{name}.json").write_text(json.dumps(labels), encoding="utf-8")
    bare = [{k: v for k, v in row.items() if k != "label"} for row in rows]
    print(
        name, "test", publish(sorted(bare, key=_order), published / name / "test.jsonl")
    )


def main(argv: list[str]) -> None:
    vault, published = Path(argv[0]), Path(argv[1])
    for name in TABULAR:
        folder = vault / "raw" / name
        for split in ("train", "valid"):
            count = publish(
                tabular_rows(folder, split), published / name / f"{split}.jsonl"
            )
            print(name, split, count)
        seal(list(tabular_rows(folder, "test")), name, vault, published)
    with zipfile.ZipFile(vault / "raw" / "80pair.zip") as archive:
        for split, stem in WDC_DEV.items():
            rows = wdc_rows(archive, stem, clusters=True)
            print("wdc", split, publish(rows, published / "wdc" / f"{split}.jsonl"))
        for name, stem in WDC_TESTS.items():
            seal(list(wdc_rows(archive, stem, clusters=False)), name, vault, published)


if __name__ == "__main__":
    main(sys.argv[1:])
