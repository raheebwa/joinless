# SPDX-License-Identifier: MIT
"""Build the builder-visible data and the scorer's vault from raw benchmark downloads.

Run isolated (``-I``) so nothing in the raw folders can shadow a module::

    python -I -c "import sys; sys.path.insert(0, '<repo>'); \
        from scorer.prepare import main; main(['/root/jl-raw'])"

Raw downloads are untrusted data: this module only
parses CSV and gzipped JSON lines from them and never executes anything they hold.

Inputs under <raw_root>:
  <Name>/tableA.csv tableB.csv train.csv valid.csv test.csv   (DeepMatcher layout)
  wdc/x80/wdcproducts80cc20rnd000un_<split>.json.gz           (WDC Products 80% cc)

Outputs: JL_DATA (default /root/jl-data) and JL_VAULT (default /root/jl-vault).
"""

from __future__ import annotations

import csv
import gzip
import json
import sys
from pathlib import Path

from scorer.paths import data_root, vault_root

DEEPMATCHER = {
    "abt-buy": "Abt-Buy",
    "amazon-google": "Amazon-Google",
    "walmart-amazon": "Walmart-Amazon",
    "dblp-scholar": "DBLP-GoogleScholar",
}
WDC_PREFIX = "wdcproducts80cc20rnd000un_"
WDC_FIELDS = ("title", "brand", "description", "price", "priceCurrency")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _table(path: Path) -> list[dict]:
    out = []
    for row in _read_csv(path):
        rec: dict[str, str | None] = {"id": row["id"]}
        for key, value in row.items():
            if key != "id":
                rec[key] = value if value != "" else None
        out.append(rec)
    return out


def _pairs(path: Path, left: set[str], right: set[str]) -> list[dict]:
    out = []
    for row in _read_csv(path):
        lid, rid, label = row["ltable_id"], row["rtable_id"], int(row["label"])
        if lid not in left or rid not in right or label not in (0, 1):
            raise ValueError(f"{path}: bad pair {row}")
        out.append({"left_id": lid, "right_id": rid, "label": label})
    return out


def _emit(
    bench: str,
    left: list[dict],
    right: list[dict],
    splits: dict[str, list[dict]],
    test: list[dict],
) -> None:
    d = data_root() / bench
    v = vault_root() / bench
    _write_jsonl(d / "left.jsonl", left)
    _write_jsonl(d / "right.jsonl", right)
    for name, rows in splits.items():
        _write_jsonl(d / f"{name}.jsonl", rows)
    pub, labels = [], []
    for i, row in enumerate(test):
        pid = f"{bench}-test-{i}"
        pub.append(
            {"pair_id": pid, "left_id": row["left_id"], "right_id": row["right_id"]}
        )
        labels.append({"pair_id": pid, "label": row["label"]})
    _write_jsonl(d / "test.jsonl", pub)
    _write_jsonl(v / "test_labels.jsonl", labels)


def prepare_deepmatcher(raw: Path, bench: str) -> None:
    src = raw / DEEPMATCHER[bench]
    left, right = _table(src / "tableA.csv"), _table(src / "tableB.csv")
    lids, rids = {r["id"] for r in left}, {r["id"] for r in right}
    if len(lids) != len(left) or len(rids) != len(right):
        raise ValueError(f"{bench}: duplicate record ids")
    splits = {s: _pairs(src / f"{s}.csv", lids, rids) for s in ("train", "valid")}
    test = _pairs(src / "test.csv", lids, rids)
    _emit(bench, left, right, splits, test)


def _wdc_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _str_or_none(value: object) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def prepare_wdc(raw: Path) -> None:
    src = raw / "wdc" / "x80"
    names = {
        "train_large": "train_large",
        "train_medium": "train_medium",
        "train_small": "train_small",
        "valid": "valid_large",
        "valid_medium": "valid_medium",
        "valid_small": "valid_small",
    }
    raw_splits = {
        k: _wdc_rows(src / f"{WDC_PREFIX}{v}.json.gz") for k, v in names.items()
    }
    raw_test = _wdc_rows(src / f"{WDC_PREFIX}gs.json.gz")
    offers: dict[str, dict[str, dict]] = {"left": {}, "right": {}}
    for rows in [*raw_splits.values(), raw_test]:
        for row in rows:
            for side in ("left", "right"):
                oid = str(row[f"id_{side}"])
                rec: dict[str, str | None] = {"id": oid}
                for f in WDC_FIELDS:
                    rec[f] = _str_or_none(row.get(f"{f}_{side}"))
                seen = offers[side].get(oid)
                if seen is not None and seen != rec:
                    raise ValueError(f"wdc: offer {oid} differs between pairs")
                offers[side][oid] = rec

    def conv(rows: list[dict]) -> list[dict]:
        out = []
        for r in rows:
            if int(r["label"]) not in (0, 1):
                raise ValueError(f"wdc: bad label {r['label']!r}")
            out.append(
                {
                    "left_id": str(r["id_left"]),
                    "right_id": str(r["id_right"]),
                    "label": int(r["label"]),
                }
            )
        return out

    splits = {k: conv(v) for k, v in raw_splits.items()}
    splits["train"] = splits["train_large"]
    _emit(
        "wdc-products",
        sorted(offers["left"].values(), key=lambda r: int(r["id"])),
        sorted(offers["right"].values(), key=lambda r: int(r["id"])),
        splits,
        conv(raw_test),
    )


def main(argv: list[str]) -> int:
    raw = Path(argv[0]) if argv else Path("/root/jl-raw")
    for bench in DEEPMATCHER:
        prepare_deepmatcher(raw, bench)
    prepare_wdc(raw)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
