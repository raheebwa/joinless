# SPDX-License-Identifier: MIT
"""Labelled pairs from public records too old for the fresh test, to fit ready-made models on.

    python evals/history.py --out /srv/joinless-data --raw DIR --tested /srv/joinless-fresh/dryrun

The sources are those of the fresh test, so the two are kept apart by date and by record:
nothing dated in or after December 2026 is read, and no record of a fresh collection. The
label is the identifier both records carry, which is then taken out of both. A run that was
cut short goes on where it stopped when given the same command.
"""

from __future__ import annotations

import argparse
import gzip
import random
import re
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from itertools import groupby
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script, only evals/ itself is on the path
    sys.path.insert(0, str(ROOT))

from evals import fresh_sources as sources
from evals.fresh import CANDIDATES, FITTED_SEED, Json, _hashed, _list, _read, _write
from evals.fresh_sources import Record, Source, Web
from joinless.engine.index import Index
from joinless.engine.types import Row

CUT = date(2026, 12, 1)
LAST = CUT - timedelta(days=1)
SEED = FITTED_SEED  # evals/fresh.py finds the records by it, to leave them out
QUERIES = 550  # ten candidates each
FEWEST_MATCHES = 400
VALID = 0.25


def open_food_facts_export(web: Web) -> Iterator[Record]:
    """Products sold in the United States, as they stood before the cut."""
    url = "https://static.openfoodfacts.org/data/en.openfoodfacts.org.products.csv.gz"
    with gzip.open(web.save(url), "rb") as lines:
        header = next(lines).decode().rstrip("\n").split("\t")
        for line in lines:
            if b"en:united-states" not in line:
                continue
            item = dict(
                zip(header, line.decode().rstrip("\n").split("\t"), strict=False)
            )
            # What came from the USDA's list or from the maker copies the other side.
            origin = item["creator"] + item["last_modified_by"]
            if "usda" in origin or item["brand_owner"] or item["owner"]:
                continue
            if item["product_name"]:
                changed = datetime.fromtimestamp(int(item["last_modified_t"]), UTC)
                yield Record(
                    item["code"],
                    {
                        "name": sources._text(item["product_name"]),
                        "brand": sources._text(item["brands"]),
                        "size": sources._text(item["quantity"]),
                    },
                    sources.gtin(item["code"]),
                    changed.date().isoformat(),
                )


def barcode(code: str) -> bool:
    """Whether the last digit is the one the others call for; typed codes often fail."""
    digits = [int(c) for c in reversed(code)]
    return (sum(digits[::2]) + 3 * sum(digits[1::2])) % 10 == 0


@dataclass(frozen=True, slots=True)
class Past:
    left: Callable[[Web], Iterable[Record]]
    right: Callable[[Web, list[Record]], Iterable[Record]]
    sound: Callable[[str], bool]
    naming: tuple[str, ...]
    telling: tuple[str, ...]
    sources: tuple[Source, Source]
    credit: tuple[str, str]
    caution: str = ""


_EXPORT = Source(
    "Open Food Facts full export",
    "ODbL 1.0; attribution, and share-alike if the data is passed on",
    "https://world.openfoodfacts.org/data",
)
_AWARDS, _ARTICLES = date(2026, 10, 1), date(2026, 11, 16)
PAST = {
    "companies": Past(
        lambda web: sources.find_a_tender(web, _AWARDS, LAST),
        lambda web, left: sources.companies_house(web, _AWARDS, left),
        lambda number: True,
        ("name",),
        ("postcode",),
        sources.DOMAINS["companies"].sources,
        (
            "Contains public sector information licensed under the Open Government Licence v3.0.",
            "Contains Companies House data.",
        ),
        "Only the newest register can be had. New companies and new names since the cut are left "
        "out by their dates, but a changed address has no date and cannot be seen.",
    ),
    "papers": Past(
        lambda web: sources.arxiv(web, _ARTICLES, LAST),
        lambda web, left: sources.crossref(
            web, _ARTICLES, left, until=LAST, named_since=date(2000, 1, 1)
        ),
        # A preprint server's own DOI would call the preprint and its article two works.
        lambda doi: (
            not doi.startswith(("10.48550/", "10.1101/", "10.21203/", "10.2139/"))
        ),
        ("title",),
        (),
        sources.DOMAINS["papers"].sources,
        (
            "Thank you to arXiv for use of its open access interoperability.",
            "Bibliographic metadata from Crossref.",
        ),
    ),
    "products": Past(
        open_food_facts_export,
        lambda web, left: sources.food_data_central(web, CUT, left),
        barcode,
        ("name", "brand"),
        ("brand", "size"),
        (_EXPORT, sources.DOMAINS["products"].sources[1]),
        (
            "Contains data from Open Food Facts, available under the Open Database License.",
            "Source: USDA Agricultural Research Service, FoodData Central, fdc.nal.usda.gov.",
        ),
    ),
}


def tested(folder: Path) -> Callable[[str, str], bool]:
    """Whether a fresh collection shows a record; it holds ids hashed with its own seed."""
    seed = next(_read(folder / "manifest.jsonl"))["seed"]
    seen = set()
    for path in sorted((folder / "pairs").glob("*.context.jsonl")):
        for row in _read(path):
            seen.add(row["left_id"])
            seen.update(c["right_id"] for c in row["candidates"])
    return lambda side, key: _hashed(seed, side, key) in seen


def _usable(
    records: Iterable[Record], side: str, past: Past, shown: Callable[[str, str], bool]
) -> Iterator[Record]:
    for record in records:
        if (
            record.shared_id
            and past.sound(record.shared_id)
            and "" < record.dated < CUT.isoformat()
            and not shown(side, record.key)
        ):
            yield record


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) - {"and", "limited", "ltd"}


def indistinct(left: dict[str, str], right: dict[str, str], past: Past) -> bool:
    """Same name, and no telling field that both give differs.

    A careful reader answers "same" or "cannot tell" to such a pair. Calling it different on
    the word of an identifier would teach a model the second barcode of one product.
    """
    # A brand is often written into the name, so the name is also compared with it.
    if not any(
        _words(" ".join(left[field] for field in fields))
        == _words(" ".join(right[field] for field in fields))
        for fields in (past.naming[:1], past.naming)
    ):
        return False
    for field in past.telling:
        ours, theirs = _words(left[field]), _words(right[field])
        # An empty field is part of anything; "12 oz" is part of "12 oz/340 g".
        if not (ours <= theirs or theirs <= ours):
            return False
    return True


def split(
    pairs: Iterable[Json], entity: Mapping[str, str], rng: random.Random
) -> dict[str, list[Json]]:
    """Train and valid, with no record of either list in both.

    ``entity`` names what each left record is, and all records of one thing go together. A
    right record goes where its match is, or else where more of its pairs are, counted by the
    size of each part. A pair whose two records are then apart is left out.
    """
    pairs = list(pairs)
    things = sorted({entity[pair["left_id"]] for pair in pairs})
    held = set(rng.sample(things, round(VALID * len(things))))
    pull: dict[str, float] = defaultdict(float)
    for pair in pairs:
        weight = 1e9 if pair["label"] else 1.0
        valid = entity[pair["left_id"]] in held
        pull[pair["right_id"]] += weight / VALID if valid else -weight / (1 - VALID)
    parts: dict[str, list[Json]] = {"train": [], "valid": []}
    for pair in pairs:
        valid = entity[pair["left_id"]] in held
        if valid == (pull[pair["right_id"]] > 0):
            parts["valid" if valid else "train"].append(pair)
    return parts


def build(name: str, past: Past, raw: Path, shown: Callable[[str, str], bool]) -> Json:
    """The labelled pairs of one domain, and the counts that describe them."""
    raw.mkdir(parents=True, exist_ok=True)
    web, rng = Web(raw, raw / "requests.jsonl"), random.Random(SEED)
    left_file = _list(
        raw / "left.jsonl", _usable(past.left(web), "left", past, shown), SEED, "left"
    )
    left = {row["id"]: row for row in _read(left_file)}
    drawn = rng.sample(sorted(left), min(QUERIES, len(left)))
    named = [
        Record(r["key"], r["fields"], r["shared_id"], r["dated"])
        for r in (left[key] for key in drawn)
    ]
    right_file = _list(
        raw / "right.jsonl",
        _usable(past.right(web, named), "right", past, shown),
        SEED,
        "right",
    )
    holders: dict[str, list[str]] = defaultdict(list)
    for row in _read(right_file):
        holders[row["shared_id"]].append(row["id"])
    index = Index.build(Row(r["id"], r["shown"]) for r in _read(right_file))

    def offered(keys: Iterable[str]) -> Iterator[tuple[str, str]]:
        rows = (Row(key, left[key]["shown"]) for key in keys)
        for query, found in index.candidates_many(rows, CANDIDATES):
            yield from ((query, candidate.id) for candidate in found)

    def same(pair: tuple[str, str]) -> bool:
        return pair[1] in holders.get(left[pair[0]]["shared_id"], ())

    chosen = list(offered(drawn))
    matches = sum(map(same, chosen))
    # Too few as they fall: matches the index offers for records that were not drawn.
    spare = [
        key
        for key in sorted(left.keys() - set(drawn))
        if left[key]["shared_id"] in holders and matches < FEWEST_MATCHES
    ]
    # With every candidate of theirs, or having no rival would give the match away.
    added: list[tuple[str, str]] = []
    more = offered(rng.sample(spare, min(4 * FEWEST_MATCHES, len(spare))))
    for _, found in groupby(more, key=lambda pair: pair[0]):
        if matches + sum(map(same, added)) >= FEWEST_MATCHES:
            break
        candidates = list(found)
        if any(map(same, candidates)):
            added += candidates
    extra = {a for a, _ in added}

    wanted = {b for _, b in chosen + added}
    right = {row["id"]: row for row in _read(right_file) if row["id"] in wanted}
    pairs: list[Json] = [
        {"pair_id": f"{a}#{b}", "left_id": a, "right_id": b}
        | {"left": left[a]["shown"], "right": right[b]["shown"]}
        | {"label": int(same((a, b)))}
        | ({"added": True} if a in extra else {})
        for a, b in chosen + added
    ]
    kept = [
        p for p in pairs if p["label"] or not indistinct(p["left"], p["right"], past)
    ]
    rng.shuffle(kept)
    parts = split(kept, {key: row["shared_id"] for key, row in left.items()}, rng)
    dates = [
        sorted(rows[key]["dated"] for key in {p[f"{side}_id"] for p in kept})
        for side, rows in (("left", left), ("right", right))
    ]
    return {
        "parts": parts,
        "lists": (len(left), len(index)),
        "as_they_fell": (len(chosen), matches),
        "added": sum(map(same, added)),
        "indistinct": len(pairs) - len(kept),
        "apart": len(kept) - sum(map(len, parts.values())),
        "dates": [(d[0], d[-1]) for d in dates],
    }


def describe(
    name: str, past: Past, built: Json, counts: dict[str, tuple[int, int]]
) -> str:
    lines = [f"# {name}: where these pairs come from", ""]
    lines += [f"Written by `evals/history.py` on {datetime.now(UTC).date()}.", ""]
    for side, source, credit, size, (first, last) in zip(
        ("left", "right"),
        past.sources,
        past.credit,
        built["lists"],
        built["dates"],
        strict=True,
    ):
        lines += [
            f"## `{side}`: {source.name}",
            "",
            f"- Licence: {source.licence} (<{source.evidence}>)",
            f"- Attribution: {credit}",
            f"- Records dated {first} to {last}, out of {size} usable ones",
            "",
        ]
    fell, matches = built["as_they_fell"]
    lines += [
        *([past.caution, ""] if past.caution else []),
        "## Pairs",
        "",
        *(
            f"- {part}: {total} pairs, {same} matches"
            for part, (total, same) in counts.items()
        ),
        f"- As the index offered them: {fell} pairs, {matches} matches ({matches / fell:.1%})",
        f"- Matches added from further records, to reach {FEWEST_MATCHES}: {built['added']}",
        f"- Labelled different with nothing to tell them apart, and dropped: {built['indistinct']}",
        f"- Dropped so that no record is in both files: {built['apart']}",
        "- The shared identifier was removed from both records.",
        "",
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    for option in ("--out", "--raw", "--tested"):
        parser.add_argument(option, type=Path, required=True)
    parser.add_argument("--domain", choices=PAST, action="append")
    args = parser.parse_args(argv)
    shown = tested(args.tested)
    for name in args.domain or PAST:
        built = build(name, PAST[name], args.raw / name, shown)
        folder = args.out / f"history-{name}"
        counts = {}
        for part, rows in built["parts"].items():
            counts[part] = (
                _write(folder / f"{part}.jsonl", rows),
                sum(p["label"] for p in rows),
            )
        text = describe(name, PAST[name], built, counts)
        (folder / "SOURCES.md").write_text(text, encoding="utf-8")
        print(
            name,
            counts,
            {
                k: built[k]
                for k in ("lists", "as_they_fell", "added", "indistinct", "apart")
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
