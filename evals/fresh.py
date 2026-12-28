# SPDX-License-Identifier: MIT
"""Collect, label and score real pairs that did not exist when the engine was frozen.

    python evals/fresh.py collect --out DIR --since DATE --seed N --fitted DATA
    python evals/fresh.py sheet   --out DIR
    python evals/fresh.py settle  --out DIR
    python evals/fresh.py score   --out DIR --domain products --predictions FILE

``--fitted`` names a folder with the pairs of ``evals/history.py``, and may be repeated: no
record in any of them is collected again, however it has changed since. Between ``collect``
and ``sheet``, ``evals/answer.py`` writes the predictions; any other system's are judged the
same way. ``score --rehearsal`` judges by the shared identifiers instead of the labels.

``collect`` is run ten to thirteen days after the freeze, with the freeze date as ``--since``:
long enough for the lists to fill, and Open Food Facts keeps only fourteen days of changes.
A run that was cut short goes on where it stopped when given the same command.
``DIR/pairs`` is what the engine may read and ``DIR/sheets`` what the labellers may read.
``DIR/sealed`` holds the shared identifiers, strata and labels, and neither may read it.
Nothing collected here is ever used to fit or tune anything.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime
from http.client import HTTPException
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script, only evals/ itself is on the path
    sys.path.insert(0, str(ROOT))

from evals.fresh_sources import DOMAINS, Domain, Record, Web
from joinless.engine.index import Index
from joinless.engine.types import Row

FITTED_SEED = 2026  # what evals/history.py hashes its record ids with
PAIRS = 260
KNOWN_MATCHES = 70  # of those, pairs whose shared identifiers agree
FEWEST_MATCHES = 60
CANDIDATES = 10
# Strata: whether the identifiers agree, a rank band and a score band. All three are known
# before anything is judged, and each pair carries its weight, so rates stay unbiased. Fixed
# before the freeze, never adjusted to a result.
RANKS = ((1, 1), (2, 3), (4, CANDIDATES))
RANK_SHARE = (
    4,
    1,
    1,
)  # matches sit at rank 1; the rest is there to catch those that do not
SCORES = (0.2, 0.35, 0.5, 0.65, 0.8)

ANSWERS = {"same": 1, "different": 0, "cannot tell": None}
COLUMNS = ("pair id", "record 1", "record 2", "answer", "note")
LONGEST = 400
ROUNDS = 2000

# What a source that is down, cut off or changed can raise.
_BROKEN = (
    OSError,
    ValueError,
    LookupError,
    SyntaxError,
    EOFError,
    BadZipFile,
    HTTPException,
)

Json = dict[str, Any]
Stratum = tuple[bool, int, int]


def _read(path: Path) -> Iterator[Json]:
    with path.open(encoding="utf-8") as lines:
        yield from (json.loads(line) for line in lines)


def _write(path: Path, rows: Iterable[Json]) -> int:
    """Written aside and renamed, so an interrupted run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    count = 0
    with part.open("w", encoding="utf-8") as out:
        for count, row in enumerate(rows, 1):
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    part.rename(path)
    return count


# collect

_CODES = re.compile(
    r"\b(?:doi:\s*)?10\.\d{4,}/\S+|\b\d{8,14}\b|\b[A-Z]{2}\d{6}\b", re.IGNORECASE
)


def scrub(record: Record) -> dict[str, str]:
    """The fields without anything shaped like an identifier both lists could hold."""
    cleaned = {name: _CODES.sub(" ", text) for name, text in record.fields.items()}
    bare = (record.shared_id or "").lstrip("0")
    # Building a pattern costs more than everything else here, and few texts need it.
    if bare and any(bare.lower() in text.lower() for text in cleaned.values()):
        own = re.compile(rf"(?<!\w)0*{re.escape(bare)}(?!\w)", re.IGNORECASE)
        cleaned = {name: own.sub(" ", text) for name, text in cleaned.items()}
    return {name: " ".join(text.split()) for name, text in cleaned.items()}


def _hashed(seed: int, *parts: str) -> str:
    # A source's own key is often the shared identifier itself, so it never leaves here.
    return hashlib.sha256("\n".join([str(seed), *parts]).encode()).hexdigest()[:16]


def _list(path: Path, records: Iterable[Record], seed: int, side: str) -> Path:
    if not path.exists():
        rows = (
            {**asdict(r), "id": _hashed(seed, side, r.key), "shown": scrub(r)}
            for r in records
        )
        if not _write(path, rows):
            path.unlink()
            raise ValueError(f"the {side} list came back empty")
    return path


def _wording(side: str, shown: dict[str, str]) -> str:
    return "\n".join([side, *shown.values()]).casefold()


def fitted(folders: Iterable[Path], name: str) -> set[str]:
    """Every record of a domain that something may have been fitted on: its id and its text.

    A supplier typed again in other capitals is another record, and yet the same example.
    """
    found: set[str] = set()
    for folder in folders:
        paths = sorted((folder / f"history-{name}").glob("*.jsonl"))
        if not paths:
            raise SystemExit(f"{folder}: holds no history-{name}")
        for row in (row for path in paths for row in _read(path)):
            for side in ("left", "right"):
                found |= {row[f"{side}_id"], _wording(side, row[side])}
    return found


def stratum(same: bool, rank: int, score: float) -> Stratum:
    band = next(i for i, (low, high) in enumerate(RANKS) if low <= rank <= high)
    return same, band, sum(score >= edge for edge in SCORES)


def allocate(sizes: dict[Stratum, int], total: int) -> dict[Stratum, int]:
    """Deal pairs out in turn; a stratum with none left passes its turn on."""
    taken = dict.fromkeys(sizes, 0)
    turns = [key for key in sorted(sizes) for _ in range(RANK_SHARE[key[1]])]
    total = min(total, sum(sizes.values()))
    while total:
        for key in turns:
            if total and taken[key] < sizes[key]:
                taken[key] += 1
                total -= 1
    return taken


def _same_shared(row: Json) -> bool | None:
    one, two = row["left_shared_id"], row["right_shared_id"]
    return one == two if one and two else None


def collect_domain(
    name: str, domain: Domain, out: Path, since: date, seed: int, used: set[str]
) -> Json:
    engine = _engine()
    raw = out / "raw" / name
    raw.mkdir(parents=True, exist_ok=True)
    web = Web(raw, out / "requests.jsonl")
    left_file = _list(raw / "left.jsonl", domain.left(web, since), seed, "left")
    records = [
        Record(r["key"], r["fields"], r["shared_id"], r["dated"])
        for r in _read(left_file)
    ]
    right_file = _list(
        raw / "right.jsonl", domain.right(web, since, records), seed, "right"
    )

    # A left record goes with its match too, or it would be asked for with its answer gone.
    def known(side: str, r: Json) -> bool:
        own = _hashed(FITTED_SEED, side, r["key"])
        return own in used or _wording(side, r["shown"]) in used

    gone, codes = set(), set()
    for r in _read(right_file):
        if known("right", r):
            gone.add(r["id"])
            codes.add(r["shared_id"])
    codes.discard(None)
    whole = {r["id"]: r for r in _read(left_file)}
    left = {
        key: r
        for key, r in whole.items()
        if r["shared_id"] not in codes and not known("left", r)
    }

    def rights() -> Iterator[Json]:
        return (r for r in _read(right_file) if r["id"] not in gone)

    index = Index.build(
        (Row(r["id"], r["shown"]) for r in rights()), directory=raw / "index"
    )
    queries = (Row(r["id"], r["shown"]) for r in left.values())
    offered = dict(index.candidates_many(queries, CANDIDATES))

    wanted = {candidate.id for found in offered.values() for candidate in found}
    by_shared = defaultdict(list)
    for record in left.values():
        if record["shared_id"]:
            by_shared[record["shared_id"]].append(record["id"])
    right: dict[str, Json] = {}
    agree: set[tuple[str, str]] = set()
    for record in rights():
        if record["id"] in wanted:
            right[record["id"]] = record
        agree.update(
            (query, record["id"]) for query in by_shared.get(record["shared_id"], ())
        )

    strata: dict[Stratum, list[tuple[str, str]]] = defaultdict(list)
    for query, found in offered.items():
        for rank, candidate in enumerate(found, 1):
            pair = (query, candidate.id)
            strata[stratum(pair in agree, rank, candidate.score)].append(pair)
    sizes = {key: len(pairs) for key, pairs in strata.items()}
    drawn = allocate(
        {key: size for key, size in sizes.items() if key[0]}, KNOWN_MATCHES
    )
    drawn |= allocate(
        {key: size for key, size in sizes.items() if not key[0]},
        PAIRS - sum(drawn.values()),
    )
    rng = random.Random(seed)
    chosen = [
        (*pair, key) for key, n in drawn.items() for pair in rng.sample(strata[key], n)
    ]
    rng.shuffle(chosen)

    shown, sealed = [], []
    for a, b, key in chosen:
        one, two = left[a], right[b]
        name_of = _hashed(seed, "pair", a, b)
        shown.append(
            {"pair_id": name_of, "left_id": a, "right_id": b}
            | {"left": one["shown"], "right": two["shown"]}
        )
        sealed.append(
            {"pair_id": name_of, "stratum": key, "weight": sizes[key] / drawn[key]}
            | {"left_shared_id": one["shared_id"], "right_shared_id": two["shared_id"]}
            | {"left_dated": one["dated"], "right_dated": two["dated"]}
        )
    context = [
        {
            "left_id": a,
            "candidates": [
                {"right_id": b, "right": right[b]["shown"]}
                for b in sorted(c.id for c in offered[a])
            ],
        }
        for a in dict.fromkeys(a for a, *_ in chosen)
    ]
    summary = {
        "engine_sha256": engine,
        "sources": [asdict(source) for source in domain.sources],
        "records": {"left": len(left), "right": len(index)},
        "left_out_as_fitted_on": {"left": len(whole) - len(left), "right": len(gone)},
        "candidate_pairs": sum(sizes.values()),
        "strata": [[*key, sizes[key], drawn[key]] for key in sorted(sizes)],
        "pairs": len(chosen),
        "matches_by_identifier": {
            "in_the_lists": len(agree),
            "offered_by_the_index": sum(size for key, size in sizes.items() if key[0]),
            "in_the_sample": sum(count for key, count in drawn.items() if key[0]),
        },
    }
    _write(out / "sealed" / name / "pairs.jsonl", sealed)
    _write(out / "pairs" / f"{name}.context.jsonl", context)
    _write(out / "sealed" / name / "summary.json", [summary])
    _write(out / "pairs" / f"{name}.jsonl", shown)
    return summary


def _engine() -> str:
    """One hash over the engine, to show later that it is the one that was frozen."""
    folder = ROOT / "joinless" / "engine"
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.suffix in (".py", ".json")):
        digest.update(f"{path.relative_to(folder)}\n".encode() + path.read_bytes())
    return digest.hexdigest()


def collect(
    out: Path,
    since: date,
    seed: int,
    names: Sequence[str],
    keep_raw: bool,
    folders: Sequence[Path],
) -> bool:
    """Collect each domain not collected yet; a failed one is reported and can be rerun."""
    used = {name: fitted(folders, name) for name in names}
    out.mkdir(parents=True, exist_ok=True)
    (out / "sealed").mkdir(mode=0o700, exist_ok=True)
    (out / "NOT-FOR-FITTING.txt").write_text(
        "Fresh pairs for one final check. Never fit, tune or choose anything on them.\n",
        encoding="utf-8",
    )
    terms = {"since": since.isoformat(), "seed": seed}
    manifest = out / "manifest.jsonl"
    if manifest.exists() and (first := next(_read(manifest))) != terms:
        raise SystemExit(f"{out} was started under other terms: {first}")
    _write(manifest, [terms])
    whole = True
    for name in names:
        if (out / "pairs" / f"{name}.jsonl").exists():
            print(f"{name}: already collected")
            continue
        try:
            summary = collect_domain(name, DOMAINS[name], out, since, seed, used[name])
        except _BROKEN as error:
            print(f"{name}: unavailable: {type(error).__name__}: {error}")
            whole = False
            continue
        known = summary["matches_by_identifier"]["in_the_sample"]
        print(
            f"{name}: {summary['pairs']} pairs, {known} of them matches by identifier"
        )
        if known < FEWEST_MATCHES:
            print(
                f"{name}: fewer than {FEWEST_MATCHES} known matches; collect for longer"
            )
            whole = False
        if not keep_raw:
            shutil.rmtree(out / "raw" / name)
    return whole


# sheet


def _cell(record: dict[str, str]) -> str:
    # Some papers list a thousand authors; the first few hundred characters settle it.
    return "\n".join(
        f"{name}: {text[:LONGEST] + ' ...' * (len(text) > LONGEST) or '(not given)'}"
        for name, text in record.items()
    )


def _save_sheet(
    path: Path, header: Sequence[str], rows: Iterable[Sequence[str]]
) -> None:
    # The byte-order mark is what makes a spreadsheet read the file as UTF-8. "x" refuses to
    # write over a sheet somebody has already filled in.
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def _domains(out: Path) -> list[str]:
    return [name for name in DOMAINS if (out / "pairs" / f"{name}.jsonl").exists()]


def sheet(out: Path) -> None:
    seed = next(_read(out / "manifest.jsonl"))["seed"]
    folder = out / "sheets"
    folder.mkdir(exist_ok=True)
    for name in _domains(out):
        pairs = list(_read(out / "pairs" / f"{name}.jsonl"))
        for labeller in (1, 2):
            random.Random(f"{seed} {name} {labeller}").shuffle(pairs)
            rows = [
                (p["pair_id"], _cell(p["left"]), _cell(p["right"]), "", "")
                for p in pairs
            ]
            _save_sheet(folder / f"{name}-{labeller}.csv", COLUMNS, rows)
        shutil.copy(
            ROOT / "evals" / "fresh_rules" / f"{name}.md", folder / f"{name}-rules.md"
        )
        print(f"{name}: two sheets of {len(pairs)} pairs")


# settle


def read_sheet(path: Path, expected: set[str]) -> dict[str, tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or not {"pair id", "answer", "note"} <= rows[0].keys():
        raise SystemExit(f"{path}: needs the columns 'pair id', 'answer' and 'note'")
    answers = {}
    for line, row in enumerate(rows, 1):
        answer = " ".join((row["answer"] or "").lower().split())
        if answer not in ANSWERS:
            raise SystemExit(
                f"{path}: entry {line}: answer {row['answer']!r} is not one of {list(ANSWERS)}"
            )
        answers[row["pair id"]] = (answer, row["note"] or "")
    if len(answers) != len(rows) or answers.keys() != expected:
        raise SystemExit(f"{path}: its pairs are not the pairs that were handed out")
    return answers


def kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """Cohen's kappa; none when both gave one single answer throughout, where it is 0/0."""
    total = len(pairs)
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    chance = sum(first[answer] * second[answer] for answer in ANSWERS) / total**2
    if chance == 1:
        return None
    return (sum(a == b for a, b in pairs) / total - chance) / (1 - chance)


def settle_domain(out: Path, name: str) -> Json:
    pairs = {p["pair_id"]: p for p in _read(out / "pairs" / f"{name}.jsonl")}
    one, two = (
        read_sheet(out / "sheets" / f"{name}-{n}.csv", set(pairs)) for n in (1, 2)
    )
    both = [(one[p][0], two[p][0]) for p in pairs]
    report: Json = {
        "pairs": len(pairs),
        "agreement": sum(a == b for a, b in both) / len(both),
        "kappa": kappa(both),
    }
    final = {p: one[p][0] for p in pairs if one[p][0] == two[p][0]}
    split = [p for p in pairs if p not in final]
    report["third_look"] = len(split)
    third = out / "sheets" / f"{name}-3.csv"
    if split and not third.exists():
        header = (*COLUMNS, "answer 1", "note 1", "answer 2", "note 2")
        rows = (
            (
                p,
                _cell(pairs[p]["left"]),
                _cell(pairs[p]["right"]),
                "",
                "",
                *one[p],
                *two[p],
            )
            for p in split
        )
        _save_sheet(third, header, rows)
        return report | {"status": f"waiting for {third}"}
    if split:
        final |= {p: answer for p, (answer, _) in read_sheet(third, set(split)).items()}

    sealed = {
        row["pair_id"]: row for row in _read(out / "sealed" / name / "pairs.jsonl")
    }
    # The identifier checks the labellers and never overrules them: one product can carry two
    # barcodes, and a buyer can type the wrong company number.
    against: Counter[str] = Counter()
    conflicts = []
    for pair, answer in final.items():
        same = _same_shared(sealed[pair])
        word = {True: "same", False: "different", None: "unknown"}[same]
        against[f"labelled {answer}, identifier {word}"] += 1
        if same is not None and ANSWERS[answer] == 1 - same:
            conflicts.append(pair)
    _write(
        out / "sealed" / name / "labels.jsonl",
        (
            {"pair_id": p, "label": ANSWERS[a], "third_look": p in split}
            for p, a in final.items()
        ),
    )
    counts = Counter(final.values())
    return report | {
        "status": "settled",
        "labels": {answer: counts[answer] for answer in ANSWERS},
        "against_identifier": dict(sorted(against.items())),
        "conflicts": conflicts,
    }


# score


def _rates(
    rows: Sequence[tuple[float, int, int, int]], records: int
) -> dict[str, float | None]:
    """Each row is (weight, label, match, unsure)."""

    def part(top: float, bottom: float) -> float | None:
        return top / bottom if bottom else None

    result: dict[str, float | None] = {}
    for kind, weigh in (("as_sampled", False), ("weighted", True)):
        tally = [0.0, 0.0, 0.0]
        for weight, label, match, _ in rows:
            if label or match:
                tally[0 if label and match else 1 if match else 2] += (
                    weight if weigh else 1
                )
        tp, fp, fn = tally
        result[f"precision_{kind}"] = part(tp, tp + fp)
        result[f"recall_{kind}"] = part(tp, tp + fn)
        result[f"f1_{kind}"] = part(2 * tp, 2 * tp + fp + fn)
    sure = [row for row in rows if not row[3]]
    result["wrong_links_per_1000"] = (
        1000 * sum(w for w, y, m, _ in sure if m > y) / records
    )
    result["missed_links_per_1000"] = (
        1000 * sum(w for w, y, m, _ in sure if y > m) / records
    )
    result["unsure_share"] = part(sum(u for *_, u in rows), len(rows))
    result["unsure_share_weighted"] = part(
        sum(w for w, *_, u in rows if u), sum(w for w, *_ in rows)
    )
    return result


def score(out: Path, name: str, predictions: Path, rehearsal: bool = False) -> Json:
    """Judge predictions of the form ``{"pair_id": ..., "match": 0|1, "unsure": 0|1}``.

    Whose they are does not matter, and ``unsure`` may be left out.

    F1, precision and recall take ``match`` as it stands, as evals/scorer.py does. The rates
    per 1,000 records looked up count what the engine would have done on its own: an unsure
    pair is neither a wrong link nor a missed one, and has its own share.

    The intervals resample what was drawn. A stratum of thousands seen through five pairs, none
    of them wrong, adds nothing to them, so they are too narrow at the bottom of the ranking.
    """
    sealed = out / "sealed" / name
    if rehearsal:
        labels = {r["pair_id"]: _same_shared(r) for r in _read(sealed / "pairs.jsonl")}
    else:
        labels = {r["pair_id"]: r["label"] for r in _read(sealed / "labels.jsonl")}
    given = list(_read(predictions))
    answers = {row["pair_id"]: row for row in given}
    if len(answers) != len(given):
        raise SystemExit("rejected: a pair is answered twice")
    if any({row["match"], row.get("unsure", 0)} - {0, 1} for row in given):
        raise SystemExit("rejected: 'match' and 'unsure' are 0 or 1")
    if answers.keys() != labels.keys():
        raise SystemExit(
            f"rejected: {len(answers.keys() ^ labels.keys())} pair(s) do not line up"
        )
    strata: dict[str, list[tuple[float, int, int, int]]] = defaultdict(list)
    for row in _read(sealed / "pairs.jsonl"):
        label, answer = labels[row["pair_id"]], answers[row["pair_id"]]
        if label is not None:
            strata[str(row["stratum"])].append(
                (
                    row["weight"],
                    int(label),
                    int(answer["match"]),
                    int(answer.get("unsure", 0)),
                )
            )
    summary = next(_read(sealed / "summary.json"))
    records, by_id = summary["records"]["left"], summary["matches_by_identifier"]
    rng = random.Random(0)
    rounds = [
        _rates(
            [row for rows in strata.values() for row in rng.choices(rows, k=len(rows))],
            records,
        )
        for _ in range(ROUNDS)
    ]
    figures = {}
    for key, value in _rates(
        [row for rows in strata.values() for row in rows], records
    ).items():
        drawn = sorted(v for r in rounds if (v := r[key]) is not None)
        low, high = (
            (drawn[int(0.025 * len(drawn))], drawn[int(0.975 * len(drawn))])
            if drawn
            else (None, None)
        )
        figures[key] = {"value": value, "ci95": [low, high]}
    return {
        "domain": name,
        "judged_by": "shared identifiers: a rehearsal, not a result"
        if rehearsal
        else "labels",
        "engine_unchanged_since_collection": summary["engine_sha256"] == _engine(),
        "pairs": len(labels),
        "left_out_cannot_tell": sum(label is None for label in labels.values()),
        "matches": sum(label or 0 for label in labels.values()),
        **figures,
        # What the index never offered cannot be in the sample; the identifier shows how much.
        "matches_never_offered_by_identifier": by_id["in_the_lists"]
        - by_id["offered_by_the_index"],
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0] if __doc__ else None
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("collect", "sheet", "settle", "score"):
        commands.add_parser(name).add_argument("--out", type=Path, required=True)
    gather, judge = commands.choices["collect"], commands.choices["score"]
    gather.add_argument("--since", type=date.fromisoformat, required=True)
    gather.add_argument("--seed", type=int, required=True)
    gather.add_argument("--fitted", type=Path, required=True, action="append")
    gather.add_argument("--domain", choices=DOMAINS, action="append")
    gather.add_argument("--keep-raw", action="store_true")
    judge.add_argument("--domain", choices=DOMAINS, required=True)
    judge.add_argument("--predictions", type=Path, required=True)
    judge.add_argument("--rehearsal", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "collect":
        if args.since >= datetime.now(UTC).date():
            raise SystemExit("--since must be a day that has passed")
        names = args.domain or list(DOMAINS)
        return (
            0
            if collect(
                args.out, args.since, args.seed, names, args.keep_raw, args.fitted
            )
            else 1
        )
    if args.command == "sheet":
        sheet(args.out)
    elif args.command == "settle":
        for name in _domains(args.out):
            report = settle_domain(args.out, name)
            _write(args.out / "sealed" / name / "settled.json", [report])
            print(json.dumps({"domain": name, **report}, indent=2))
    else:
        result = score(args.out, args.domain, args.predictions, args.rehearsal)
        print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
