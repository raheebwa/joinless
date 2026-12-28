# SPDX-License-Identifier: MIT
"""Answer the fresh pairs with every system there is, before anybody labels them.

    python evals/answer.py --out DIR --models STARTERS [--reader FILE] [--margins CACHE.jsonl]
    python evals/answer.py --out DIR --rivals DATA

It reads DIR/pairs, never DIR/sealed, and writes DIR/predictions/<system>-<domain>.jsonl for
``fresh.py score``, with a .made.json beside each that says what made it. Everything named
there is to be fixed before the pairs are collected.

``--models`` holds what ``evals/starters.py`` wrote. Each pair is judged among all the
candidates of its left record. ``joinless`` has a reader for the doubtful ones, whose margins
are kept in CACHE.jsonl as in ``evals/benchmark.py``; a pair it lacks is read with ``--reader``,
or else counts as not read and is listed in ``--wanted``. ``joinless-fast`` has no reader.
``--name`` tells a second folder of models apart, such as those built with ``--precision``.

``--rivals`` is the folder whose history-<domain>/train.jsonl the ready-made models were fitted
on. Splink and dedupe are fitted on it as ``evals/rivals.py`` describes, in the environment
named there, and get set-up and threshold from it alone. They judge a pair by itself.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # run as a script, only evals/ itself is on the path
    sys.path.insert(0, str(ROOT))

from evals.fresh import LONGEST, Json, _domains, _engine, _read, _write

if TYPE_CHECKING:  # the rivals' environment cannot load the engine
    from evals.benchmark import Part
    from joinless.engine.second import Reader

# The columns both lists have, as evals/rivals.py sorts them.
COLUMNS: dict[str, dict[str, list[str]]] = {
    "companies": {
        "long": ["name", "address"],
        "short": ["town", "postcode", "country"],
    },
    "papers": {"long": ["title", "authors", "venue"], "year": ["year"]},
    "products": {"long": ["name"], "short": ["brand", "size"]},
}
TOOLS = {"splink": ("splink", "duckdb"), "dedupe": ("dedupe", "BTrees", "scikit-learn")}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(
    out: Path, system: str, domain: str, answers: Sequence[Json], made: Json
) -> None:
    path = out / "predictions" / f"{system}-{domain}.jsonl"
    _write(path, answers)
    text = json.dumps({"system": system, "domain": domain, **made}, indent=2)
    path.with_suffix(".made.json").write_text(text + "\n", encoding="utf-8")
    said = {k: sum(a.get(k, 0) for a in answers) for k in ("match", "unsure")}
    print(f"{system}-{domain}: {len(answers)} pairs, {said}", flush=True)


# Joinless


def read_offered(out: Path, domain: str) -> Part:
    """Every candidate of every left record that has a pair to be judged."""
    from evals.benchmark import Part
    from joinless.engine.files import row_of

    folder = out / "pairs"
    left = {p["left_id"]: p["left"] for p in _read(folder / f"{domain}.jsonl")}
    part = Part(f"fresh-{domain}", "context", [], [], [])
    for record in _read(folder / f"{domain}.context.jsonl"):
        ours = record["left_id"]
        for other in record["candidates"]:
            theirs = other["right_id"]
            part.ids.append(f"{ours}#{theirs}")
            part.pairs.append(
                (
                    row_of({**left[ours], "id": ours}),
                    row_of({**other["right"], "id": theirs}),
                )
            )
    return part


def answer(
    out: Path,
    models: Path,
    margins: Path,
    reader: Path | None,
    wanted: Path | None,
    name: str,
) -> None:
    from evals.benchmark import Cached, report
    from joinless.engine.pipeline import Engine
    from joinless.engine.reading import open_reader
    from joinless.engine.types import Decision

    def say(message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    missing = [d for d in _domains(out) if not (models / f"{d}.json").exists()]
    if missing:
        raise SystemExit(f"{models}: holds no model for {', '.join(missing)}")
    for domain in _domains(out):
        model = models / f"{domain}.json"
        engine = Engine.load(model)
        offered = read_offered(out, domain)
        question = engine.second.question if engine.second else ""

        def opened(question: str = question) -> Reader:
            assert reader
            return open_reader(reader, question, say)

        cached = Cached(margins, (offered,), opened if reader else None)
        # A model that has not learned from a reader answers without one under both names.
        for system, told in (
            (name, cached if engine.second else None),
            (f"{name}-fast", None),
        ):
            links = dict(
                zip(
                    offered.ids,
                    engine.score_pairs(offered.pairs, reader=told),
                    strict=True,
                )
            )
            answers = []
            for pair in _read(out / "pairs" / f"{domain}.jsonl"):
                decision = links[f"{pair['left_id']}#{pair['right_id']}"].decision
                answers.append(
                    {
                        "pair_id": pair["pair_id"],
                        "match": int(decision is Decision.MATCH),
                        "unsure": int(decision is Decision.UNSURE),
                    }
                )
            unread = sum(len(ids) for ids in cached.wanted.values()) if told else 0
            made = {"engine_sha256": _engine(), "model_sha256": _sha256(model)}
            _save(
                out, system, domain, answers, made | {"doubtful_pairs_not_read": unread}
            )
        report(cached, wanted)


# Splink and dedupe


def weighed(rows: Sequence[Json]) -> list[Json]:
    """Training pairs, those of a record with a match counting as often as they fell.

    Where matches were added, a threshold taken from the pairs as they are would expect far
    too many. The ready-made models are told the same.
    """
    matched = {row["left_id"] for row in rows if row["label"]}
    fell = sum(row["label"] for row in rows if not row.get("added"))
    share = fell / sum(row["label"] for row in rows)
    return [{**r, "weight": share if r["left_id"] in matched else 1.0} for r in rows]


def seen_by_rivals(pair: Json) -> Json:
    """A pair with the columns the rivals are told of, each as long as the labellers see it.

    dedupe compares two texts letter by letter, and two author lists of 30,000 letters took
    more than 9 GB.
    """

    def view(record: dict[str, str]) -> dict[str, str]:
        record = {name: text[:LONGEST] for name, text in record.items()}
        everything = " ".join(filter(None, record.values()))[:LONGEST]
        return {**record, "venue": record.get("journal", ""), "everything": everything}

    return {**pair, "left": view(pair["left"]), "right": view(pair["right"])}


def answer_with_rivals(out: Path, data: Path, tools: Sequence[str]) -> None:
    # By name: its environment is another one, and nothing of it is typed.
    rivals = importlib.import_module("evals.rivals")
    for domain in _domains(out):
        source = data / f"history-{domain}" / "train.jsonl"
        train = [seen_by_rivals(row) for row in weighed(list(_read(source)))]
        asked = [
            seen_by_rivals(pair) for pair in _read(out / "pairs" / f"{domain}.jsonl")
        ]
        plain: dict[str, list[str]] = {
            "long": [],
            "short": [],
            "money": [],
            "year": [],
        } | COLUMNS[domain]
        schemas = {"shared columns": plain}
        if train[0]["left"].keys() != train[0]["right"].keys():
            # What only one list has, former names or a maker, would otherwise be lost.
            schemas["and all columns as one"] = {
                **plain, "long": [*plain["long"], "everything"]
            }  # fmt: skip
        for tool in tools:
            setups: dict[str, Any] = {}
            for columns, schema in schemas.items():

                def log(name: str, found: Json, seconds: float) -> None:
                    f1 = found["train_f1"]
                    print(
                        f"  {name}: F1 on train {f1:.3f}, {seconds:.0f} s", flush=True
                    )

                run = getattr(rivals, f"run_{tool}")
                for name, found in run(schema, train, asked, log).items():
                    setups[f"{name}, {columns}"] = found
            chosen = rivals.best_setup(setups)
            found = setups[chosen]
            answers = [
                {"pair_id": pair["pair_id"], "match": int(said)}
                for pair, said in zip(asked, found.pop("answers"), strict=True)
            ]
            made = {
                "setup": chosen,
                **found,
                "train_sha256": _sha256(source),
                "rivals_sha256": _sha256(ROOT / "evals" / "rivals.py"),
                "versions": {name: version(name) for name in TOOLS[tool]},
            }
            _save(out, tool, domain, answers, made)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Answer the fresh pairs with the ready-made models or with rivals."
    )
    parser.add_argument("--out", type=Path, required=True)
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--models", type=Path)
    who.add_argument("--rivals", type=Path)
    parser.add_argument("--name", default="joinless", help="What to call these models")
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--margins", type=Path, help="DIR/margins.jsonl if not given")
    parser.add_argument("--wanted", type=Path, help="Add the pairs left unread here.")
    parser.add_argument("--tool", choices=TOOLS, action="append")
    args = parser.parse_args(argv)
    if args.rivals:
        answer_with_rivals(args.out, args.rivals, args.tool or list(TOOLS))
    else:
        margins = args.margins or args.out / "margins.jsonl"
        answer(args.out, args.models, margins, args.reader, args.wanted, args.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
