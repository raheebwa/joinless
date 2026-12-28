# SPDX-License-Identifier: MIT
"""From two lists to a score, on invented records and without a network (ADR-0004)."""

from __future__ import annotations

import csv
import json
import stat
from collections.abc import Callable, Iterable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from evals import fresh
from evals.fresh_sources import DOMAINS, Domain, Record, Source

SINCE = date(2020, 1, 10)
WORDS = [
    "zorbel",
    "quillo",
    "frabjit",
    "mimsor",
    "tovean",
    "brillig",
    "wabent",
    "gimblet",
    "raskin",
    "outgrab",
]


def product(number: int, style: str, shared: bool = True) -> Record:
    """Product ``number`` as one of two lists writes it."""
    first, second = WORDS[number % 10], WORDS[number // 10 % 10]
    name = f"{first} {second} bar {number}"
    code = f"9{number:09d}"
    return Record(
        f"{style}-{code}",
        {
            "name": name.upper() if style == "right" else f"{name} {code}",
            "brand": first,
        },
        code if shared else None,
        "2020-01-12",
    )


def domain(left: Callable[[], Iterable[Record]], count: int = 100) -> Domain:
    source = Source("Invented", "none needed", "https://example.invalid")
    return Domain(
        (source, source),
        lambda web, since: left(),
        lambda web, since, records: (product(n, "right") for n in range(count)),
    )


@pytest.fixture
def used(tmp_path: Path) -> Path:
    """Training pairs of every domain a test collects, of records found in none of them."""
    for name in ("products", "broken", "empty", "few"):
        train(
            tmp_path / "data",
            name,
            ("nobody", {"name": "-"}),
            ("nothing", {"name": "+"}),
        )
    return tmp_path / "data"


def train(
    folder: Path,
    name: str,
    left: tuple[str, dict[str, str]],
    right: tuple[str, dict[str, str]],
) -> None:
    pair: dict[str, Any] = {"label": 1}
    for side, (key, shown) in (("left", left), ("right", right)):
        pair |= {f"{side}_id": fresh._hashed(fresh.FITTED_SEED, side, key), side: shown}
    fresh._write(folder / f"history-{name}" / "train.jsonl", [pair])


@pytest.fixture
def out(tmp_path: Path, used: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A finished collection of one domain."""
    made = domain(lambda: (product(n, "left", shared=n % 4 != 0) for n in range(100)))
    monkeypatch.setattr(fresh, "DOMAINS", {"products": made})
    folder = tmp_path / "fresh"
    assert (
        fresh.main(
            ["collect", "--out", str(folder), "--since", "2020-01-10", "--seed", "3"]
            + ["--fitted", str(used)]
        )
        == 0
    )
    return folder


def lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def sealed(out: Path) -> dict[str, dict[str, Any]]:
    return {
        row["pair_id"]: row
        for row in lines(out / "sealed" / "products" / "pairs.jsonl")
    }


def truth(out: Path) -> dict[str, str]:
    """The right answer for each pair, read off the number in the name."""
    answers = {}
    for pair in lines(out / "pairs" / "products.jsonl"):
        ours, theirs = (
            pair[side]["name"].lower().split()[3] for side in ("left", "right")
        )
        answers[pair["pair_id"]] = "same" if ours == theirs else "different"
    return answers


def fill(path: Path, answer: Callable[[str], str]) -> None:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(row | {"answer": answer(row["pair id"])} for row in rows)


def test_what_the_engine_and_the_labellers_read_holds_no_identifier(out: Path) -> None:
    fresh.main(["sheet", "--out", str(out)])
    codes = {row["left_shared_id"] for row in sealed(out).values()} - {None}
    codes |= {row["right_shared_id"] for row in sealed(out).values()}
    open_files = [*(out / "pairs").iterdir(), *(out / "sheets").iterdir()]
    assert len(open_files) == 5
    for path in open_files:
        text = path.read_text(encoding="utf-8")
        assert not any(code in text for code in codes)
        assert "weight" not in text
    assert stat.S_IMODE((out / "sealed").stat().st_mode) == 0o700


def test_identifiers_are_removed_however_they_are_written() -> None:
    record = Record(
        "k",
        {
            "a": "Bar 0012345678 x",
            "b": "see DOI: 10.5555/abc.1 now",
            "c": "No. SC123456, 1234567",
        },
        "01234567",
        "",
    )
    assert fresh.scrub(record) == {"a": "Bar x", "b": "see now", "c": "No. ,"}


def test_weights_add_up_to_every_pair_the_index_offered(out: Path) -> None:
    summary = lines(out / "sealed" / "products" / "summary.json")[0]
    rows = sealed(out).values()
    assert len(rows) == fresh.PAIRS
    assert sum(row["weight"] for row in rows) == pytest.approx(
        summary["candidate_pairs"]
    )
    # Known matches are sampled on purpose, and only a quarter of the records lack a code.
    assert summary["matches_by_identifier"] == {
        "in_the_lists": 75,
        "offered_by_the_index": 75,
        "in_the_sample": fresh.KNOWN_MATCHES,
    }


def test_the_competing_candidates_of_every_pair_are_there_in_no_telling_order(
    out: Path,
) -> None:
    context = {
        row["left_id"]: row for row in lines(out / "pairs" / "products.context.jsonl")
    }
    for pair in lines(out / "pairs" / "products.jsonl"):
        offered = [c["right_id"] for c in context[pair["left_id"]]["candidates"]]
        assert pair["right_id"] in offered
        assert offered == sorted(offered)


def test_no_record_something_was_fitted_on_is_collected_again(
    out: Path, used: Path, tmp_path: Path
) -> None:
    retyped = fresh.scrub(product(8, "left"))
    other = ("other", {"name": "?"})
    train(used, "products", ("left-9000000007", {"name": "since changed"}), other)
    train(tmp_path / "older", "products", other, ("right-9000000009", {"name": "*"}))
    train(
        tmp_path / "third",
        "products",
        ("k", {k: v.upper() for k, v in retyped.items()}),
        other,
    )
    folders = [used, tmp_path / "older", tmp_path / "third"]
    fresh.collect(tmp_path / "again", SINCE, 3, ["products"], False, folders)
    names: dict[str, set[str]] = {"left": set(), "right": set()}
    for pair in lines(tmp_path / "again" / "pairs" / "products.jsonl"):
        names["left"].add(pair["left"]["name"].split()[3])
    for row in lines(tmp_path / "again" / "pairs" / "products.context.jsonl"):
        names["right"] |= {c["right"]["name"].split()[3] for c in row["candidates"]}
    # 7 by its id, 8 by its text, and 9 because its match was fitted on.
    assert names["left"].isdisjoint({"7", "8", "9"})
    assert "9" not in names["right"]
    summary = lines(tmp_path / "again" / "sealed" / "products" / "summary.json")[0]
    assert summary["left_out_as_fitted_on"] == {"left": 3, "right": 1}
    assert summary["records"] == {"left": 97, "right": 99}


def test_a_folder_without_training_pairs_is_no_proof_of_anything(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit, match="holds no history-products"):
        fresh.fitted([tmp_path], "products")


def test_the_same_seed_gives_the_same_pairs(
    out: Path, used: Path, tmp_path: Path
) -> None:
    fresh.collect(tmp_path / "again", SINCE, 3, ["products"], True, [used])
    fresh.collect(tmp_path / "other", SINCE, 4, ["products"], False, [used])
    pairs = [
        (folder / "pairs" / "products.jsonl").read_text()
        for folder in (out, tmp_path / "again", tmp_path / "other")
    ]
    assert pairs[0] == pairs[1] != pairs[2]
    assert (tmp_path / "again" / "raw" / "products").exists()
    assert not (tmp_path / "other" / "raw" / "products").exists()


def test_a_small_stratum_is_taken_whole_and_its_turns_go_to_the_others() -> None:
    sizes = {(False, 0, 0): 2, (False, 0, 1): 100, (False, 1, 0): 100}
    taken = fresh.allocate(sizes, 32)
    assert taken[False, 0, 0] == 2
    assert sum(taken.values()) == 32
    assert taken[False, 0, 1] == 4 * taken[False, 1, 0]
    assert fresh.allocate(sizes, 1000) == sizes


def test_a_domain_that_fails_is_reported_and_the_next_run_goes_on_from_there(
    tmp_path: Path,
    used: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def broken() -> Iterable[Record]:
        raise OSError("the source is down")

    few = domain(lambda: (product(n, "left") for n in range(20)))
    monkeypatch.setattr(
        fresh, "DOMAINS", {"broken": domain(broken), "empty": domain(list), "few": few}
    )
    run = ["collect", "--fitted", str(used), "--out", str(tmp_path)]
    run += ["--since", "2020-01-10", "--seed", "3"]
    assert fresh.main(run) == 1
    said = capsys.readouterr().out
    assert "broken: unavailable: OSError: the source is down" in said
    assert "empty: unavailable: ValueError: the left list came back empty" in said
    assert "few: fewer than 60 known matches" in said

    working = domain(lambda: (product(n, "left") for n in range(100)))
    monkeypatch.setattr(fresh, "DOMAINS", {"broken": working, "few": few})
    assert fresh.main(run) == 0
    assert "few: already collected" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="other terms"):
        fresh.main([*run[:-1], "4"])


def test_a_date_still_to_come_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="has passed"):
        fresh.main(
            ["collect", "--out", str(tmp_path), "--since", "2999-01-01", "--seed", "1"]
            + ["--fitted", str(tmp_path)]
        )


def test_two_sheets_hold_the_same_pairs_in_different_orders_and_are_never_replaced(
    out: Path,
) -> None:
    fresh.main(["sheet", "--out", str(out)])
    orders = []
    for labeller in (1, 2):
        with (out / "sheets" / f"products-{labeller}.csv").open(
            encoding="utf-8-sig"
        ) as handle:
            rows = list(csv.DictReader(handle))
        assert tuple(rows[0]) == fresh.COLUMNS
        assert "name: " in rows[0]["record 1"]
        assert not any(row["answer"] for row in rows)
        orders.append([row["pair id"] for row in rows])
    assert sorted(orders[0]) == sorted(orders[1])
    assert orders[0] != orders[1]
    with pytest.raises(FileExistsError):
        fresh.main(["sheet", "--out", str(out)])


def test_a_very_long_field_is_cut_on_the_sheet_and_a_missing_one_is_named() -> None:
    cell = fresh._cell({"authors": "I. Zorbel, " * 500, "year": ""})
    authors, year = cell.split("\n")
    assert len(authors) < 450
    assert authors.endswith(" ...")
    assert year == "year: (not given)"


def test_disagreements_get_a_third_look_and_the_identifier_never_overrules(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fresh.main(["sheet", "--out", str(out)])
    right = truth(out)
    codes = sealed(out)
    unsure, disputed, *_ = right
    agreed_wrong = next(
        p
        for p in right
        if p not in (unsure, disputed)
        and codes[p]["left_shared_id"]
        and right[p] == "same"
    )
    given = right | {agreed_wrong: "different", unsure: "cannot tell"}
    flipped = {"same": "different", "different": "same"}[given[disputed]]
    fill(out / "sheets" / "products-1.csv", lambda p: f" {given[p].title()} ")
    fill(out / "sheets" / "products-2.csv", lambda p: (given | {disputed: flipped})[p])
    capsys.readouterr()
    fresh.main(["settle", "--out", str(out)])
    waiting = json.loads(capsys.readouterr().out)
    assert waiting["third_look"] == 1
    assert waiting["agreement"] == pytest.approx(259 / 260)
    assert 0.9 < waiting["kappa"] < 1
    assert not (out / "sealed" / "products" / "labels.jsonl").exists()

    third = out / "sheets" / "products-3.csv"
    assert flipped in third.read_text(encoding="utf-8-sig")
    with pytest.raises(SystemExit, match="is not one of"):
        fresh.main(["settle", "--out", str(out)])
    fill(third, lambda p: right[p])
    fresh.main(["settle", "--out", str(out)])
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "settled"
    assert report["conflicts"] == [agreed_wrong]
    assert report["labels"]["cannot tell"] == 1
    assert report["against_identifier"]["labelled different, identifier same"] == 1
    labels = {
        row["pair_id"]: row
        for row in lines(out / "sealed" / "products" / "labels.jsonl")
    }
    assert labels[agreed_wrong]["label"] == 0
    assert labels[unsure]["label"] is None
    assert labels[disputed]["third_look"] is True


def test_a_sheet_that_is_not_the_one_handed_out_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "s.csv"
    path.write_text("pair id;answer;note\na;same;\n")
    with pytest.raises(SystemExit, match="needs the columns"):
        fresh.read_sheet(path, {"a"})
    for body in ("a,same,\na,same,\n", "b,same,\n"):
        path.write_text("pair id,answer,note\n" + body)
        with pytest.raises(SystemExit, match="not the pairs"):
            fresh.read_sheet(path, {"a"})


def test_kappa_discounts_chance_and_is_absent_when_there_is_nothing_to_discount() -> (
    None
):
    pairs = [("same", "same")] * 20 + [("same", "different")] * 5
    pairs += [("different", "same")] * 10 + [("different", "different")] * 15
    assert fresh.kappa(pairs) == pytest.approx(0.4)
    assert fresh.kappa([("same", "same")] * 5) is None


def settled(out: Path) -> dict[str, str]:
    fresh.main(["sheet", "--out", str(out)])
    right = truth(out)
    for labeller in (1, 2):
        fill(out / "sheets" / f"products-{labeller}.csv", right.__getitem__)
    fresh.main(["settle", "--out", str(out)])
    return right


def judge(out: Path, answers: dict[str, dict[str, int]]) -> dict[str, Any]:
    path = out / "predictions.jsonl"
    path.write_text(
        "".join(json.dumps({"pair_id": p} | a) + "\n" for p, a in answers.items())
    )
    return fresh.score(out, "products", path)


def test_a_perfect_engine_scores_one_and_makes_no_wrong_link(out: Path) -> None:
    right = settled(out)
    result = judge(out, {p: {"match": int(a == "same")} for p, a in right.items()})
    assert result["engine_unchanged_since_collection"]
    for name in ("f1", "precision", "recall"):
        assert result[f"{name}_as_sampled"] == {"value": 1.0, "ci95": [1.0, 1.0]}
        assert result[f"{name}_weighted"]["value"] == 1.0
    assert result["wrong_links_per_1000"]["value"] == 0
    assert result["unsure_share"]["value"] == 0


def test_rates_per_thousand_count_each_pair_for_all_it_stands_for(out: Path) -> None:
    right = settled(out)
    weights = {p: row["weight"] for p, row in sealed(out).items()}
    wrong = max((p for p in right if right[p] == "different"), key=weights.__getitem__)
    missed = next(p for p in right if right[p] == "same")
    held = next(p for p in right if right[p] == "same" and p != missed)
    answers = {p: {"match": int(a == "same")} for p, a in right.items()}
    answers |= {
        wrong: {"match": 1},
        missed: {"match": 0},
        held: {"match": 0, "unsure": 1},
    }
    result = judge(out, answers)
    assert weights[wrong] > 1
    # 100 records were looked up, so one pair stands for ten times its weight in a thousand.
    assert result["wrong_links_per_1000"]["value"] == pytest.approx(10 * weights[wrong])
    assert result["missed_links_per_1000"]["value"] == pytest.approx(
        10 * weights[missed]
    )
    assert result["unsure_share"]["value"] == pytest.approx(1 / len(right))
    low, high = result["wrong_links_per_1000"]["ci95"]
    assert low <= result["wrong_links_per_1000"]["value"] <= high


def test_an_engine_that_links_nothing_has_no_precision_rather_than_zero(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    right = settled(out)
    path = out / "none.jsonl"
    path.write_text(
        "".join(json.dumps({"pair_id": p, "match": 0}) + "\n" for p in right)
    )
    capsys.readouterr()
    fresh.main(
        ["score", "--out", str(out), "--domain", "products", "--predictions", str(path)]
    )
    result = json.loads(capsys.readouterr().out)
    assert result["precision_as_sampled"] == {"value": None, "ci95": [None, None]}
    assert result["recall_as_sampled"]["value"] == 0


def test_predictions_for_other_pairs_are_rejected(out: Path) -> None:
    right = settled(out)
    with pytest.raises(SystemExit, match="1 pair"):
        judge(out, {p: {"match": 0} for p in list(right)[1:]})
    with pytest.raises(SystemExit, match="0 or 1"):
        judge(out, {p: {"match": 2} for p in right})
    path = out / "predictions.jsonl"
    path.write_text(json.dumps({"pair_id": next(iter(right)), "match": 0}) + "\n")
    path.write_text(path.read_text() * 2)
    with pytest.raises(SystemExit, match="answered twice"):
        fresh.score(out, "products", path)


def test_a_rehearsal_needs_no_labels_and_says_what_it_is(
    out: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = out / "all.jsonl"
    path.write_text(
        "".join(
            json.dumps({"pair_id": p, "match": int(a == "same")}) + "\n"
            for p, a in truth(out).items()
        )
    )
    capsys.readouterr()
    where = ["--out", str(out), "--domain", "products", "--predictions", str(path)]
    fresh.main(["score", *where, "--rehearsal"])
    result = json.loads(capsys.readouterr().out)
    assert "not a result" in result["judged_by"]
    assert result["f1_as_sampled"]["value"] == 1
    assert result["matches"] == fresh.KNOWN_MATCHES
    assert result["left_out_cannot_tell"] > 0  # a quarter of the records have no code
    with pytest.raises(FileNotFoundError):
        fresh.main(["score", *where])


def test_the_rules_exist_for_every_domain() -> None:
    for name in DOMAINS:
        text = (fresh.ROOT / "evals" / "fresh_rules" / f"{name}.md").read_text(
            encoding="utf-8"
        )
        assert all(f"`{answer}`" in text for answer in fresh.ANSWERS)
