# SPDX-License-Identifier: MIT
"""Candidate generation keeps the row that should be found, at any list size (RFC-0006)."""

from __future__ import annotations

import json
import random
import tracemalloc
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pytest

pytest.importorskip("numpy")

from joinless.engine import index as index_module
from joinless.engine.index import Candidate, Index
from joinless.engine.types import Row

CATALOGUE = {
    "ram": "Zephyrine Fury memory kit HX432C16FB3/16",
    "ram8": "Zephyrine Fury memory kit HX432C16FB3/8",
    "case": "Quillon clear hard shell case",
    "player": "Quillon bluray player BDP-S360",
    "oven": "Marrowick built in oven",
}


def rows(names: dict[str, str]) -> list[Row]:
    return [Row(key, {"name": value}) for key, value in names.items()]


def found(index: Index, text: str, limit: int = 20) -> list[str]:
    return [
        candidate.id
        for candidate in index.candidates(Row("query", {"title": text}), limit)
    ]


def invented_word(rng: random.Random) -> str:
    return "".join(
        rng.choice("bdfgklmnprstvz") + rng.choice("aeiou")
        for _ in range(rng.randint(2, 4))
    )


def misspelt(rng: random.Random, word: str) -> str:
    at = rng.randrange(len(word))
    letter = rng.choice("aeioubdgklmnprst")
    return rng.choice(
        [
            word[:at] + word[at + 1 :],
            word[:at] + letter + word[at:],
            word[:at] + letter + word[at + 1 :],
        ]
    )


@pytest.fixture
def catalogue() -> Index:
    return Index.build(rows(CATALOGUE))


@pytest.mark.parametrize(
    "spelling", ["HX432C16FB3/16", "hx432c16fb3-16", "hx 432c16fb316", "HX432C16FB316"]
)
def test_one_code_is_found_however_it_is_punctuated(
    catalogue: Index, spelling: str
) -> None:
    assert found(catalogue, spelling)[0] == "ram"


@pytest.mark.parametrize(
    "spelling", ["blu-ray player", "blu ray player", "BLURAY player"]
)
def test_a_compound_word_is_found_joined_or_apart(
    catalogue: Index, spelling: str
) -> None:
    assert found(catalogue, spelling)[0] == "player"


def test_the_parts_of_a_code_find_the_whole(catalogue: Index) -> None:
    assert "player" in found(catalogue, "S360")


def test_an_amount_matches_with_or_without_empty_decimals() -> None:
    index = Index.build([Row("a", {"year": "1997.0"}), Row("b", {"year": "1998"})])
    assert found(index, "1997") == ["a"]


@pytest.mark.parametrize(
    "spelling", ["Marowick", "Marrrowick", "Marrowich", "Marrowikc"]
)
def test_a_single_typo_in_a_rare_word_still_finds_the_row(
    catalogue: Index, spelling: str
) -> None:
    assert found(catalogue, spelling) == ["oven"]


def test_an_exact_spelling_outranks_a_near_one() -> None:
    index = Index.build(rows({"near": "Marowick", "exact": "Marrowick"}))
    assert found(index, "Marrowick") == ["exact", "near"]


def test_neighbouring_short_numbers_are_not_typos_of_each_other() -> None:
    index = Index.build(rows({"a": "10450"}))
    assert found(index, "10460") == []


@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        ("Café Zéphyrine", "CAFE ZEPHYRINE"),
        ("Łudźmir Søndrum", "ludzmir sondrum"),
        ("Straßenquill", "STRASSENQUILL"),
        ("ＺＥＰＨＹＲ", "zephyr"),
        ("翠玉量子製作所", "量子製作"),
        ("カタリナ工房", "カタリナ"),
        ("퀼론상사", "퀼론"),
        ("Зефирин Квиллон", "зефирин"),
        ("شركة زفيرين", "زفيرين"),
        ("ज़ेफिरिन कंपनी", "ज़ेफिरिन"),
        ("Ζεφυρίνη", "ζεφυρινη"),
    ],
)
def test_text_in_any_script_is_found(stored: str, asked: str) -> None:
    index = Index.build(
        [Row("other", {"name": "Quillon 東方"}), Row("it", {"name": stored})]
    )
    assert found(index, asked) == ["it"]


def test_candidates_come_best_first_and_stop_at_the_limit(catalogue: Index) -> None:
    query = Row("query", {"name": CATALOGUE["ram"]})
    ranked = catalogue.candidates(query)
    assert [candidate.id for candidate in ranked] == ["ram", "ram8"]
    assert ranked[0].score > ranked[1].score > 0
    assert catalogue.candidates(query, limit=1) == ranked[:1]


def test_a_copy_of_the_query_scores_one(catalogue: Index) -> None:
    best = catalogue.candidates(Row("query", {"name": CATALOGUE["oven"]}))[0]
    assert best.score == pytest.approx(1, abs=0.02)


def test_a_word_in_a_short_field_outweighs_one_buried_in_a_long_one() -> None:
    filler = "sturdy compact quiet washable folding lightweight durable portable"
    index = Index.build(
        [
            Row("mention", {"name": "Tarvex", "about": f"{filler} suits Quillon"}),
            Row("named", {"name": "Quillon", "about": f"{filler} suits Tarvex"}),
        ]
    )
    assert found(index, "Quillon") == ["named", "mention"]


@pytest.mark.parametrize(
    "fields", [{}, {"name": ""}, {"name": " -- / "}, {"name": "Vandreth"}]
)
def test_a_row_with_nothing_in_common_has_no_candidates(
    catalogue: Index, fields: dict[str, str]
) -> None:
    assert catalogue.candidates(Row("query", fields)) == []


def test_a_row_without_text_still_counts_as_a_row() -> None:
    assert len(Index.build([Row("blank", {}), Row("named", {"name": "Quillon"})])) == 2


def test_an_empty_list_can_be_indexed(tmp_path: Path) -> None:
    Index.build([], directory=tmp_path)
    index = Index.open(tmp_path)
    assert len(index) == 0
    assert found(index, "Quillon") == []


def test_a_limit_below_one_is_refused(catalogue: Index) -> None:
    with pytest.raises(ValueError, match="limit"):
        catalogue.candidates(Row("query", {"name": "Quillon"}), limit=0)


def test_an_identifier_used_twice_is_refused() -> None:
    with pytest.raises(ValueError, match="'b'"):
        Index.build([Row("a", {}), Row("b", {}), Row("b", {"name": "Quillon"})])


def test_rarer_tokens_weigh_more_and_unknown_ones_most(catalogue: Index) -> None:
    assert (
        0
        < catalogue.weight("kit")
        < catalogue.weight("oven")
        < catalogue.weight("vandreth")
    )
    assert catalogue.weight("QUILLON") == catalogue.weight("quillon")
    assert catalogue.weight("hx432c16fb3/16") == catalogue.weight("HX432C16FB316")
    assert catalogue.weight("") == catalogue.weight("vandreth")


@pytest.mark.usefixtures("small_buffers")
def test_a_weight_is_the_same_each_time_it_is_asked(catalogue: Index) -> None:
    tokens = ["zephyrine", "fury", "memory", "kit", "quillon", "clear", "hard", "shell"]
    assert [catalogue.weight(token) for token in tokens * 2] == [
        catalogue.weight(token) for token in tokens
    ] * 2


def test_text_that_is_not_valid_unicode_is_kept_as_it_came() -> None:
    index = Index.build([Row("a\udcff", {"name": "Quillon\udcff Tarvex"})])
    assert found(index, "Tarvex") == ["a\udcff"]


@pytest.fixture
def small_buffers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every buffer fills many times over, as a list of millions would fill the real ones."""
    monkeypatch.setattr(index_module, "_SPILL", 50)
    monkeypatch.setattr(index_module, "_CACHE", 5)
    monkeypatch.setattr(index_module, "_BATCH", 3)


def invented_list(size: int, seed: int = 5) -> list[Row]:
    rng = random.Random(seed)
    vocabulary = [invented_word(rng) for _ in range(size)]
    return [
        Row(
            f"r{number}",
            {
                "name": " ".join(rng.choice(vocabulary) for _ in range(3)),
                "code": f"{rng.choice('QXZ')}{rng.randrange(10**6):06d}",
                "kind": rng.choice(["valve", "gasket"]),
            },
        )
        for number in range(size)
    ]


def misspelt_copies(originals: Iterable[Row]) -> Iterator[Row]:
    """The name alone, with a typo in one of its words."""
    rng = random.Random(11)
    for row in originals:
        words = row.fields["name"].split()
        at = rng.randrange(len(words))
        words[at] = misspelt(rng, words[at])
        yield Row(row.id, {"label": " ".join(words), "type": row.fields["kind"]})


def test_misspelt_rows_find_their_originals() -> None:
    originals = invented_list(2000)
    index = Index.build(originals)
    answers = index.candidates_many(misspelt_copies(originals), limit=10)
    hits = sum(any(c.id == asked for c in ranked) for asked, ranked in answers)
    assert hits / len(originals) >= 0.98


@pytest.mark.parametrize("on_disk", [False, True])
def test_the_answers_do_not_depend_on_buffers_or_storage(
    tmp_path: Path, request: pytest.FixtureRequest, on_disk: bool
) -> None:
    originals = invented_list(200)
    queries = list(misspelt_copies(originals))
    expected = list(Index.build(originals).candidates_many(queries))
    request.getfixturevalue("small_buffers")
    index = Index.build(
        iter(originals), directory=tmp_path / "new" if on_disk else None
    )
    assert list(index.candidates_many(iter(queries))) == expected
    if on_disk:
        assert list(Index.open(tmp_path / "new").candidates_many(queries)) == expected


@pytest.mark.usefixtures("small_buffers")
def test_asking_together_answers_as_asking_alone() -> None:
    originals = invented_list(100)
    index = Index.build(originals)
    queries = [Row("blank", {}), *misspelt_copies(originals)]
    together = list(index.candidates_many(queries, limit=5))
    assert together == [
        (query.id, index.candidates(query, limit=5)) for query in queries
    ]


@pytest.mark.usefixtures("small_buffers")
def test_queries_are_read_only_as_answers_are_taken(catalogue: Index) -> None:
    def endless() -> Iterator[Row]:
        while True:
            yield Row("query", {"name": "Marrowick"})

    asked, ranked = next(catalogue.candidates_many(endless()))
    assert (asked, ranked[0].id) == ("query", "oven")


@pytest.fixture
def small_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    """A budget far below the length of a common term's postings."""
    monkeypatch.setattr(index_module, "_BUDGET", 40)


@pytest.mark.usefixtures("small_budget")
def test_a_rare_term_is_found_among_common_ones() -> None:
    index = Index.build(
        [
            *(Row(f"n{i}", {"name": "steel valve"}) for i in range(500)),
            Row("it", {"name": "Tarvex"}),
        ]
    )
    assert found(index, "steel valve Tarvex")[0] == "it"


@pytest.mark.usefixtures("small_budget")
def test_common_terms_left_unread_still_decide_between_candidates() -> None:
    crowd = [Row(f"n{i}", {"name": "steel"}) for i in range(500)]
    pair = [
        Row("copper", {"name": "Tarvex copper"}),
        Row("steel", {"name": "Tarvex steel"}),
    ]
    assert found(Index.build([*crowd, *pair]), "steel; Tarvex")[:2] == [
        "steel",
        "copper",
    ]


@pytest.mark.usefixtures("small_budget")
def test_a_query_of_common_terms_alone_still_has_candidates() -> None:
    index = Index.build(Row(f"n{i}", {"name": "steel valve"}) for i in range(500))
    assert len(found(index, "steel", limit=10)) == 10


def crowded(*special: Row, everywhere: str = "") -> Index:
    """A list where Tarvex, Quillon and Ostrel are each as common as names get.

    The special rows come last, so they are the last any reading in order would reach.
    """
    rng = random.Random(3)
    crowd = []
    for number in range(900):
        first, last, town = (invented_word(rng) for _ in range(3))
        name = [f"Tarvex {last}", f"{first} Quillon", f"{first} {last}"][number % 3]
        town = "Ostrel" if number % 3 == 2 else town
        fields = {"name": f"{name} {everywhere}", "town": town}
        crowd.append(Row(f"n{number}", fields))
    return Index.build([*crowd, *special])


@pytest.mark.usefixtures("small_budget")
@pytest.mark.parametrize("everywhere", ["", "Limited"])
def test_two_common_names_find_the_row_that_holds_both(everywhere: str) -> None:
    index = crowded(
        Row("it", {"name": f"Quillon Tarvex {everywhere}"}), everywhere=everywhere
    )
    assert found(index, f"Tarvex Quillon {everywhere}")[0] == "it"


@pytest.mark.usefixtures("small_budget")
def test_a_common_name_and_a_common_town_find_the_row_that_holds_both() -> None:
    index = crowded(Row("it", {"name": "Tarvex", "town": "Ostrel"}))
    query = Row("query", {"city": "Ostrel", "customer": "Tarvex"})
    assert index.candidates(query)[0].id == "it"


@pytest.mark.usefixtures("small_budget")
@pytest.mark.parametrize(
    ("stored", "asked"),
    [
        ("ze.quill@mail.example", "ZE.QUILL@MAIL.EXAMPLE"),
        ("417 220 9051", "417-220-9051"),
    ],
)
def test_a_shared_contact_decides_between_rows_of_one_common_name(
    stored: str, asked: str
) -> None:
    index = crowded(Row("it", {"name": "Tarvex", "contact": stored}))
    query = Row("query", {"customer": "Tarvex", "reach": asked})
    assert index.candidates(query)[0].id == "it"


@pytest.mark.usefixtures("small_budget")
def test_rows_of_one_common_name_are_ordered_by_their_other_fields() -> None:
    namesakes = [Row(f"n{i}", {"name": "Tarvex", "town": "Plovra"}) for i in range(500)]
    index = Index.build([*namesakes, Row("it", {"name": "Tarvex", "town": "Ostrel"})])
    ranked = index.candidates(Row("query", {"name": "Tarvex", "town": "Ostrel"}))
    assert ranked[0].id == "it"
    assert ranked[0].score > ranked[1].score


@pytest.mark.usefixtures("small_budget")
def test_a_list_that_left_out_rows_as_good_says_so() -> None:
    index = crowded(Row("it", {"name": "Quillon Tarvex"}))
    asked = [
        Row("many", {"name": "Tarvex"}),
        Row("one", {"name": "Tarvex Quillon"}),
        Row("none", {"name": "Vandrethimo"}),
    ]
    cut = {name: ranked.cut for name, ranked in index.candidates_many(asked)}
    assert cut == {"many": True, "one": False, "none": False}


def test_a_list_with_room_for_every_good_row_is_not_cut() -> None:
    index = Index.build(Row(f"n{i}", {"name": "Tarvex"}) for i in range(5))
    query = Row("query", {"name": "Tarvex"})
    assert not index.candidates(query, limit=5).cut
    assert index.candidates(query, limit=4).cut


@pytest.mark.usefixtures("small_budget")
def test_a_word_in_every_row_still_scores() -> None:
    ranked = crowded(everywhere="Limited").candidates(Row("query", {"name": "Limited"}))
    assert len(ranked) == 20
    assert ranked[-1].score > 0
    assert ranked.cut


@pytest.mark.usefixtures("small_budget")
def test_reading_that_has_to_stop_early_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index = crowded()
    query = Row("query", {"name": "Tarvex; Quillon", "town": "Ostrel"})
    assert not index.candidates(query, limit=1000).cut
    monkeypatch.setattr(index_module, "_PASSES", 0)
    assert index.candidates(query, limit=1000).cut


def test_no_good_row_is_missing_from_a_list_that_is_not_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compared with reading everything, for lists of nothing but common words."""
    rng = random.Random(17)
    words = [invented_word(rng) for _ in range(12)]
    places = [invented_word(rng) for _ in range(5)]
    listed = [
        Row(
            f"r{number}",
            {
                "name": " ".join(rng.sample(words, rng.randint(1, 3))),
                "town": rng.choice(["", *places]),
            },
        )
        for number in range(1500)
    ]
    index = Index.build(listed)
    queries = rng.sample(listed, 200)
    everything = dict(index.candidates_many(queries, limit=len(listed)))
    monkeypatch.setattr(index_module, "_BUDGET", 40)
    monkeypatch.setattr(index_module, "_CACHE", 5)
    whole = 0
    for asked, ranked in index.candidates_many(queries):
        full = everything[asked]
        assert ranked[0].score == pytest.approx(full[0].score, abs=1e-3)
        if not ranked.cut:
            whole += 1
            good = {c.id for c in full if c.score > 0.61 * full[0].score}
            assert good <= {c.id for c in ranked}
    assert whole > 50


def test_building_does_not_hold_the_text_of_the_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(index_module, "_SPILL", 10_000)
    monkeypatch.setattr(index_module, "_CACHE", 1_000)
    Index.build([], directory=tmp_path)
    sentence = "sturdy compact quiet washable folding " * 40
    size = 3_000
    text = size * len(sentence)
    tracemalloc.start()
    Index.build(
        (Row(str(i), {"about": f"{sentence} {i}"}) for i in range(size)),
        directory=tmp_path,
    )
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < text / 2


def test_building_again_replaces_the_index(tmp_path: Path) -> None:
    Index.build(rows(CATALOGUE), directory=tmp_path)
    Index.build([Row("only", {"name": "Tarvex"})], directory=tmp_path)
    index = Index.open(tmp_path)
    assert (len(index), found(index, "Tarvex"), found(index, "oven")) == (
        1,
        ["only"],
        [],
    )


def test_no_working_files_are_left_behind(tmp_path: Path) -> None:
    Index.build(rows(CATALOGUE), directory=tmp_path)
    assert not list(tmp_path.glob("*spill*"))


def interrupt(directory: Path) -> None:
    def failing() -> Iterator[Row]:
        yield Row("a", {"name": "Quillon"})
        raise OSError("disk unplugged")

    with pytest.raises(OSError, match="unplugged"):
        Index.build(failing(), directory=directory)


def shorten(directory: Path) -> None:
    path = directory / "rows.bin"
    path.write_bytes(path.read_bytes()[:-4])


def lose(directory: Path) -> None:
    (directory / "rows.bin").unlink()


def from_the_future(directory: Path) -> None:
    path = directory / "index.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema": 999}))


@pytest.mark.parametrize("damage", [interrupt, shorten, lose, from_the_future])
def test_a_damaged_index_is_refused(
    tmp_path: Path, damage: Callable[[Path], None]
) -> None:
    Index.build(rows(CATALOGUE), directory=tmp_path)
    damage(tmp_path)
    with pytest.raises(ValueError, match="build it again"):
        Index.open(tmp_path)


def test_a_candidate_is_an_identifier_and_a_score() -> None:
    assert Candidate("a", 0.5) == Candidate(id="a", score=0.5)
