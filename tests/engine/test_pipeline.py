# SPDX-License-Identifier: MIT
"""The whole engine: lists in, decided links out."""

from __future__ import annotations

import gc
import json
import random
import subprocess
import sys
import warnings
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import replace
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from joinless.engine import pipeline
from joinless.engine.compare import (
    CONFIRMED,
    GENERAL,
    RIVALRY,
    Comparer,
    Field,
    Role,
    Schema,
)
from joinless.engine.decide import Policy
from joinless.engine.model import Calibration, Tree, TreeModel, UnusableModel
from joinless.engine.pipeline import Engine, Pair
from joinless.engine.reading import Watched
from joinless.engine.second import EVIDENCE, READER
from joinless.engine.types import Decision, Link, Row

MAKERS = ["zorblat", "quibbix", "nembly", "farlow", "dretch"]
KINDS = ["kettle", "toaster", "lamp", "fan heater", "radio", "blender"]
COLOURS = ["red", "blue", "green", "black"]


def catalogue(size: int, seed: int) -> tuple[list[Row], list[Row]]:
    """One product per number in both lists, written differently, with near twins around it."""
    rng = random.Random(seed)
    left, right = [], []
    for i in range(size):
        maker, kind, colour = rng.choice(MAKERS), rng.choice(KINDS), rng.choice(COLOURS)
        code = f"{maker[0]}{kind[0]}-{rng.randrange(1000, 9999)}"
        price = rng.randrange(10, 200)
        shown = code if rng.random() < 0.8 else ""
        left.append(
            Row(
                f"L{i}",
                {"name": f"{maker} {kind} {colour} {shown}", "price": str(price)},
            )
        )
        words = [maker.upper(), kind, code.replace("-", ""), colour]
        rng.shuffle(words)
        price += rng.randrange(-3, 4)
        right.append(Row(f"R{i}", {"title": " ".join(words), "cost": f"${price}.00"}))
    return left, right


def labelled(size: int, seed: int) -> tuple[list[Pair], list[int]]:
    """Every third record has no partner: the best candidate on offer may still be wrong."""
    left, right = catalogue(size, seed)
    rng = random.Random(seed)
    pairs = [
        (left[i], right[j])
        for i in range(size)
        for j in sorted({i, *rng.sample(range(size), 8)})
        if i != j or i % 3
    ]
    return pairs, [int(a.id[1:] == b.id[1:]) for a, b in pairs]


@pytest.fixture(scope="module")
def engine() -> Engine:
    pairs, labels = labelled(120, seed=1)
    return Engine.fit(pairs, labels, rounds=60, leaves=8, seeds=1)


@pytest.fixture(scope="module")
def alone() -> Engine:
    pairs, labels = labelled(120, seed=1)
    return Engine.fit(
        pairs,
        labels,
        rivals=False,
        confirmed=False,
        precision=0.9,
        rounds=60,
        leaves=8,
        seeds=1,
    )


def test_an_engine_learns_from_labels_and_links_new_lists(engine: Engine) -> None:
    left, right = catalogue(150, seed=2)
    links = list(engine.link(iter(left), iter(right)))
    matches = [link for link in links if link.decision is Decision.MATCH]
    correct = sum(link.left[1:] == link.right[1:] for link in matches)
    assert correct / len(matches) > 0.95
    assert correct / 150 > 0.85
    assert len({link.left for link in matches}) == len(matches)
    assert len({link.right for link in matches}) == len(matches)
    assert all(link.probability >= engine.policy.unsure_from for link in links)


def test_links_are_one_to_one_only_if_the_labelled_matches_are() -> None:
    pairs, labels = labelled(60, seed=4)
    twins = [(left, Row(f"{right.id}b", right.fields)) for left, right in pairs]
    quick: dict[str, Any] = {"rounds": 5, "leaves": 4, "seeds": 1}
    assert Engine.fit(pairs, labels, **quick).policy.one_to_one
    assert not Engine.fit(pairs + twins, labels * 2, **quick).policy.one_to_one
    told = Engine.fit(pairs + twins, labels * 2, one_to_one=True, **quick)
    assert told.policy.one_to_one


def test_a_link_shows_its_evidence_and_leaves_out_what_was_missing(
    engine: Engine,
) -> None:
    left, right = catalogue(30, seed=3)
    link, *_ = engine.link(left, right)
    assert link.evidence.keys() < set(engine.model.names)
    assert link.evidence["title: overlap both ways"] > 0
    assert any(name in link.evidence for name in RIVALRY)
    assert "likely" in link.reason


def test_linking_and_scoring_the_same_pairs_agree(engine: Engine) -> None:
    left, right = catalogue(12, seed=4)
    everything = [(a, b) for a in left for b in right]
    open_minded = Engine(
        engine.schema, engine.model, replace(engine.policy, unsure_from=0.0)
    )
    linked = {(k.left, k.right): k for k in open_minded.link(left, right, limit=12)}
    scored = {(k.left, k.right): k for k in open_minded.score_pairs(everything)}
    assert len(linked) > 50
    for key, link in linked.items():
        assert link.evidence == pytest.approx(scored[key].evidence)
        assert link.probability == pytest.approx(scored[key].probability)


def test_batches_do_not_change_the_answer(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = catalogue(40, seed=5)
    whole = list(engine.link(left, right))
    monkeypatch.setattr(pipeline, "_BATCH", 7)
    monkeypatch.setattr(pipeline, "_PROFILES", 2)
    assert list(engine.link(left, right)) == whole


def test_word_statistics_may_come_from_a_sample(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = catalogue(100, seed=6)
    monkeypatch.setattr(pipeline, "_SAMPLE", 30)
    matches = [k for k in engine.link(left, right) if k.decision is Decision.MATCH]
    assert sum(k.left[1:] == k.right[1:] for k in matches) > 70


def test_an_empty_list_links_nothing(engine: Engine) -> None:
    left, right = catalogue(3, seed=7)
    assert list(engine.link([], right)) == list(engine.link(left, [])) == []
    assert engine.score_pairs([]) == []


def test_a_repeated_identifier_is_refused_by_list_and_name(engine: Engine) -> None:
    left, right = catalogue(3, seed=7)
    with pytest.raises(
        ValueError, match=r"'L0' is used by more than one row of the left list"
    ):
        list(engine.link([*left, left[0]], right))
    with pytest.raises(
        ValueError, match=r"'R1' is used by more than one row of the right list"
    ):
        list(engine.link(left, [*right, right[1]]))
    impostor = Row(left[0].id, {"name": "something else"})
    with pytest.raises(
        ValueError, match=r"'L0' names two different rows of the left list"
    ):
        engine.score_pairs([(left[0], right[0]), (impostor, right[1])])


def test_a_list_without_its_title_column_is_refused(engine: Engine) -> None:
    left, right = catalogue(3, seed=7)
    with pytest.raises(
        ValueError, match=r"right list has no column 'title'.*\['name', 'price'\]"
    ):
        list(engine.link(left, [Row(r.id, r.fields) for r in left]))
    # One row that has it is enough: a missing cell may simply have been left out.
    untitled = [Row(r.id, {"cost": "$1"}) for r in right[:2]]
    list(engine.link(left, [*untitled, right[2]]))


def test_a_list_that_fails_while_being_read_leaves_nothing_open(engine: Engine) -> None:
    def broken() -> Iterator[Row]:
        yield Row("a", {"name": "kettle"})
        raise OSError("disk gone")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(OSError, match="disk gone"):
            list(engine.link(broken(), []))
        gc.collect()


def test_a_background_counted_once_can_be_asked_many_times(engine: Engine) -> None:
    left, right = catalogue(40, seed=13)
    pairs = [(left[0], right[j]) for j in range(10)]
    background = Comparer(engine.schema, (), right)
    first = engine.score_pairs(pairs, background)
    assert engine.score_pairs(pairs, background) == first
    counted_now = engine.score_pairs(pairs, right)
    assert [k.decision for k in first] == [k.decision for k in counted_now]
    other = Schema((Field("name", "title", Role.TITLE),))
    with pytest.raises(ValueError, match="another schema"):
        engine.score_pairs(pairs, Comparer(other, (), right))


def test_nothing_can_be_learned_from_no_pairs() -> None:
    with pytest.raises(ValueError, match="none were given"):
        Engine.fit([], [])


def test_pairs_are_answered_in_the_order_given_even_when_repeated(
    engine: Engine,
) -> None:
    left, right = catalogue(20, seed=8)
    pairs = [(left[i], right[j]) for i, j in [(3, 3), (1, 2), (0, 0), (3, 3)]]
    links = engine.score_pairs(pairs, background=right)
    assert [(k.left, k.right) for k in links] == [(a.id, b.id) for a, b in pairs]
    assert links[0] == links[3]
    assert links[0].decision is Decision.MATCH
    assert links[1].decision is Decision.NO_MATCH


def test_of_two_identical_candidates_neither_is_chosen_by_chance(alone: Engine) -> None:
    left, right = catalogue(20, seed=9)
    pairs = [(left[5], right[5]), (left[5], replace(right[5], id="twin"))]
    strict = Engine(alone.schema, alone.model, Policy(0.01, 0.01))
    for link in strict.score_pairs(pairs, right):
        assert link.decision is Decision.UNSURE
        assert "too close to separate" in link.reason
    loose = Engine(alone.schema, alone.model, Policy(0.01, 0.01, one_to_one=False))
    assert {k.decision for k in loose.score_pairs(pairs, right)} == {Decision.MATCH}


def test_a_record_goes_to_its_better_candidate_only(alone: Engine) -> None:
    left, right = catalogue(20, seed=9)
    worse = Row("worse", {"title": "ZORBLAT gadget", "cost": right[5].fields["cost"]})
    strict = Engine(alone.schema, alone.model, Policy(0.0, 0.0))
    best, other = strict.score_pairs([(left[5], right[5]), (left[5], worse)], right)
    assert (best.decision, other.decision) == (Decision.MATCH, Decision.NO_MATCH)
    assert "went to a candidate" in other.reason


def test_a_confirmed_link_counts_against_a_second_one_for_its_record() -> None:
    # Two right rows read the same and one of them is the match, so words cannot tell which.
    def twins(size: int, seed: int) -> tuple[list[Row], list[Row]]:
        left, right = catalogue(size, seed)
        return left, [replace(r, id=f"{r.id}{which}") for r in right for which in "ab"]

    left, right = twins(150, seed=14)
    pairs = [(a, b) for i, a in enumerate(left) for b in right[2 * i : 2 * i + 2]]
    chosen = random.Random(0).choices("ab", k=len(left))
    labels = [int(b.id[-1] == chosen[i // 2]) for i, (_, b) in enumerate(pairs)]
    engine = Engine.fit(pairs, labels, rounds=60, leaves=8, seeds=1)

    left, right = twins(20, seed=15)
    pairs = [(left[0], right[0]), (left[0], right[1])]
    before = engine.score_pairs(pairs, right)
    assert before[0].probability == before[1].probability
    assert {k.decision for k in before} == {Decision.UNSURE}
    assert not set(CONFIRMED) & before[0].evidence.keys()

    known = [("L0", "R0b")]
    other, own = engine.score_pairs(pairs, right, confirmed=known)
    assert (other.decision, own.decision) == (Decision.NO_MATCH, Decision.MATCH)
    assert (other.evidence[CONFIRMED[0]], own.evidence[CONFIRMED[0]]) == (1, 0)
    links = engine.link(left, right, confirmed=known)
    assert {
        k.right for k in links if k.left == "L0" and k.decision is not Decision.NO_MATCH
    } == {"R0b"}

    many = Engine(engine.schema, engine.model, replace(engine.policy, one_to_one=False))
    other, _ = many.score_pairs(pairs, right, confirmed=known)
    assert other.probability < before[0].probability  # as the labels taught it


class Oracle:
    """A reader that is right nine times in ten, and always gives the same answer."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def margins(self, pairs: Sequence[Pair]) -> list[float]:
        self.asked += [(a.id, b.id) for a, b in pairs]
        return [self._margin(a.id, b.id) for a, b in pairs]

    def _margin(self, left: str, right: str) -> float:
        wrong = random.Random(f"{left} {right}").random() < 0.1
        return 4.0 if (left[1:] == right[1:].rstrip("ab")) != wrong else -4.0


def vague(size: int, seed: int) -> tuple[list[Row], list[Row]]:
    """Without codes or prices several products read the same, so words cannot decide."""
    left, right = catalogue(size, seed)
    return (
        [Row(r.id, {"name": " ".join(r.fields["name"].split()[:3])}) for r in left],
        [
            Row(
                r.id,
                {
                    "title": " ".join(
                        w for w in r.fields["title"].split() if w.isalpha()
                    )
                },
            )
            for r in right
        ],
    )


QUICK: dict[str, Any] = {"rounds": 40, "leaves": 6, "seeds": 1}


@pytest.fixture(scope="module")
def vague_pairs() -> tuple[list[Pair], list[int]]:
    left, right = vague(120, seed=21)
    index = {(a.id, b.id) for a, b in labelled(120, seed=21)[0]}
    pairs = [(a, b) for a in left for b in right if (a.id, b.id) in index]
    return pairs, [int(a.id[1:] == b.id[1:]) for a, b in pairs]


@pytest.fixture(scope="module")
def reading(vague_pairs: tuple[list[Pair], list[int]]) -> Engine:
    return Engine.fit(*vague_pairs, reader=Oracle(), question="product", **QUICK)


def right_answers(links: Iterator[Link]) -> tuple[int, int]:
    matches = [k for k in links if k.decision is Decision.MATCH]
    return sum(k.left[1:] == k.right[1:] for k in matches), len(matches)


def test_a_reader_settles_what_words_cannot(reading: Engine) -> None:
    left, right = vague(120, seed=22)
    correct, answered = right_answers(reading.link(left, right, reader=Oracle()))
    without, _ = right_answers(reading.link(left, right))
    assert correct > without + 15
    assert correct / answered > 0.75


def test_only_doubtful_pairs_are_read(
    vague_pairs: tuple[list[Pair], list[int]],
) -> None:
    reader = Oracle()
    engine = Engine.fit(
        *vague_pairs, reader=reader, read_band=(0.01, 0.9), reads=2, **QUICK
    )
    assert 0 < len(set(reader.asked)) == len(reader.asked) < len(vague_pairs[0]) / 2
    left, right = vague(40, seed=23)
    first = {(k.left, k.right): k for k in engine.score_pairs(_all(left, right))}
    reader = Oracle()
    second = engine.score_pairs(_all(left, right), reader=reader)
    assert max(Counter(a for a, _ in reader.asked).values()) == 2
    assert all(0.01 < first[key].probability < 0.9 for key in reader.asked)
    read = [k for k in second if READER in k.evidence]
    assert [(k.left, k.right) for k in read] == sorted(
        reader.asked, key=[(k.left, k.right) for k in second].index
    )
    for link in second:
        if first[link.left, link.right].probability <= 0.01:
            assert link.probability == first[link.left, link.right].probability


def _all(left: list[Row], right: list[Row]) -> list[Pair]:
    return [(a, b) for a in left for b in right]


def test_the_first_look_still_works_alone_and_says_so(
    reading: Engine, vague_pairs: tuple[list[Pair], list[int]]
) -> None:
    plain = Engine.fit(*vague_pairs, **QUICK)
    assert (reading.policy, reading.model.to_json()) == (
        plain.policy,
        plain.model.to_json(),
    )
    left, right = vague(30, seed=24)
    said = "; judged without the reader this engine was fitted with"
    for ask in (
        lambda e: e.link(left, right),
        lambda e: e.score_pairs(_all(left, right)),
    ):
        links, expected = list(ask(reading)), list(ask(plain))
        assert links == [replace(k, reason=k.reason + said) for k in expected]
    assert all(said not in k.reason for k in reading.link(left, right, reader=Oracle()))


def test_a_reader_the_engine_never_learned_from_is_refused(engine: Engine) -> None:
    left, right = catalogue(3, seed=7)
    with pytest.raises(ValueError, match="fitted without a reader"):
        list(engine.link(left, right, reader=Oracle()))
    with pytest.raises(ValueError, match="fitted without a reader"):
        engine.score_pairs([(left[0], right[0])], reader=Oracle())


def test_linking_and_scoring_agree_when_reading_too(
    reading: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    left, right = vague(20, seed=25)
    linked = list(reading.link(left, right, limit=20, reader=Oracle()))
    # Only the candidates that linking found: any other would be one more rival.
    everything = Engine(
        reading.schema, reading.model, replace(reading.policy, unsure_from=0.0)
    )
    lefts, rights = {r.id: r for r in left}, {r.id: r for r in right}
    pairs = [
        (lefts[k.left], rights[k.right]) for k in everything.link(left, right, limit=20)
    ]
    random.Random(0).shuffle(pairs)
    pairs.sort(key=lambda pair: int(pair[1].id[1:]))
    scored = {
        (k.left, k.right): k
        for k in reading.score_pairs(pairs + pairs[:50], reader=Oracle())
    }
    assert linked
    for link in linked:
        same = scored[link.left, link.right]
        assert (link.decision, link.reason) == (same.decision, same.reason)
        assert link.probability == pytest.approx(same.probability)
        assert link.evidence == pytest.approx(same.evidence)
    monkeypatch.setattr(pipeline, "_BATCH", 7)
    assert list(reading.link(left, right, limit=20, reader=Oracle())) == linked


def test_confirmed_links_count_in_the_second_look_too(reading: Engine) -> None:
    left, right = vague(20, seed=26)
    before, after = (
        reading.score_pairs(
            [(left[1], right[1])], right, confirmed=known, reader=Oracle()
        )
        for known in ((), [("L1", "R7")])
    )
    assert after[0].probability < before[0].probability


def test_an_engine_may_learn_from_a_reader_without_confirmed_links(
    vague_pairs: tuple[list[Pair], list[int]],
) -> None:
    # Watched, so that the pairs are asked for a slice at a time.
    reader = Watched(Oracle().margins, lambda _: None)
    engine = Engine.fit(*vague_pairs, reader=reader, confirmed=False, **QUICK)
    left, right = vague(20, seed=26)
    pair = [(left[1], right[1])]
    told = engine.score_pairs(pair, right, confirmed=[("L1", "R7")], reader=Oracle())
    assert told == engine.score_pairs(pair, right, reader=Oracle())


def test_a_reader_is_not_called_when_nothing_is_in_doubt(reading: Engine) -> None:
    assert reading.second is not None
    sure = Engine(
        reading.schema,
        reading.model,
        reading.policy,
        replace(reading.second, band=(0.0, 1e-9)),
    )
    left, right = vague(5, seed=25)
    reader = Oracle()
    links = sure.score_pairs(_all(left, right), reader=reader)
    assert not reader.asked
    assert not any(READER in k.evidence for k in links)


def test_a_reader_that_skips_a_pair_is_refused(reading: Engine) -> None:
    class Forgetful(Oracle):
        def margins(self, pairs: Sequence[Pair]) -> list[float]:
            return super().margins(pairs)[1:]

    left, right = vague(20, seed=25)
    with pytest.raises(ValueError, match=r"asked about \d+ pairs and answered \d+"):
        list(reading.link(left, right, reader=Forgetful()))


def test_lists_with_nothing_in_common_link_nothing(reading: Engine) -> None:
    left, right = [Row("a", {"name": "kettle"})], [Row("b", {"title": "zzz"})]
    assert list(reading.link(left, right, reader=Oracle())) == []


def test_two_candidates_too_close_to_separate_are_both_unsure(engine: Engine) -> None:
    left, right = catalogue(1, seed=5)
    right = [replace(right[0], id=i) for i in "xy"]
    found = list(engine.link(left, right))
    assert [link.decision for link in found] == [Decision.UNSURE] * 2
    assert all("too close to separate" in link.reason for link in found)
    for told, margin in ((True, 0.02), (False, 0.0)):
        assert (
            engine.tune(*labelled(60, seed=4), one_to_one=told).policy.margin == margin
        )


# --- labels that hold more matches than the lists ---------------------------------------


def test_told_that_matches_are_rarer_an_engine_finds_each_pair_less_likely(
    vague_pairs: tuple[list[Pair], list[int]],
) -> None:
    pairs, labels = vague_pairs
    share = sum(labels) / len(labels) / 10

    def chances(engine: Engine, reader: Oracle | None = None) -> list[float]:
        return [k.probability for k in engine.score_pairs(pairs, reader=reader)]

    plain = Engine.fit(pairs, labels, reader=Oracle(), **QUICK)
    told = Engine.fit(pairs, labels, reader=Oracle(), share=share, **QUICK)
    before, after = chances(plain), chances(told)
    doubted = [(b, a) for b, a in zip(before, after, strict=True) if 0.2 < b < 0.8]
    assert doubted
    assert all(0 < a < b / 2 for b, a in doubted)
    # Tuning leaves the first look as it is, and tells the second.
    tuned = plain.tune(pairs, labels, reader=Oracle(), share=share)
    assert chances(tuned) == before
    for engine in (told, tuned):
        assert sum(chances(engine, Oracle())) < 0.9 * sum(chances(plain, Oracle()))


def test_a_share_that_is_none_is_refused() -> None:
    pairs, labels = labelled(60, seed=4)
    for share in (0.0, 1.0, 40.0):
        with pytest.raises(ValueError, match="between 0 and 1"):
            Engine.fit(pairs, labels, share=share, **QUICK)


# --- pairs given more than once ------------------------------------------------------


def test_a_pair_given_both_ways_round_never_vouches_for_itself() -> None:
    """Labels drawn at random teach nothing, and repeating them must not seem to."""
    draw = random.Random(3)
    rows = [Row(f"r{i:03}", {"name": f"kettle {draw.random()}"}) for i in range(200)]
    pairs = [(rows[i], rows[i + 100]) for i in range(100)]
    labels = [int(draw.random() < 0.5) for _ in pairs]
    once = Engine.fit(pairs, labels, one_list=True, **QUICK)
    twice = Engine.fit(
        pairs + [(b, a) for a, b in pairs], labels * 2, one_list=True, **QUICK
    )
    chances = [link.probability for link in twice.score_pairs(pairs)]
    assert twice.policy.match_at == pytest.approx(once.policy.match_at, abs=0.15)
    with pytest.raises(ValueError, match="no threshold reaches"):
        Engine.fit(
            pairs + [(b, a) for a, b in pairs],
            labels * 2,
            one_list=True,
            precision=0.99,
            **QUICK,
        )
    assert min(chances) < max(chances)


def test_a_pair_labelled_both_ways_is_named(engine: Engine) -> None:
    pairs, labels = labelled(60, seed=4)
    pairs, labels = [*pairs, pairs[0]], [*labels, 1 - labels[0]]
    left, right = pairs[0][0].id, pairs[0][1].id
    for learn in (Engine.fit, engine.tune):
        with pytest.raises(ValueError, match=f"'{left}', '{right}' is labelled both"):
            learn(pairs, labels)


# --- tuned to other lists --------------------------------------------------------------


def test_tuning_changes_the_decisions_and_never_the_first_look(
    engine: Engine, vague_pairs: tuple[list[Pair], list[int]]
) -> None:
    pairs, labels = vague_pairs
    strict = Engine(engine.schema, engine.model, Policy(0.99, 0.99))
    tuned = strict.tune(pairs, labels)
    assert (tuned.schema, tuned.model, tuned.second) == (
        engine.schema,
        engine.model,
        None,
    )
    left, right = vague(120, seed=22)
    before, after = (right_answers(e.link(left, right)) for e in (strict, tuned))
    assert after[0] > before[0] + 10
    assert after[0] / after[1] > 0.5


def test_tuning_teaches_an_engine_to_use_a_reader(
    engine: Engine, vague_pairs: tuple[list[Pair], list[int]]
) -> None:
    pairs, labels = vague_pairs
    tuned = engine.tune(pairs, labels, reader=Oracle(), question="party")
    assert tuned.second is not None
    assert tuned.second.question == "party"
    left, right = vague(120, seed=22)
    correct, answered = right_answers(tuned.link(left, right, reader=Oracle()))
    assert correct / answered > 0.75
    assert correct > right_answers(tuned.link(left, right))[0]


def test_tuning_keeps_one_to_one_as_it_was_unless_told(engine: Engine) -> None:
    pairs, labels = labelled(60, seed=4)
    twins = [(left, Row(f"{right.id}b", right.fields)) for left, right in pairs]
    pairs, labels = pairs + twins, labels * 2
    assert engine.tune(pairs, labels).policy.one_to_one
    told = engine.tune(pairs, labels, one_to_one=False, precision=0.8)
    assert not told.policy.one_to_one
    assert told.policy.unsure_from <= told.policy.match_at


def test_an_engine_that_judges_pairs_alone_is_tuned_alone(alone: Engine) -> None:
    pairs, labels = labelled(60, seed=4)
    tuned = alone.tune(pairs, labels, reader=Oracle(), one_to_one=False)
    assert tuned.second is not None
    leads = [name for name in EVIDENCE if "lead" in name]
    assert len(leads) == 3
    weight = dict(zip(EVIDENCE, tuned.second.weights, strict=False))
    assert [weight[name] for name in leads] == [0, 0, 0]


def test_too_few_labels_to_tune_on_are_refused(engine: Engine) -> None:
    pairs, labels = labelled(60, seed=4)
    matches = [pair for pair, label in zip(pairs, labels, strict=True) if label]
    others = [pair for pair, label in zip(pairs, labels, strict=True) if not label]
    with pytest.raises(ValueError, match="at least 10 matches .* given 9 and 91"):
        engine.tune(matches[:9] + others[:91], [1] * 9 + [0] * 91)
    with pytest.raises(ValueError, match="given 20 and 9"):
        engine.tune(matches[:20] + others[:9], [1] * 20 + [0] * 9)
    # Enough to set a threshold, but nothing here is in doubt, so a reader has no use.
    hundred, truth = matches[:10] + others[:90], [1] * 10 + [0] * 90
    assert engine.tune(hundred, truth).policy.one_to_one
    with pytest.raises(ValueError, match="label more pairs that look alike"):
        engine.tune(hundred, truth, reader=Oracle(), read_band=(0.99, 1.0))


# --- one list, compared with itself ----------------------------------------------------


def copies(size: int, seed: int, third: bool = False) -> list[Row]:
    """One list naming each product twice, or three times. A copy's letter comes first, so
    that copies are far apart, and its number says what it is a copy of."""
    left, right = catalogue(size, seed)
    rows = [Row(f"a{r.id[1:]}", r.fields) for r in left]
    for r in right:
        fields = {"name": r.fields["title"], "price": r.fields["cost"]}
        rows.append(Row(f"b{r.id[1:]}", fields))
        if third:
            words = " ".join(reversed(fields["name"].split()))
            rows.append(Row(f"c{r.id[1:]}", {**fields, "name": words}))
    random.Random(seed).shuffle(rows)
    return rows


def same(left: str, right: str) -> bool:
    return left[1:] == right[1:]


def within(rows: list[Row], seed: int) -> tuple[list[Pair], list[int]]:
    """Pairs of the list, in no particular order or direction. A third have no partner."""
    rng = random.Random(seed)
    pairs = [
        (a, b)
        for a, b in combinations(rows, 2)
        if (int(a.id[1:]) % 3 if same(a.id, b.id) else rng.random() < 0.05)
    ]
    pairs = [pair if rng.random() < 0.5 else pair[::-1] for pair in pairs]
    return pairs, [int(same(a.id, b.id)) for a, b in pairs]


@pytest.fixture(scope="module")
def one_list() -> Engine:
    pairs, labels = within(copies(120, seed=31), seed=31)
    return Engine.fit(pairs, labels, one_list=True, reader=Oracle(), **QUICK)


def test_one_list_is_linked_with_itself(one_list: Engine) -> None:
    rows = copies(100, seed=32)
    links = list(one_list.link(iter(rows)))
    assert all(k.left < k.right for k in links)
    assert len({(k.left, k.right) for k in links}) == len(links)
    matches = [k for k in links if k.decision is Decision.MATCH]
    correct = sum(same(k.left, k.right) for k in matches)
    assert correct / len(matches) > 0.9
    assert correct > 80
    # One to one: a record is in one match, whichever side it stands on.
    used = [record for k in matches for record in (k.left, k.right)]
    assert len(set(used)) == len(used)


def test_within_one_list_the_threshold_counts_only_pairs_that_get_their_record(
    one_list: Engine,
) -> None:
    pairs, labels = within(copies(120, seed=31), seed=31)
    many = Engine.fit(pairs, labels, one_list=True, one_to_one=False, **QUICK)
    # Most wrong pairs lose their record to the right one, so a lower bar will do.
    assert one_list.policy.match_at < many.policy.match_at
    strict = Engine.fit(pairs, labels, one_list=True, precision=0.95, **QUICK)
    matches = [
        k for k in strict.link(copies(100, seed=32)) if k.decision is Decision.MATCH
    ]
    assert sum(same(k.left, k.right) for k in matches) / len(matches) > 0.9
    assert strict.policy.unsure_from > 0


def test_pairs_too_unlikely_to_report_still_have_a_say_in_one_list() -> None:
    model = TreeModel(
        ["title: same words in any order"],
        [
            Tree(
                feature=[0, 0],
                threshold=[40.0, 90.0],
                nan_left=[True, True],
                left=[~0, ~1],
                right=[1, ~2],
                value=[0.0, 0.1, 0.5],
            )
        ],
        Calibration([0.0, 1.0], [0.0, 1.0]),
    )
    schema = Schema((Field("name", "name", Role.TITLE),), one_list=True)
    engine = Engine(schema, model, Policy(0.3, 0.3))
    names = {"a": "kettle lamp", "b": "lamp kettle", "c": "kettle xx", "d": "lamp yy"}
    rows = {key: Row(key, {"name": name}) for key, name in names.items()}
    # Two unlikely partners together outweigh one that is even, but only it is reported.
    (link,) = engine.link(rows.values())
    assert (link.left, link.right, link.decision) == ("a", "b", Decision.UNSURE)
    assert "fit better elsewhere" in link.reason
    scored = engine.score_pairs([*combinations(rows.values(), 2)])
    assert scored[0].decision is Decision.UNSURE
    assert {k.decision for k in scored[1:]} == {Decision.NO_MATCH}
    (alone,) = engine.link([rows["a"], rows["b"]])
    assert alone.decision is Decision.MATCH


def test_copies_beyond_two_are_all_linked_if_the_labels_were() -> None:
    pairs, labels = within(copies(80, seed=33, third=True), seed=33)
    engine = Engine.fit(pairs, labels, one_list=True, **QUICK)
    assert not engine.policy.one_to_one
    links = engine.link(copies(40, seed=34, third=True))
    found = {
        (k.left, k.right)
        for k in links
        if k.decision is Decision.MATCH and same(k.left, k.right)
    }
    whole = [
        i
        for i in range(40)
        if {(f"a{i}", f"b{i}"), (f"a{i}", f"c{i}"), (f"b{i}", f"c{i}")} <= found
    ]
    assert len(whole) > 25


def test_which_of_two_records_is_named_first_does_not_matter(one_list: Engine) -> None:
    rows = {r.id: r for r in copies(20, seed=35)}
    linked = list(one_list.link(rows.values(), limit=40, reader=Oracle()))
    everything = replace(one_list.policy, unsure_from=0.0)
    pairs = [
        (rows[k.right], rows[k.left])
        for k in Engine(one_list.schema, one_list.model, everything).link(
            rows.values(), limit=40
        )
    ]
    scored = {
        (k.right, k.left): k
        for k in one_list.score_pairs(
            pairs + [pair[::-1] for pair in pairs[:9]], reader=Oracle()
        )
    }
    assert len(scored) == len(pairs) + 9
    assert linked
    for link in linked:
        turned = scored[link.left, link.right]
        assert (link.decision, link.reason) == (turned.decision, turned.reason)
        assert link.probability == pytest.approx(turned.probability)
        assert link.evidence == pytest.approx(turned.evidence)
    both_ways = [scored[pair[1].id, pair[0].id] for pair in pairs[:9]]
    assert [k.probability for k in both_ways] == [
        scored[pair[0].id, pair[1].id].probability for pair in pairs[:9]
    ]


def test_within_one_list_a_confirmed_link_counts_on_either_side(
    one_list: Engine,
) -> None:
    rows = {r.id: r for r in copies(20, seed=36)}
    pairs = [(rows["a4"], rows["b4"])]
    for known in ([("a4", "z")], [("z", "a4")]):
        (link,) = one_list.score_pairs(pairs, rows.values(), confirmed=known)
        assert (link.evidence[CONFIRMED[0]], link.evidence[CONFIRMED[1]]) == (1, 0)
    (own,) = one_list.score_pairs(pairs, rows.values(), confirmed=[("b4", "a4")])
    assert (own.evidence[CONFIRMED[0]], own.evidence[CONFIRMED[1]]) == (0, 0)


def test_an_engine_is_given_as_many_lists_as_it_was_fitted_on(
    engine: Engine, one_list: Engine
) -> None:
    left, _ = catalogue(3, seed=7)
    with pytest.raises(ValueError, match="fitted on two lists"):
        list(engine.link(left))
    with pytest.raises(ValueError, match="fitted on one list"):
        list(one_list.link(left, left))
    with pytest.raises(
        ValueError, match=r"'L0' is used by more than one row of the list"
    ):
        list(one_list.link([*left, left[0]]))
    with pytest.raises(ValueError, match="'L0' is paired with itself"):
        one_list.score_pairs([(left[0], left[0])])
    with pytest.raises(ValueError, match="'L0' names two different rows of the list"):
        one_list.score_pairs(
            [(left[0], left[1]), (left[2], Row("L0", {"name": "other"}))]
        )
    assert list(one_list.link(left[:1])) == list(one_list.link([])) == []


def test_a_schema_says_whether_there_is_one_list(
    one_list: Engine, tmp_path: Path
) -> None:
    assert one_list.schema.one_list
    pairs, labels = within(copies(40, seed=31), seed=31)
    given = Engine.fit(pairs, labels, schema=one_list.schema, **QUICK)
    assert given.schema == one_list.schema
    path = tmp_path / "engine.json"
    one_list.save(path)
    rows = copies(20, seed=37)
    assert list(Engine.load(path).link(rows)) == list(one_list.link(rows))
    path.write_text(json.dumps({**json.loads(path.read_text()), "one_list": "no"}))
    with pytest.raises(UnusableModel, match="neither true nor false"):
        Engine.load(path)


def test_without_rivals_each_pair_is_judged_alone(alone: Engine) -> None:
    left, right = catalogue(5, seed=11)
    pairs = [(a, b) for a in left for b in right]
    assert not set(alone.model.names) & set(RIVALRY)
    together = [k.probability for k in alone.score_pairs(pairs, right)]
    # The background is all there is to learn word rarity from, so every row must be in it.
    shuffled = [k.probability for k in alone.score_pairs(pairs[::-1], right)][::-1]
    assert together == shuffled
    assert alone.policy.unsure_from <= alone.policy.match_at


def test_a_model_of_general_evidence_runs_on_a_schema_it_never_saw(
    alone: Engine,
) -> None:
    assert alone.model.names == GENERAL
    left, right = catalogue(20, seed=12)
    left = [Row(r.id, {"item": r.fields["name"], "colour": "?"}) for r in left]
    right = [Row(r.id, {"label": r.fields["title"], "colour": "?"}) for r in right]
    schema = Schema(
        (Field("item", "label", Role.TITLE), Field("colour", "colour", Role.TEXT))
    )
    links = Engine(schema, alone.model, alone.policy).link(left, right)
    matches = [k for k in links if k.decision is Decision.MATCH]
    assert len(matches) > 5
    assert all(k.left[1:] == k.right[1:] for k in matches)


def test_a_schema_can_be_given_or_guessed(engine: Engine) -> None:
    assert {(f.left, f.right): f.role for f in engine.schema.fields} == {
        ("name", "title"): Role.TITLE,
        ("price", "cost"): Role.MONEY,
    }
    pairs, labels = labelled(40, seed=1)
    given = Engine.fit(pairs, labels, schema=engine.schema, rounds=5, leaves=4, seeds=1)
    assert given.schema == engine.schema


def test_a_saved_engine_gives_the_same_links(engine: Engine, tmp_path: Path) -> None:
    left, right = catalogue(30, seed=10)
    engine.save(tmp_path / "engine.json")
    loaded = Engine.load(tmp_path / "engine.json")
    assert (loaded.schema, loaded.policy) == (engine.schema, engine.policy)
    assert list(loaded.link(left, right)) == list(engine.link(left, right))


def test_a_saved_second_look_reads_the_same(reading: Engine, tmp_path: Path) -> None:
    path = tmp_path / "engine.json"
    reading.save(path)
    loaded = Engine.load(path)
    assert loaded.second == reading.second
    assert loaded.second is not None
    assert loaded.second.question == "product"
    left, right = vague(30, seed=10)
    assert list(loaded.link(left, right, reader=Oracle())) == list(
        reading.link(left, right, reader=Oracle())
    )
    document = json.loads(path.read_text())
    for damage in ({"weights": [1.0]}, {"band": 3}, {"policy": None}):
        damaged = {**document, "second": {**document["second"], **damage}}
        path.write_text(json.dumps(damaged))
        with pytest.raises(UnusableModel, match="not a whole engine"):
            Engine.load(path)


def _files(engine: Engine, path: Path) -> Iterator[tuple[object, str]]:
    engine.save(path)
    whole = json.loads(path.read_text())
    yield {**whole, "schema": "joinless/engine@9"}, "engine@1"
    yield {k: v for k, v in whole.items() if k != "policy"}, "not a whole engine"
    yield {**whole, "policy": {"match_at": 0, "unsure_from": 1}}, "not a whole engine"
    yield [], "not a whole engine"
    yield {**whole, "model": {**whole["model"], "schema": "x"}}, "tree-model@1"
    yield {**whole, "model": {**whole["model"], "names": ["?"]}}, "does not produce"


def test_a_file_this_version_cannot_run_is_refused(
    engine: Engine, tmp_path: Path
) -> None:
    path = tmp_path / "engine.json"
    for document, message in _files(engine, path):
        path.write_text(json.dumps(document))
        with pytest.raises(UnusableModel, match=message):
            Engine.load(path)
    path.write_text("not json")
    with pytest.raises(UnusableModel, match="not a whole engine"):
        Engine.load(path)


def test_running_an_engine_never_loads_lightgbm(engine: Engine, tmp_path: Path) -> None:
    engine.save(tmp_path / "engine.json")
    script = """
import sys
from pathlib import Path
from joinless.engine.pipeline import Engine
from joinless.engine.types import Row
row = Row("a", {"name": "kettle", "price": "1"}), Row("b", {"title": "kettle", "cost": "1"})
Engine.load(Path(sys.argv[1])).score_pairs([row])
sys.exit("lightgbm" in sys.modules)
"""
    done = subprocess.run(
        [sys.executable, "-c", script, tmp_path / "engine.json"], check=False
    )
    assert done.returncode == 0
