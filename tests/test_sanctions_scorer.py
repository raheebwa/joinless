# SPDX-License-Identifier: MIT
"""The fitted name scorer: a small tree ensemble read from source, no runtime fit."""

from __future__ import annotations

import math

import pytest

from joinless.engine.sanctions.names import Comparison, compare, name_tokens
from joinless.engine.sanctions.scorer import (
    FEATURES,
    MODEL,
    TreeModel,
    pair_features,
    parse_tree,
)

# A stump on feature 0: below 0.5 it adds -2, otherwise +2, to a base of 0.
STUMP = TreeModel(
    features=("a", "b"),
    base=0.0,
    trees=(((0, 0.5, 1, 2), (-1, -2.0, 0, 0), (-1, 2.0, 0, 0)),),
)


def test_a_tree_sends_a_value_below_its_threshold_left() -> None:
    assert STUMP.raw((0.2, 9.0)) == pytest.approx(-2.0)
    assert STUMP.raw((0.5, 9.0)) == pytest.approx(2.0)


def test_the_probability_is_the_logistic_of_base_plus_leaves() -> None:
    two = TreeModel(("a", "b"), 0.5, STUMP.trees * 2)
    assert two.probability((0.9, 0.0)) == pytest.approx(1 / (1 + math.exp(-4.5)))


def test_a_feature_vector_of_the_wrong_length_is_refused() -> None:
    with pytest.raises(ValueError, match="2 features"):
        STUMP.raw((1.0,))


def test_pair_features_follow_the_published_feature_names() -> None:
    c = compare(name_tokens("Omar Faradi"), name_tokens("Omar Rashid Faradi"))
    x = pair_features(c, "person")
    assert len(x) == len(FEATURES)
    assert dict(zip(FEATURES, x, strict=True))["listed_person"] == 1.0
    assert (
        dict(zip(FEATURES, pair_features(c, None), strict=True))["listed_person"] == 0
    )


def test_the_shipped_model_reads_the_features_it_was_fitted_on() -> None:
    assert MODEL.features == FEATURES
    assert MODEL.trees


def _p(a: str, b: str, kind: str = "person") -> float:
    c: Comparison = compare(name_tokens(a, kind), name_tokens(b, kind))
    return MODEL.probability(pair_features(c, kind))


def test_the_shipped_model_ranks_respellings_above_different_names() -> None:
    assert _p("Tareq Omar Veloni", "Tarek Omar Velloni") > _p(
        "Tarek Omar Osterhagen", "Tarek Omar Velloni"
    )
    assert _p("Brigitta Kravtsov", "Tarek Velloni") < 0.1


def test_a_tree_reads_back_exactly_from_its_text_form() -> None:
    assert parse_tree("0 0.5 1 2|-1 -2.0 0 0|-1 2.0 0 0") == STUMP.trees[0]


def test_the_compiled_ensemble_scores_exactly_as_the_trees_walked_one_by_one() -> None:
    deep = TreeModel(
        ("a", "b"),
        0.25,
        (
            (
                (0, 0.5, 1, 2),
                (1, 3.0, 3, 4),
                (-1, 1.5, 0, 0),
                (-1, -1.0, 0, 0),
                (-1, 0.75, 0, 0),
            ),
            ((1, -2.0, 1, 2), (-1, 0.1, 0, 0), (-1, -0.2, 0, 0)),
        ),
    )
    for x in ((0.0, 0.0), (0.0, 5.0), (0.7, -3.0), (0.5, 3.0)):
        assert deep.raw(x) == pytest.approx(deep.walk(x), abs=0.0)
