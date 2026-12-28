# SPDX-License-Identifier: MIT
"""A fitted model runs without LightGBM, and gives exactly what LightGBM gives."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import lightgbm
import numpy as np
import pytest

from joinless.engine.fit import trees_from
from joinless.engine.model import Calibration, Tree, TreeModel, UnusableModel

FLAT = Calibration([0.0, 1.0], [0.0, 1.0])


def small() -> TreeModel:
    # size <= 1 ? (0.2, missing goes here) : (rarity <= 5 ? 0.9 : 0.4)
    tree = Tree(
        feature=[0, 1],
        threshold=[1.0, 5.0],
        nan_left=[True, False],
        left=[~0, ~1],
        right=[1, ~2],
        value=[0.2, 0.9, 0.4],
    )
    return TreeModel(["size", "rarity"], [tree], FLAT)


@pytest.mark.parametrize(
    ("row", "value"),
    [
        ([1.0, 9.0], 0.2),
        ([1.1, 5.0], 0.9),
        ([2.0, 5.1], 0.4),
        ([np.nan, 0.0], 0.2),
        ([2.0, np.nan], 0.4),
    ],
)
def test_each_row_lands_on_its_leaf(row: list[float], value: float) -> None:
    assert small().raw(np.array([row])) == [value]


def test_a_tree_that_never_split_is_a_constant() -> None:
    stump = Tree([], [], [], [], [], [0.25])
    assert (
        TreeModel(["a"], [stump, stump], FLAT, scale=0.5).raw(np.zeros((3, 1))).tolist()
        == [0.25] * 3
    )


@pytest.mark.parametrize("leaves", [2, 31, 64])
@pytest.mark.parametrize("missing", [0.0, 0.3])
def test_scores_equal_lightgbms_own(leaves: int, missing: float) -> None:
    rng = np.random.default_rng(leaves)
    seen = rng.normal(size=(3000, 8)).astype(np.float32)
    seen[:, ::2] = np.round(seen[:, ::2] * 2)  # ties and exact hits on thresholds
    seen[rng.random(seen.shape) < missing] = np.nan
    labels = np.nansum(seen[:, :3], axis=1) + rng.normal(size=3000) > 0
    settings = {
        "num_leaves": leaves,
        "objective": "binary",
        "verbose": -1,
        "num_threads": 1,
    }
    booster = lightgbm.train(settings, lightgbm.Dataset(seen, labels.astype(int)), 40)
    model = TreeModel(
        [str(i) for i in range(8)], trees_from(booster.model_to_string()), FLAT
    )

    # More rows than one pass takes, and missing values even where training had none.
    unseen = rng.normal(size=(5000, 8)).astype(np.float32)
    unseen[:, ::2] = np.round(unseen[:, ::2] * 2)
    unseen[rng.random(unseen.shape) < 0.2] = np.nan
    expected = booster.predict(unseen, raw_score=True)
    np.testing.assert_allclose(model.raw(unseen), expected, rtol=0, atol=1e-9)


def test_probability_is_the_calibrated_score() -> None:
    model = TreeModel(
        ["a"], [Tree([], [], [], [], [], [2.0])], Calibration([1, 3], [0.2, 0.6])
    )
    assert model.probability(np.zeros((1, 1))) == pytest.approx([0.4])


def test_evidence_of_another_shape_is_refused() -> None:
    with pytest.raises(ValueError, match="2 columns"):
        small().raw(np.zeros((1, 3)))
    with pytest.raises(ValueError, match="2 columns"):
        small().raw(np.zeros(2))


def test_a_saved_model_answers_the_same(tmp_path: Path) -> None:
    small().save(tmp_path / "model.json")
    loaded = TreeModel.load(tmp_path / "model.json")
    rows = np.array([[0.0, 1.0], [3.0, np.nan]])
    assert loaded.names == ("size", "rarity")
    assert loaded.probability(rows).tolist() == small().probability(rows).tolist()


@pytest.mark.parametrize("schema", [None, "joinless/tree-model@2"])
def test_a_model_of_an_unknown_version_is_refused(
    tmp_path: Path, schema: object
) -> None:
    document = {**small().to_json(), "schema": schema}
    (tmp_path / "model.json").write_text(json.dumps(document))
    with pytest.raises(UnusableModel, match="tree-model@1"):
        TreeModel.load(tmp_path / "model.json")


def test_a_file_that_is_no_model_at_all_is_refused(tmp_path: Path) -> None:
    (tmp_path / "model.json").write_text("[]")
    with pytest.raises(UnusableModel, match="found None"):
        TreeModel.load(tmp_path / "model.json")


def damaged() -> list[dict[str, Any]]:
    whole = small().to_json()
    tree = whole["trees"][0]
    return [
        {k: v for k, v in whole.items() if k != "calibration"},
        {**whole, "trees": [{"feature": []}]},
        {**whole, "trees": [{**tree, "value": [0.1]}]},
    ]


@pytest.mark.parametrize("document", damaged())
def test_a_damaged_model_is_refused(document: dict[str, Any]) -> None:
    with pytest.raises(UnusableModel, match="damaged"):
        TreeModel.from_json(document)
