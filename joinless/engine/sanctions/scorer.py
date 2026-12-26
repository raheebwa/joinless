# SPDX-License-Identifier: MIT
"""The fitted name scorer: how likely a name comparison is to be the same name.

A small gradient-boosted tree ensemble over the evidence of a
:class:`~joinless.engine.sanctions.names.Comparison` (the alignment score, how much
of each name was aligned, the weakest aligned pair, the heaviest token left out,
token counts, acronyms ...) and the listed entry's kind. It was fitted by
``scripts/fit_sanctions_model.py`` with scikit-learn on the **development half** of
the synthetic alias evaluation of the OFAC SDN list (held-out list aliases against
made-up hard negatives; :mod:`joinless.engine.sanctions.evaluation`), and is stored
as plain numbers in :mod:`joinless.engine.sanctions._fitted`. Nothing is fitted or
downloaded at run time, and no language model is involved.

Each tree is a tuple of nodes ``(feature, threshold, left, right)``; a node whose
feature is ``-1`` is a leaf, with its value in place of the threshold. A value below
the threshold goes left. The ensemble's raw score is ``base`` plus every tree's
leaf, and the probability is its logistic. In ``_fitted`` each tree is written as
one line of text, nodes separated by ``|`` and fields by spaces, so the file stays
one line per tree; :func:`parse_tree` reads it back exactly.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from types import CodeType

from joinless.engine.sanctions import _fitted
from joinless.engine.sanctions.names import Comparison

Node = tuple[int, float, int, int]

FEATURES: tuple[str, ...] = (
    *Comparison.FEATURES,
    "listed_person",
    "listed_organization",
)


def _expression(tree: tuple[Node, ...], index: int) -> str:
    feature, value, left, right = tree[index]
    if feature < 0:
        return repr(value)
    return (
        f"({_expression(tree, left)} if x[{feature}] < {value!r} "
        f"else {_expression(tree, right)})"
    )


@dataclass(frozen=True)
class TreeModel:
    """A gradient-boosted tree ensemble for binary classification."""

    features: tuple[str, ...]
    base: float
    trees: tuple[tuple[Node, ...], ...]
    _code: CodeType = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        # The trees as one Python expression, compiled once: several times faster
        # than walking the node tuples, and exactly the same arithmetic (see walk).
        terms = [repr(self.base), *(_expression(tree, 0) for tree in self.trees)]
        code = compile(" + ".join(terms), "<sanctions-scorer>", "eval")
        object.__setattr__(self, "_code", code)

    def raw(self, x: Sequence[float]) -> float:
        """The log-odds of the positive class for one feature vector."""
        if len(x) != len(self.features):
            raise ValueError(f"expected {len(self.features)} features, got {len(x)}")
        return float(eval(self._code, {}, {"x": x}))

    def walk(self, x: Sequence[float]) -> float:
        """:meth:`raw` computed by walking each tree's nodes, for checking it."""
        total = self.base
        for tree in self.trees:
            node = tree[0]
            while node[0] >= 0:
                node = tree[node[2] if x[node[0]] < node[1] else node[3]]
            total += node[1]
        return total

    def probability(self, x: Sequence[float]) -> float:
        """The probability of the positive class for one feature vector."""
        return 1.0 / (1.0 + math.exp(-self.raw(x)))


def parse_tree(text: str) -> tuple[Node, ...]:
    """A tree from its ``_fitted`` text form (see the module docstring)."""
    nodes = []
    for part in text.split("|"):
        feature, threshold, left, right = part.split()
        nodes.append((int(feature), float(threshold), int(left), int(right)))
    return tuple(nodes)


def pair_features(comparison: Comparison, listed_kind: str | None) -> tuple[float, ...]:
    """The model's input for one comparison against a listed name of ``listed_kind``."""
    return (
        *comparison.features(),
        float(listed_kind == "person"),
        float(listed_kind == "organization"),
    )


MODEL = TreeModel(
    features=_fitted.FEATURES,
    base=_fitted.BASE,
    trees=tuple(parse_tree(t) for t in _fitted.TREES),
)
