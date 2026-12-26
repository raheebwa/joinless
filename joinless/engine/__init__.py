# SPDX-License-Identifier: MIT
"""The record-matching engine (ADR-0018): many fields, any size of list, three answers.

>>> schema = Schema.infer(left, right)          # doctest: +SKIP
>>> matcher = Matcher(schema).fit(left, right, train_pairs, valid_pairs)  # doctest: +SKIP
>>> matcher.link(left, right, one_to_one=True)  # doctest: +SKIP

This subpackage needs the ``engine`` extra (numpy, scipy, scikit-learn). Nothing outside
it imports it, so ``import joinless`` stays as light as before.
"""

from __future__ import annotations

from joinless.engine.blocking import blocking_recall
from joinless.engine.matcher import Matcher, ScoredPair
from joinless.engine.schema import FieldSpec, Schema
from joinless.engine.thresholds import Decision

__all__ = [
    "Decision",
    "FieldSpec",
    "Matcher",
    "Schema",
    "ScoredPair",
    "blocking_recall",
]
