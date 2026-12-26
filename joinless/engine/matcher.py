# SPDX-License-Identifier: MIT
"""The matcher: fit on labelled pairs, then score pairs or link whole tables.

``fit`` learns a gradient-boosted classifier over the pair features of
:mod:`joinless.engine.features` on the training pairs, calibrates its scores with
isotonic regression on the validation pairs, and fits the three-answer thresholds of
:mod:`joinless.engine.thresholds` on the same calibrated validation scores. Test pairs
are never seen.

Two blocks of features read what the training labels say about the records of a
pair: ``known_entities``, resemblance to labelled records and direct links
(:mod:`joinless.engine.memory`), and ``entity_classifier``, which known entity each
record is (:mod:`joinless.engine.entities`). Both describe training pairs without
their own labels. Each is on, off, or (``None``, the default) chosen: a classifier is
fitted for every allowed combination, and the one that ranks the validation pairs best
(average precision) is kept; :attr:`Matcher.selection` records the scores.

``link`` runs blocking (:mod:`joinless.engine.blocking`), scores every candidate, and
optionally keeps one link per record (:mod:`joinless.engine.assign`). It returns every
candidate not answered ``non-match`` by the thresholds; a pair that loses a one-to-one
conflict is returned as ``non-match`` with the reason.

``save`` writes one file with :mod:`pickle`, because the fitted scikit-learn objects
have no other stable format. Loading a pickle runs code chosen by whoever wrote the
file: load only files you made or trust.
"""

from __future__ import annotations

import itertools
import os
import pickle
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score

from joinless.engine import assign
from joinless.engine.entities import EntityClassifier, EntitySide
from joinless.engine.features import FeatureSpace, Prepared
from joinless.engine.memory import KnownEntities, Memory, Side
from joinless.engine.schema import Schema
from joinless.engine.thresholds import Decision, Thresholds

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]

_FORMAT = "joinless.engine.Matcher/1"
_PAIR_CHUNK = 50_000


@dataclass(frozen=True, slots=True)
class _Sides:
    """Both tables as the label-memory blocks in use see them."""

    memory: tuple[Side, Side] | None
    classes: tuple[EntitySide, EntitySide] | None


@dataclass(frozen=True, slots=True)
class ScoredPair:
    left_id: Hashable
    right_id: Hashable
    probability: float
    decision: Decision
    forced_label: bool
    reason: str


class _Table:
    """Records indexed by ``str(id)``, so ``1`` and ``"1"`` name the same record."""

    def __init__(self, records: Sequence[Record], side: str) -> None:
        self.records = records
        self.ids: list[Hashable] = []
        self.rows: dict[str, int] = {}
        for record in records:
            if "id" not in record:
                raise ValueError(f"every {side} record needs an 'id' field")
            key = str(record["id"])
            if key in self.rows:
                raise ValueError(f"duplicate {side} id {record['id']!r}")
            self.rows[key] = len(self.ids)
            self.ids.append(record["id"])  # type: ignore[arg-type]

    def row(self, record_id: object, side: str) -> int:
        try:
            return self.rows[str(record_id)]
        except KeyError:
            raise ValueError(f"unknown {side} id {record_id!r}") from None


class Matcher:
    """A fitted record matcher for one :class:`Schema`."""

    def __init__(
        self,
        schema: Schema,
        *,
        target_precision: float = 0.98,
        max_iter: int = 300,
        learning_rate: float = 0.08,
        max_leaf_nodes: int = 31,
        min_samples_leaf: int = 10,
        l2_regularization: float = 1.0,
        top_k: int = 10,
        max_assignment_size: int = 1_000_000,
        known_entities: bool | None = None,
        entity_classifier: bool | None = None,
        random_state: int = 0,
    ) -> None:
        self.schema = schema
        self.target_precision = target_precision
        self.classifier_params = {
            "max_iter": max_iter,
            "learning_rate": learning_rate,
            "max_leaf_nodes": max_leaf_nodes,
            "min_samples_leaf": min_samples_leaf,
            "l2_regularization": l2_regularization,
            # Early stopping (scikit-learn's default above 10,000 pairs) would hold
            # out a random tenth of the training pairs: less to learn from, and a
            # fit that changes with the seed.
            "early_stopping": False,
            "random_state": random_state,
        }
        self.top_k = top_k
        self.max_assignment_size = max_assignment_size
        self.known_entities = known_entities
        self.entity_classifier = entity_classifier
        self.random_state = random_state
        self.entities: KnownEntities | None = None
        self.memory: Memory | None = None
        self.classes: EntityClassifier | None = None
        self.selection: dict[str, float] | None = None
        self.features: FeatureSpace | None = None
        self.classifier: HistGradientBoostingClassifier | None = None
        self.calibrator: IsotonicRegression | None = None
        self._thresholds: Thresholds | None = None

    # -- fitting -----------------------------------------------------------------

    def fit(
        self,
        left: Sequence[Record],
        right: Sequence[Record],
        train_pairs: Iterable[Sequence[object]],
        valid_pairs: Iterable[Sequence[object]],
    ) -> Matcher:
        """Learn from labelled ``(left_id, right_id, label)`` pairs; returns ``self``."""
        lt, rt = _Table(left, "left"), _Table(right, "right")
        train, valid = list(train_pairs), list(valid_pairs)
        for name, pairs in (("train_pairs", train), ("valid_pairs", valid)):
            labels = {bool(p[2]) for p in pairs}
            if labels != {True, False}:
                raise ValueError(f"{name} must contain both matches and non-matches")
        features = FeatureSpace(self.schema).fit(left, right)
        pl, pr = features.prepare(left, "left"), features.prepare(right, "right")
        x_train, y_train = self._design(features, lt, rt, pl, pr, train)
        x_valid, y_valid = self._design(features, lt, rt, pl, pr, valid)
        (tl, tr), (vl, vr) = (self._rows(lt, rt, pairs) for pairs in (train, valid))
        # Each block of label-memory features: (name, train columns, valid columns).
        blocks: list[tuple[str, Array, Array]] = []
        entities = memory = None
        if self.known_entities is not False:
            entities = KnownEntities(self.schema).fit(left, right)
            sa, sb = entities.sides(left, right)
            memory = entities.remember(sa, sb, tl, tr, y_train)
            blocks.append(
                (
                    "memory",
                    entities.cross_fitted(
                        sa, sb, tl, tr, y_train, seed=self.random_state
                    ),
                    entities.compute(memory, sa, sb, vl, vr),
                )
            )
        classifier = None
        if self.entity_classifier is not False:
            classifier = EntityClassifier(self.schema, seed=self.random_state).fit(
                left, right, tl, tr, y_train
            )
            if classifier.usable:
                ea, eb = classifier.sides(left, right)
                blocks.append(
                    (
                        "classifier",
                        classifier.compute(ea, eb, tl, tr),
                        classifier.compute(ea, eb, vl, vr),
                    )
                )
        fixed = {"memory": self.known_entities, "classifier": self.entity_classifier}
        options = [
            chosen
            for chosen in itertools.product((False, True), repeat=len(blocks))
            if all(
                fixed[name] is None or fixed[name] == on
                for (name, _, _), on in zip(blocks, chosen, strict=True)
            )
        ]
        fits = []
        for chosen in options:
            kept = [b for b, on in zip(blocks, chosen, strict=True) if on]
            model = HistGradientBoostingClassifier(**self.classifier_params)
            model.fit(np.column_stack([x_train, *(b[1] for b in kept)]), y_train)
            raw = model.predict_proba(np.column_stack([x_valid, *(b[2] for b in kept)]))
            label = "+".join(b[0] for b in kept) or "none"
            ap = float(average_precision_score(y_valid, raw[:, 1]))
            fits.append((ap, label, model, raw[:, 1]))
        # Label memory helps where records or entities recur between labelled and
        # scored pairs, and is noise where they do not: keep the combination that
        # ranks the validation pairs best (the first, without memory, on ties).
        self.selection = (
            {label: ap for ap, label, _, _ in fits} if len(fits) > 1 else None
        )
        best = max(range(len(fits)), key=lambda k: (fits[k][0], -k))
        _, label, model, raw = fits[best]
        used = set(label.split("+"))
        self.entities, self.memory = (
            (entities, memory) if "memory" in used else (None, None)
        )
        self.classes = classifier if "classifier" in used else None
        calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        calibrator.fit(raw, y_valid)
        self._thresholds = Thresholds.fit(
            calibrator.predict(raw), y_valid, target_precision=self.target_precision
        )
        self.features, self.classifier, self.calibrator = (
            features,
            model,
            calibrator,
        )
        return self

    @staticmethod
    def _rows(
        lt: _Table, rt: _Table, pairs: list[Sequence[object]]
    ) -> tuple[Array, Array]:
        li = np.array([lt.row(p[0], "left") for p in pairs], dtype=np.int64)
        ri = np.array([rt.row(p[1], "right") for p in pairs], dtype=np.int64)
        return li, ri

    @property
    def uses_known_entities(self) -> bool:
        """Whether the fitted matcher consults what its training labels said."""
        return self.memory is not None

    @property
    def uses_entity_classifier(self) -> bool:
        """Whether the fitted matcher asks which known entity each record is."""
        return self.classes is not None

    def _design(
        self,
        features: FeatureSpace,
        lt: _Table,
        rt: _Table,
        pl: Prepared,
        pr: Prepared,
        pairs: list[Sequence[object]],
    ) -> tuple[Array, Array]:
        li, ri = self._rows(lt, rt, pairs)
        return features.compute(pl, pr, li, ri), np.array(
            [int(bool(p[2])) for p in pairs]
        )

    @property
    def thresholds(self) -> Thresholds:
        return self._fitted()[3]

    def _fitted(
        self,
    ) -> tuple[
        FeatureSpace, HistGradientBoostingClassifier, IsotonicRegression, Thresholds
    ]:
        if (
            self.features is None
            or self.classifier is None
            or self.calibrator is None
            or self._thresholds is None
        ):
            raise RuntimeError("the matcher must be fitted first: call fit()")
        return self.features, self.classifier, self.calibrator, self._thresholds

    # -- scoring -----------------------------------------------------------------

    def _sides(self, left: Sequence[Record], right: Sequence[Record]) -> _Sides:
        return _Sides(
            None if self.entities is None else self.entities.sides(left, right),
            None if self.classes is None else self.classes.sides(left, right),
        )

    def _probabilities(
        self,
        a: Prepared,
        b: Prepared,
        li: Array,
        ri: Array,
        sides: _Sides,
    ) -> Array:
        features, classifier, calibrator, _ = self._fitted()
        out = np.zeros(len(li))
        for start in range(0, len(li), _PAIR_CHUNK):
            stop = start + _PAIR_CHUNK
            rows = li[start:stop], ri[start:stop]
            parts = [features.compute(a, b, *rows)]
            if sides.memory is not None:
                assert self.entities is not None and self.memory is not None
                parts.append(self.entities.compute(self.memory, *sides.memory, *rows))
            if sides.classes is not None:
                assert self.classes is not None
                parts.append(self.classes.compute(*sides.classes, *rows))
            x = np.column_stack(parts)
            out[start:stop] = calibrator.predict(classifier.predict_proba(x)[:, 1])
        return out

    def _scored(self, left_id: Hashable, right_id: Hashable, p: float) -> ScoredPair:
        thresholds = self._fitted()[3]
        decision, reason = thresholds.decide(p)
        return ScoredPair(
            left_id, right_id, p, decision, p >= thresholds.forced, reason
        )

    def score_pairs(
        self,
        left: Sequence[Record],
        right: Sequence[Record],
        pairs: Iterable[Sequence[object]],
    ) -> list[ScoredPair]:
        """A :class:`ScoredPair` for each ``(left_id, right_id, ...)``, in input order."""
        features = self._fitted()[0]
        lt, rt = _Table(left, "left"), _Table(right, "right")
        wanted = list(pairs)
        if not wanted:
            return []
        li = np.array([lt.row(p[0], "left") for p in wanted], dtype=np.int64)
        ri = np.array([rt.row(p[1], "right") for p in wanted], dtype=np.int64)
        # Whole tables, not only the records the pairs mention: a pair is judged
        # against each record's best alternative, so its score must not depend on
        # which other pairs were asked about.
        a, b = features.prepare(left, "left"), features.prepare(right, "right")
        probabilities = self._probabilities(a, b, li, ri, self._sides(left, right))
        return [
            self._scored(p[0], p[1], float(prob))  # type: ignore[arg-type]
            for p, prob in zip(wanted, probabilities, strict=True)
        ]

    # -- linking -----------------------------------------------------------------

    def _candidates(self, a: Prepared, b: Prepared) -> tuple[Array, Array]:
        return self._fitted()[0].neighbourhood(a, b, top_k=self.top_k)

    def candidates(
        self, left: Sequence[Record], right: Sequence[Record]
    ) -> list[tuple[Hashable, Hashable]]:
        """The candidate pairs blocking proposes, as ``(left_id, right_id)``."""
        features = self._fitted()[0]
        lt, rt = _Table(left, "left"), _Table(right, "right")
        a, b = features.prepare(left, "left"), features.prepare(right, "right")
        li, ri = self._candidates(a, b)
        return [
            (lt.ids[i], rt.ids[j])
            for i, j in zip(li.tolist(), ri.tolist(), strict=True)
        ]

    def link(
        self,
        left: Sequence[Record],
        right: Sequence[Record],
        *,
        one_to_one: bool = True,
    ) -> list[ScoredPair]:
        """Blocking, scoring, and (by default) one link per record; best first."""
        features, _, _, thresholds = self._fitted()
        lt, rt = _Table(left, "left"), _Table(right, "right")
        if not left or not right:
            return []
        a, b = features.prepare(left, "left"), features.prepare(right, "right")
        li, ri = self._candidates(a, b)
        probabilities = self._probabilities(a, b, li, ri, self._sides(left, right))
        answered = probabilities >= thresholds.low
        li, ri, probabilities = li[answered], ri[answered], probabilities[answered]
        keep = (
            assign.one_to_one(li, ri, probabilities, self.max_assignment_size)
            if one_to_one
            else np.ones(len(li), dtype=bool)
        )
        out = []
        for k in np.argsort(-probabilities, kind="stable"):
            p = float(probabilities[k])
            scored = self._scored(lt.ids[li[k]], rt.ids[ri[k]], p)
            if not keep[k]:
                scored = ScoredPair(
                    scored.left_id,
                    scored.right_id,
                    p,
                    Decision.NON_MATCH,
                    False,
                    "one-to-one: another pair with a higher total probability kept "
                    "one of these records",
                )
            out.append(scored)
        return out

    # -- persistence ---------------------------------------------------------------

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write the fitted matcher to one file (a pickle: see the module docstring)."""
        self._fitted()
        with open(path, "wb") as handle:
            pickle.dump({"format": _FORMAT, "matcher": self}, handle)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Matcher:
        """Read a file written by :meth:`save`. Only load files you trust."""
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        if not isinstance(payload, dict) or payload.get("format") != _FORMAT:
            raise ValueError(f"{os.fspath(path)!r} is not a saved joinless matcher")
        matcher = payload["matcher"]
        assert isinstance(matcher, cls)
        return matcher
