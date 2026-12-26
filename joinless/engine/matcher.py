# SPDX-License-Identifier: MIT
"""The matcher: fit on labelled pairs, then score pairs or link whole tables.

``fit`` learns a gradient-boosted classifier over the pair features of
:mod:`joinless.engine.features` on the training pairs, calibrates its scores on the
validation pairs with isotonic regression whose every step rests on at least
``min_calibration_points`` pairs (:mod:`joinless.engine.calibration`), and fits the
three-answer thresholds of :mod:`joinless.engine.thresholds` on calibrated validation
scores. Those are cross-fitted (``calibration_folds``): each validation pair is
calibrated by a map fitted on the other folds, so the thresholds stand on the
probabilities pairs get when unseen, not on a map that has memorised them. Test pairs
are never seen.

With ``known_entities`` (by default, when it ranks the validation pairs better) the
classifier also reads what the training labels say about the records of a pair
(:mod:`joinless.engine.memory`): training pairs are described cross-fitted, validation
and later pairs against the memory of every training pair.

**Short lists.** A pair is judged against each record's best alternative in its lists
(:mod:`joinless.engine.features`), and a margin means something different in a
catalogue of thousands than in a list of five, where the absence of a sibling says
little. So the matcher holds two classifiers. The whole-table one is fitted as above,
on pairs met in their whole tables. The short-list one is fitted on the same pairs met
in their whole tables, again inside short lists cut from them (``short_lists`` rows
per training pair, ``short_list_sizes`` records a side) and once more alone, and it
reads how many alternatives and records each list held; it is calibrated, with its own
thresholds, on validation pairs met in short lists and alone. Tables of which the
smaller holds fewer than half the records of the smaller training table
(``full_context``) are scored by the short-list classifier; larger ones as whole
tables. ``short_lists=0`` keeps only the whole-table classifier.

``link`` runs blocking (:mod:`joinless.engine.blocking`), scores every candidate, and
optionally keeps one link per record (:mod:`joinless.engine.assign`). It returns every
candidate not answered ``non-match`` by the thresholds; a pair that loses a one-to-one
conflict is returned as ``non-match`` with the reason.

``save`` writes one file with :mod:`pickle`, because the fitted scikit-learn objects
have no other stable format. Loading a pickle runs code chosen by whoever wrote the
file: load only files you made or trust.
"""

from __future__ import annotations

import os
import pickle
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from joinless.engine import assign
from joinless.engine.calibration import Calibrator
from joinless.engine.features import FeatureSpace, Prepared
from joinless.engine.memory import KnownEntities, Memory, Side
from joinless.engine.schema import Schema
from joinless.engine.thresholds import Decision, Thresholds

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]

_FORMAT = "joinless.engine.Matcher/2"
_PAIR_CHUNK = 50_000
_SIZE_COLUMNS = ("all__context_alternatives", "all__context_records")


@dataclass(frozen=True, slots=True)
class ScoredPair:
    left_id: Hashable
    right_id: Hashable
    probability: float
    decision: Decision
    forced_label: bool
    reason: str


@dataclass(frozen=True, slots=True)
class _Regime:
    """A classifier with the calibration and thresholds fitted for it."""

    classifier: HistGradientBoostingClassifier
    calibrator: Any
    thresholds: Thresholds
    columns: Array | None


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
        short_lists: float = 1.0,
        short_list_sizes: tuple[int, int] = (2, 2000),
        min_calibration_points: int = 10,
        calibration_folds: int = 5,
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
            "random_state": random_state,
        }
        self.top_k = top_k
        self.max_assignment_size = max_assignment_size
        self.known_entities = known_entities
        if short_lists < 0:
            raise ValueError("short_lists must not be negative")
        self.short_lists = short_lists
        self.short_list_sizes = short_list_sizes
        self.min_calibration_points = min_calibration_points
        self.calibration_folds = calibration_folds
        self.random_state = random_state
        self.entities: KnownEntities | None = None
        self.memory: Memory | None = None
        self.selection: tuple[float, float] | None = None
        self.features: FeatureSpace | None = None
        self.classifier: HistGradientBoostingClassifier | None = None
        self.calibrator: Calibrator | None = None
        self.short: _Regime | None = None
        self.full_context = 0
        self.columns: Array | None = None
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
        # The whole-table classifier never meets a thin context, so it is not given
        # the columns that describe one.
        self.columns = np.array(
            [k for k, n in enumerate(features.names) if not n.startswith(_SIZE_COLUMNS)]
        )
        x_whole, x_whole_valid = x_train[:, self.columns], x_valid[:, self.columns]
        classifier = HistGradientBoostingClassifier(**self.classifier_params)
        classifier.fit(x_whole, y_train)
        raw = classifier.predict_proba(x_whole_valid)[:, 1]
        self.entities, self.memory, self.selection = None, None, None
        known_train = known_valid = None
        if self.known_entities is not False:
            entities = KnownEntities(self.schema).fit(left, right)
            sa, sb = entities.sides(left, right)
            memory = entities.remember(sa, sb, tl, tr, y_train)
            known = entities.cross_fitted(
                sa, sb, tl, tr, y_train, seed=self.random_state
            )
            known_v = entities.compute(memory, sa, sb, vl, vr)
            remembering = HistGradientBoostingClassifier(**self.classifier_params)
            remembering.fit(np.column_stack([x_whole, known]), y_train)
            recalled = remembering.predict_proba(
                np.column_stack([x_whole_valid, known_v])
            )[:, 1]
            if self.known_entities is None:
                # Memory helps where records recur between labelled and scored pairs,
                # and is noise where they do not: keep it only if it ranks the
                # validation pairs better.
                self.selection = (
                    float(average_precision_score(y_valid, recalled)),
                    float(average_precision_score(y_valid, raw)),
                )
            if self.selection is None or self.selection[0] > self.selection[1]:
                classifier, raw = remembering, recalled
                self.entities, self.memory = entities, memory
                known_train, known_valid = known, known_v
        calibrator, self._thresholds = self._calibrate(raw, y_valid)
        self.features, self.classifier, self.calibrator = (
            features,
            classifier,
            calibrator,
        )
        self.short, self.full_context = None, 0
        if self.short_lists > 0:
            self.short = self._fit_short(
                features,
                pl,
                pr,
                (tl, tr, x_train, y_train, known_train),
                (vl, vr, x_valid, y_valid, known_valid),
            )
            # Lists at least half the size of the ones learned from are matched as
            # those were; anything smaller is matched as a short list.
            self.full_context = min(len(left), len(right)) // 2
        return self

    def _fit_short(
        self,
        features: FeatureSpace,
        pl: Prepared,
        pr: Prepared,
        train: tuple[Array, Array, Array, Array, Array | None],
        valid: tuple[Array, Array, Array, Array, Array | None],
    ) -> _Regime:
        """The classifier, calibration and thresholds for pairs met in short lists.

        Trained on every training pair as met in its whole tables and again in short
        lists cut from them, so that a margin over few alternatives is not read as
        certainty, and once more each pair alone, as if its lists held only its two
        records. Calibrated, with its own thresholds, on validation pairs met in
        short lists and alone.
        """
        tl, tr, x_train, y_train, known_train = train
        vl, vr, x_valid, y_valid, known_valid = valid
        x_short, of_short = self._short_lists(features, pl, pr, tl, tr, 0)
        every = np.arange(len(tl))
        rows = np.concatenate([every, of_short, every])
        x_fit = np.vstack([x_train, x_short, features.alone(x_train)])
        x_check, of_check = self._short_lists(features, pl, pr, vl, vr, 1)
        x_check = np.vstack([x_check, features.alone(x_valid)])
        of_check = np.concatenate([of_check, np.arange(len(vl))])
        if known_train is not None and known_valid is not None:
            # A pair's memory does not depend on the other records of its lists.
            x_fit = np.column_stack([x_fit, known_train[rows]])
            x_check = np.column_stack([x_check, known_valid[of_check]])
        classifier = HistGradientBoostingClassifier(**self.classifier_params)
        classifier.fit(x_fit, y_train[rows])
        raw = classifier.predict_proba(x_check)[:, 1]
        calibrator, thresholds = self._calibrate(raw, y_valid[of_check])
        return _Regime(classifier, calibrator, thresholds, None)

    def _calibrate(self, raw: Array, labels: Array) -> tuple[Calibrator, Thresholds]:
        """A calibration of ``raw`` on ``labels``, and thresholds fitted out of fold.

        Calibrated in-sample, nearly separable validation pairs look perfectly
        separated and all three thresholds can land on one step. Each pair is instead
        calibrated by a map fitted on the other folds, the probability it would have
        got had it not been seen, and the thresholds are fitted on those.
        """
        calibrator = Calibrator(self.min_calibration_points).fit(raw, labels)
        folds = min(self.calibration_folds, int(labels.sum()), int((1 - labels).sum()))
        honest = calibrator.predict(raw)
        if folds >= 2:
            split = StratifiedKFold(folds, shuffle=True, random_state=self.random_state)
            for fit, held in split.split(raw, labels):
                fold = Calibrator(self.min_calibration_points).fit(
                    raw[fit], labels[fit]
                )
                honest[held] = fold.predict(raw[held])
        thresholds = Thresholds.fit(
            honest, labels, target_precision=self.target_precision
        )
        return calibrator, thresholds

    @staticmethod
    def _rows(
        lt: _Table, rt: _Table, pairs: list[Sequence[object]]
    ) -> tuple[Array, Array]:
        li = np.array([lt.row(p[0], "left") for p in pairs], dtype=np.int64)
        ri = np.array([rt.row(p[1], "right") for p in pairs], dtype=np.int64)
        return li, ri

    def _short_lists(
        self,
        features: FeatureSpace,
        pl: Prepared,
        pr: Prepared,
        tl: Array,
        tr: Array,
        stream: int,
    ) -> tuple[Array, Array]:
        """Labelled pairs described inside short lists cut from the whole tables.

        Each list is drawn around one training pair: its two records, some of the
        records blocking proposes next to them (a sibling, often without its own
        match) and some at random, ``short_list_sizes`` records a side, log-uniform.
        Every training pair whose two records both landed in the list is described
        there. About ``short_lists`` rows are made per training pair. Returns the rows
        and, for each, the index of its training pair.
        """
        wanted = max(1, round(self.short_lists * len(tl)))
        rng = np.random.default_rng([self.random_state, stream])
        nl, nr = len(pl.ids), len(pr.ids)
        cl, cr = features.neighbourhood(pl, pr, top_k=self.top_k)
        near_right = np.split(
            cr[np.argsort(cl, kind="stable")],
            np.cumsum(np.bincount(cl, minlength=nl))[:-1],
        )
        near_left = np.split(
            cl[np.argsort(cr, kind="stable")],
            np.cumsum(np.bincount(cr, minlength=nr))[:-1],
        )
        by_left: dict[int, list[int]] = {}
        for k, i in enumerate(tl.tolist()):
            by_left.setdefault(i, []).append(k)
        lo, hi = self.short_list_sizes
        blocks: list[Array] = []
        owners: list[Array] = []
        made = 0
        while made < wanted:
            seed = int(rng.integers(len(tl)))
            i, j = int(tl[seed]), int(tr[seed])
            tops = np.minimum([nl, nr], hi)
            sizes = np.exp(rng.uniform(np.log(lo), np.log(tops + 1))).astype(int)
            near = rng.uniform()
            lefts = self._draw(rng, i, near_left[j], nl, int(sizes[0]), near)
            rights = self._draw(rng, j, near_right[i], nr, int(sizes[1]), near)
            where = {r: k for k, r in enumerate(rights.tolist())}
            pairs = [
                (a, where[int(tr[k])], k)
                for a, row in enumerate(lefts.tolist())
                for k in by_left.get(row, [])
                if int(tr[k]) in where
            ]
            li, ri, ks = (np.array(column, dtype=np.int64) for column in zip(*pairs))
            blocks.append(features.compute(pl.subset(lefts), pr.subset(rights), li, ri))
            owners.append(ks)
            made += len(ks)
        return np.vstack(blocks), np.concatenate(owners)

    @staticmethod
    def _draw(
        rng: np.random.Generator, own: int, near: Array, n: int, size: int, share: float
    ) -> Array:
        """``own``, then up to ``share`` of the list from ``near``, the rest at random."""
        size = min(size, n)
        chosen = {own}
        pool = near[near != own]
        take = min(len(pool), round(share * (size - 1)))
        chosen.update(rng.choice(pool, take, replace=False).tolist())
        while len(chosen) < size:
            chosen.add(int(rng.integers(n)))
        out = np.array(sorted(chosen), dtype=np.int64)
        rng.shuffle(out)
        return out

    @property
    def uses_known_entities(self) -> bool:
        """Whether the fitted matcher consults what its training labels said."""
        return self.memory is not None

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
    ) -> tuple[FeatureSpace, HistGradientBoostingClassifier, Calibrator, Thresholds]:
        if (
            self.features is None
            or self.classifier is None
            or self.calibrator is None
            or self._thresholds is None
        ):
            raise RuntimeError("the matcher must be fitted first: call fit()")
        return self.features, self.classifier, self.calibrator, self._thresholds

    # -- scoring -----------------------------------------------------------------

    def _sides(
        self, left: Sequence[Record], right: Sequence[Record]
    ) -> tuple[Side, Side] | None:
        return None if self.entities is None else self.entities.sides(left, right)

    def _probabilities(
        self,
        a: Prepared,
        b: Prepared,
        li: Array,
        ri: Array,
        sides: tuple[Side, Side] | None,
    ) -> Array:
        features = self._fitted()[0]
        regime = self._regime(a, b)
        classifier, calibrator = regime.classifier, regime.calibrator
        columns = regime.columns
        out = np.zeros(len(li))
        for start in range(0, len(li), _PAIR_CHUNK):
            stop = start + _PAIR_CHUNK
            x = features.compute(a, b, li[start:stop], ri[start:stop])
            if columns is not None:
                x = x[:, columns]
            if sides is not None:
                assert self.entities is not None and self.memory is not None
                known = self.entities.compute(
                    self.memory, *sides, li[start:stop], ri[start:stop]
                )
                x = np.column_stack([x, known])
            out[start:stop] = calibrator.predict(classifier.predict_proba(x)[:, 1])
        return out

    def _regime(self, a: Prepared, b: Prepared) -> _Regime:
        """How pairs between these two tables are scored: as short lists, or not."""
        _, classifier, calibrator, thresholds = self._fitted()
        if self.short is not None and min(len(a.ids), len(b.ids)) < self.full_context:
            return self.short
        return _Regime(classifier, calibrator, thresholds, self.columns)

    @staticmethod
    def _scored(
        thresholds: Thresholds, left_id: Hashable, right_id: Hashable, p: float
    ) -> ScoredPair:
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
        thresholds = self._regime(a, b).thresholds
        return [
            self._scored(thresholds, p[0], p[1], float(prob))  # type: ignore[arg-type]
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
        features = self._fitted()[0]
        lt, rt = _Table(left, "left"), _Table(right, "right")
        if not left or not right:
            return []
        a, b = features.prepare(left, "left"), features.prepare(right, "right")
        li, ri = self._candidates(a, b)
        probabilities = self._probabilities(a, b, li, ri, self._sides(left, right))
        thresholds = self._regime(a, b).thresholds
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
            scored = self._scored(thresholds, lt.ids[li[k]], rt.ids[ri[k]], p)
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
