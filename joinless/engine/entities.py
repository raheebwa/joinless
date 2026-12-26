# SPDX-License-Identifier: MIT
"""Which known entity a record is: a linear classifier over the training entities.

Labelled matches join records into known entities (as in
:mod:`joinless.engine.memory`). Where entities have several labelled records each,
as in a product catalogue where every product is listed by many shops, a
discriminative classifier learns what tells each entity from the others: one linear
support-vector machine per entity (one-vs-rest), over character 2-5-grams and word
1-2-grams of the record's identity fields (``name`` and ``code`` kinds, else every
string field), read through :func:`~joinless.engine.lexicon.canonical` so that
another language's units and product words meet their English form, and over a
third view of whole words that carry a number (:func:`attribute_tokens`). Each view
is normalised on its own, so a listing's capacities, speeds and model numbers weigh
as much together as all its other words: siblings are told apart by those.

This is the difference with resemblance to the nearest labelled records: a sibling
product that reads almost the same ("DDR4 3200" against "DDR4 3600") is close to the
wrong entity's records, but the classifier learns that the speed is what separates
the two entities, because both are in its training set.

Two records are then compared through their decision values over the entities
(``entity__*``):

- ``same``: the probability that both are the same entity, under a softmax of the
  decision values (temperature ``temperature``);
- ``same_top``: their best-scoring entities are the same one;
- ``top_min`` / ``top_max``: how sure each record is of its best entity;
- ``cross_min`` / ``cross_max``: each record's decision value for the other's best
  entity, and ``gap_min`` / ``gap_max``: how far that is below its own best;
- ``margin_min`` / ``margin_max``: each record's best against its second best;
- ``overlap``: the largest probability both records give one entity;
- ``profile``: the correlation of the two records' decision values over all entities;
- ``rank_min`` / ``rank_max``: ``log(1 + n)`` with ``n`` the number of entities each
  record ranks above the other record's best.

**A labelled record never vouches for itself.** Its decision values come from a
model fitted on the other folds of the labelled records (folds are dealt round-robin
within each entity, so every entity stays learnable), and that holds whenever the
record is met again, in training pairs or later. Every other record meets the model
fitted on all labelled records.

Only entities with at least ``min_members`` labelled records are classes, at most the
``max_entities`` largest. With fewer than two such entities the classifier is not
:attr:`~EntityClassifier.usable`, and the matcher leaves it out: lists whose labels
are mostly one pair per entity are served by the memory alone.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from joinless.engine.lexicon import canonical
from joinless.engine.memory import Node, identity_fields, record_nodes
from joinless.engine.schema import Schema
from joinless.engine.text import is_missing

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]

_CHUNK = 20_000
_DIGIT = re.compile(r"\d")
_LETTER = re.compile(r"[^\W\d_]")
_PART = re.compile(r"[^\W\d_]+|\d+(?:[.,]\d+)?")
_FEATURES = (
    "same",
    "same_top",
    "top_min",
    "top_max",
    "cross_min",
    "cross_max",
    "gap_min",
    "gap_max",
    "margin_min",
    "margin_max",
    "overlap",
    "profile",
    "rank_min",
    "rank_max",
)


@dataclass
class EntitySide:
    """One table as the classifier sees it: a node and a feature row per record."""

    nodes: list[Node]
    rows: sp.csr_matrix


def _decide(model: LinearSVC, rows: sp.csr_matrix) -> Array:
    """Decision values, one column per entity, also when there are only two."""
    values = np.asarray(model.decision_function(rows), dtype=np.float32)
    return np.column_stack([-values, values]) if values.ndim == 1 else values


def attribute_tokens(text: str) -> list[str]:
    """The words of ``text`` that carry a number, whole, and as they are also written.

    ``64gb``, ``eap115`` and ``3600mhz`` are kept as single tokens, so that ``64gb``
    and ``128gb`` are two different words rather than strings sharing most of their
    character n-grams. A word mixing letters and digits also gives its parts
    (``eap115``: ``115``), and two neighbouring words give their join when it mixes
    letters and digits (``64 gb``: ``64gb``, ``eap 115``: ``eap115``), so that a
    model number or a quantity written apart on one listing meets the listing that
    writes it together.
    """
    words = text.split()
    out = [w for w in words if _DIGIT.search(w)]
    for word in words:
        parts = _PART.findall(word)
        if len(parts) > 1:
            out += [p for p in parts if _DIGIT.search(p)]
    for a, b in itertools.pairwise(words):
        joined = a + b
        if _DIGIT.search(joined) and _LETTER.search(joined):
            out.append(joined)
    return out


class _Components:
    def __init__(self) -> None:
        self.parent: dict[Node, Node] = {}

    def find(self, node: Node) -> Node:
        self.parent.setdefault(node, node)
        while self.parent[node] != node:
            self.parent[node] = self.parent[self.parent[node]]
            node = self.parent[node]
        return node


class EntityClassifier:
    """Pair features from a classifier of records into known entities."""

    names = tuple(f"entity__{n}" for n in _FEATURES)

    def __init__(
        self,
        schema: Schema,
        *,
        regularization: float = 3.0,
        folds: int = 10,
        min_members: int = 3,
        max_entities: int = 1_000,
        max_features: int = 50_000,
        temperature: float = 20.0,
        seed: int = 0,
    ) -> None:
        if folds < 2:
            raise ValueError("out-of-fold decisions need at least two folds")
        if min_members < 2:
            raise ValueError("min_members must be at least 2 to learn out of fold")
        self.schema = schema
        self.identity = identity_fields(schema)
        self.regularization = regularization
        self.folds = folds
        self.min_members = min_members
        self.max_entities = max_entities
        self.max_features = max_features
        self.temperature = temperature
        self.seed = seed
        self.entities: list[Node] = []
        self.word: TfidfVectorizer | None = None
        self.char: TfidfVectorizer | None = None
        self.attributes: TfidfVectorizer | None = None
        self.model: LinearSVC | None = None
        self.out_of_fold: dict[Node, Array] = {}

    @property
    def usable(self) -> bool:
        """Whether there were at least two entities to tell apart."""
        return self.model is not None

    def _texts(self, records: Sequence[Record], side: str) -> list[str]:
        keys = [f.left if side == "left" else f.right for f in self.identity]
        return [
            canonical(" ".join(str(r[k]) for k in keys if not is_missing(r.get(k))))
            for r in records
        ]

    def _rows(self, texts: list[str]) -> sp.csr_matrix:
        assert self.word is not None and self.char is not None
        views = [self.char.transform(texts), self.word.transform(texts)]
        if self.attributes is not None:
            views.append(self.attributes.transform(texts))
        return sp.hstack(views).tocsr()

    def fit(
        self,
        left: Sequence[Record],
        right: Sequence[Record],
        li: Array,
        ri: Array,
        labels: Array,
    ) -> EntityClassifier:
        """Learn the entities that the labelled pairs ``(left[li], right[ri])`` form."""
        nodes_l, nodes_r = record_nodes(self.schema, left, right)
        components = _Components()
        texts: dict[Node, tuple[str, int]] = {}
        for i, j, label in zip(li.tolist(), ri.tolist(), labels.tolist(), strict=True):
            x, y = nodes_l[i], nodes_r[j]
            texts.setdefault(x, ("left", i))
            texts.setdefault(y, ("right", j))
            if label:
                components.parent[components.find(x)] = components.find(y)
            components.find(x)
            components.find(y)
        members: dict[Node, list[Node]] = {}
        for node in texts:
            members.setdefault(components.find(node), []).append(node)
        learnable = sorted(
            (m for m in members.values() if len(m) >= self.min_members),
            key=lambda m: (-len(m), min(m)),
        )[: self.max_entities]
        self.entities = [min(m) for m in learnable]
        self.model, self.out_of_fold = None, {}
        if len(learnable) < 2:
            return self
        rng = np.random.default_rng(self.seed)
        training: list[Node] = []
        target: list[int] = []
        fold: list[int] = []
        for k, group in enumerate(learnable):
            start = int(rng.integers(self.folds))
            for n, node in enumerate(sorted(group)):
                training.append(node)
                target.append(k)
                fold.append((start + n) % self.folds)
        tables = {"left": left, "right": right}
        corpus = [
            self._texts([tables[texts[n][0]][texts[n][1]]], texts[n][0])[0]
            for n in training
        ]
        # Vocabularies come from the training records alone: an n-gram no training
        # record has would get no weight anyway, and every column costs one weight
        # per entity.
        self.char = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            sublinear_tf=True,
            max_features=self.max_features,
            dtype=np.float32,
        ).fit(corpus)
        self.word = TfidfVectorizer(
            token_pattern=r"(?u)\b\w+\b",
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=self.max_features,
            dtype=np.float32,
        ).fit(corpus)
        self.attributes = (
            TfidfVectorizer(
                analyzer=attribute_tokens,
                # A capacity that many products share ("16gb") still tells this
                # product from its sibling ("32gb"), so it is not discounted.
                use_idf=False,
                sublinear_tf=True,
                max_features=self.max_features,
                dtype=np.float32,
            ).fit(corpus)
            if any(attribute_tokens(text) for text in corpus)
            else None
        )
        x = self._rows(corpus)
        y, f = np.array(target), np.array(fold)
        for k in np.unique(f).tolist():
            held = f == k
            model = self._model().fit(x[~held], y[~held])
            for node, row in zip(
                (n for n, h in zip(training, held, strict=True) if h),
                _decide(model, x[held]),
                strict=True,
            ):
                self.out_of_fold[node] = row
        self.model = self._model().fit(x, y)
        self.model.coef_ = self.model.coef_.astype(np.float32)
        return self

    def _model(self) -> LinearSVC:
        # liblinear visits the samples in a random order: seeded, a fit is the
        # same on every run.
        return LinearSVC(C=self.regularization, random_state=self.seed)

    def sides(
        self, left: Sequence[Record], right: Sequence[Record]
    ) -> tuple[EntitySide, EntitySide]:
        """Both tables as the classifier sees them."""
        if not self.usable:
            raise RuntimeError("the classifier is not usable: too few known entities")
        nodes_l, nodes_r = record_nodes(self.schema, left, right)
        return (
            EntitySide(nodes_l, self._rows(self._texts(left, "left"))),
            EntitySide(nodes_r, self._rows(self._texts(right, "right"))),
        )

    def _decisions(self, side: EntitySide, rows: Array) -> Array:
        assert self.model is not None
        out = _decide(self.model, side.rows[rows])
        for k, row in enumerate(rows.tolist()):
            known = self.out_of_fold.get(side.nodes[row])
            if known is not None:
                out[k] = known
        return out

    def compute(self, a: EntitySide, b: EntitySide, li: Array, ri: Array) -> Array:
        """One row of :attr:`names` per pair ``(a[li[k]], b[ri[k]])``."""
        out = np.zeros((len(li), len(self.names)))
        for start in range(0, len(li), _CHUNK):
            stop = start + _CHUNK
            out[start:stop] = self._pairs(
                self._decisions(a, li[start:stop]), self._decisions(b, ri[start:stop])
            )
        return out

    def _pairs(self, da: Array, db: Array) -> Array:
        n = np.arange(len(da))
        ta, tb = da.argmax(axis=1), db.argmax(axis=1)
        top_a, top_b = da[n, ta], db[n, tb]
        cross_a, cross_b = da[n, tb], db[n, ta]
        second_a = np.partition(da, -2, axis=1)[:, -2]
        second_b = np.partition(db, -2, axis=1)[:, -2]
        pa = np.exp(self.temperature * (da - top_a[:, None]))
        pb = np.exp(self.temperature * (db - top_b[:, None]))
        pa /= pa.sum(axis=1, keepdims=True)
        pb /= pb.sum(axis=1, keepdims=True)
        ca, cb = (
            da - da.mean(axis=1, keepdims=True),
            db - db.mean(axis=1, keepdims=True),
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            profile = (ca * cb).sum(axis=1) / np.sqrt(
                (ca * ca).sum(axis=1) * (cb * cb).sum(axis=1)
            )
        rank_a = np.log1p((da > cross_a[:, None]).sum(axis=1))
        rank_b = np.log1p((db > cross_b[:, None]).sum(axis=1))
        columns = [
            (pa * pb).sum(axis=1),
            ta == tb,
            np.minimum(top_a, top_b),
            np.maximum(top_a, top_b),
            np.minimum(cross_a, cross_b),
            np.maximum(cross_a, cross_b),
            np.minimum(top_a - cross_a, top_b - cross_b),
            np.maximum(top_a - cross_a, top_b - cross_b),
            np.minimum(top_a - second_a, top_b - second_b),
            np.maximum(top_a - second_a, top_b - second_b),
            np.minimum(pa, pb).max(axis=1),
            np.nan_to_num(profile),
            np.minimum(rank_a, rank_b),
            np.maximum(rank_a, rank_b),
        ]
        return np.column_stack([np.asarray(c, dtype=np.float64) for c in columns])
