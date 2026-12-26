# SPDX-License-Identifier: MIT
"""Known entities: what the training labels say about records the matcher meets again.

Labelled matches join records into **known entities** (connected components of the
match pairs); a labelled non-match between two entities says they differ. A pair to
score is then compared with that memory in two ways.

**By resemblance** (``known__same_top`` ... ``known__soft``). Each record of the pair
is compared, by character n-gram TF-IDF cosine over its identity fields (``name`` and
``code`` kinds; every string field if there are none), with the labelled records, and
keeps the best similarity it reaches for each known entity among its ``_SCAN`` most
similar labelled records. Two records that each resemble the same known entity are probably the same
product, even though neither was ever labelled: this is how a catalogue of known
products is used. The pair's own two records are never their own neighbours.

- ``same_top``: both records' closest entity is the same one;
- ``joint``: the best, over entities, of the smaller of the two similarities;
- ``best_left`` / ``best_right``: each record's similarity to its closest entity;
- ``cross_min`` / ``cross_max``: how well each record fits the other's closest entity;
- ``apart_top``: the two closest entities are known to differ;
- ``soft``: agreement of the two records' soft votes over entities.

**Directly** (``known__linked`` ... ``known__known_non_match``), when a record of the
pair was itself labelled: both in one entity; each record's entity holding another
record (it is already linked); both linked, to different entities; and their entities
known to differ. Records never labelled carry zeros here.

A record is identified by its side, its id and its content, so a different record that
happens to reuse an id is not mistaken for a labelled one; a right record with the same
id and content as a left record is the same record (a table matched against itself).

**Training pairs never see their own label.** :meth:`KnownEntities.cross_fitted`
describes each training pair with a memory built from the other folds only. Records
scored later may or may not have been labelled, so the direct evidence of a random
``dropout`` share of training pairs is hidden, and the classifier learns both regimes.
"""

from __future__ import annotations

import math
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from joinless.engine.schema import STRING_KINDS, FieldSpec, Schema
from joinless.engine.text import is_missing, normalize

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]
Node = tuple[str, str, int]

_IDENTITY_KINDS = frozenset({"name", "code"})
_SCAN = 60
_SOFT = 20.0
_CELL_BUDGET = 20_000_000

RESEMBLANCE = (
    "same_top",
    "joint",
    "best_left",
    "best_right",
    "cross_min",
    "cross_max",
    "apart_top",
    "soft",
)
DIRECT = (
    "linked",
    "left_linked",
    "right_linked",
    "linked_elsewhere",
    "known_non_match",
)


@dataclass
class Side:
    """One table, as the memory sees it: a node and an identity vector per record."""

    nodes: list[Node]
    vectors: sp.csr_matrix


@dataclass
class Memory:
    """Known entities built from labelled pairs."""

    members: list[Node]
    vectors: sp.csr_matrix
    entity: dict[Node, Node]
    size: dict[Node, int]
    apart: set[frozenset[Node]]


class _Entities:
    def __init__(self) -> None:
        self.parent: dict[Node, Node] = {}

    def find(self, node: Node) -> Node:
        self.parent.setdefault(node, node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            self.parent[node], node = root, self.parent[node]
        return root

    def join(self, a: Node, b: Node) -> None:
        self.parent[self.find(a)] = self.find(b)


def _content(record: Record, keys: Sequence[str]) -> int:
    values = "\x1f".join(
        "" if is_missing(record.get(k)) else str(record.get(k)) for k in keys
    )
    return zlib.crc32(values.encode())


def identity_fields(schema: Schema) -> list[FieldSpec]:
    """The fields that say which entity a record is: names and codes, else all text."""
    identity = [f for f in schema.fields if f.kind in _IDENTITY_KINDS]
    return identity or [f for f in schema.fields if f.kind in STRING_KINDS]


def record_nodes(
    schema: Schema, left: Sequence[Record], right: Sequence[Record]
) -> tuple[list[Node], list[Node]]:
    """Each record as a node: its side, its id and its content.

    A right record with the id and content of a left record is that record (a table
    matched against itself); any other right record is a record of its own.
    """
    content = {}
    out: list[list[Node]] = []
    for side, records in (("left", left), ("right", right)):
        keys = [f.left if side == "left" else f.right for f in schema.fields]
        nodes: list[Node] = []
        for record in records:
            node: Node = ("left", str(record.get("id")), _content(record, keys))
            if side == "left":
                content[node[1]] = node[2]
            elif content.get(node[1]) != node[2]:
                node = ("right", node[1], node[2])
            nodes.append(node)
        out.append(nodes)
    return out[0], out[1]


class KnownEntities:
    """Features of a pair from what labelled pairs say about its records."""

    names = tuple(f"known__{n}" for n in RESEMBLANCE + DIRECT)

    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self.identity = identity_fields(schema)
        self.vectorizer: TfidfVectorizer | None = None

    def _texts(self, records: Sequence[Record], side: str) -> list[str]:
        keys = [f.left if side == "left" else f.right for f in self.identity]
        return [
            normalize(" ".join(str(r[k]) for k in keys if not is_missing(r.get(k))))
            for r in records
        ]

    def fit(self, left: Sequence[Record], right: Sequence[Record]) -> KnownEntities:
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            dtype=np.float32,
        ).fit([*self._texts(left, "left"), *self._texts(right, "right"), "-"])
        return self

    def sides(
        self, left: Sequence[Record], right: Sequence[Record]
    ) -> tuple[Side, Side]:
        """Both tables as the memory sees them."""
        assert self.vectorizer is not None, "fit() first"
        nodes = record_nodes(self.schema, left, right)
        a, b = (
            Side(n, self.vectorizer.transform(self._texts(records, side)).tocsr())
            for n, records, side in zip(nodes, (left, right), ("left", "right"))
        )
        return a, b

    def remember(self, a: Side, b: Side, li: Array, ri: Array, labels: Array) -> Memory:
        """The known entities that the labelled pairs ``(a[li], b[ri], labels)`` form."""
        entities = _Entities()
        vector_of: dict[Node, tuple[Side, int]] = {}
        pairs = list(zip(li.tolist(), ri.tolist(), labels.tolist(), strict=True))
        for i, j, label in pairs:
            x, y = a.nodes[i], b.nodes[j]
            vector_of.setdefault(x, (a, i))
            vector_of.setdefault(y, (b, j))
            entities.find(x)
            entities.find(y)
            if label:
                entities.join(x, y)
        members = list(vector_of)
        entity = {m: entities.find(m) for m in members}
        size: dict[Node, int] = {}
        for root in entity.values():
            size[root] = size.get(root, 0) + 1
        apart = {
            frozenset((entity[a.nodes[i]], entity[b.nodes[j]]))
            for i, j, label in pairs
            if not label
        }
        rows = [side.vectors[k] for side, k in vector_of.values()]
        vectors = (
            sp.vstack(rows).tocsr()
            if rows
            else sp.csr_matrix((0, a.vectors.shape[1]), dtype=np.float32)
        )
        return Memory(members, vectors, entity, size, apart)

    def _neighbours(
        self, memory: Memory, side: Side, rows: Array
    ) -> dict[int, list[tuple[float, Node]]]:
        """The ``_SCAN`` most similar labelled records of each record in ``rows``."""
        out: dict[int, list[tuple[float, Node]]] = {}
        wanted = np.unique(rows)
        if not len(memory.members):
            return {int(r): [] for r in wanted}
        step = max(1, _CELL_BUDGET // len(memory.members))
        member_t = memory.vectors.T.tocsr()
        for start in range(0, len(wanted), step):
            chunk = wanted[start : start + step]
            product = (side.vectors[chunk] @ member_t).tocsr()
            for k, row in enumerate(chunk.tolist()):
                lo, hi = product.indptr[k], product.indptr[k + 1]
                values, cols = product.data[lo:hi], product.indices[lo:hi]
                order = np.argsort(-values, kind="stable")[:_SCAN]
                out[row] = [
                    (float(values[t]), memory.members[cols[t]])
                    for t in order
                    if values[t] > 0
                ]
        return out

    def compute(self, memory: Memory, a: Side, b: Side, li: Array, ri: Array) -> Array:
        """One row of :attr:`names` per pair ``(a[li[k]], b[ri[k]])``."""
        near_a = self._neighbours(memory, a, li)
        near_b = self._neighbours(memory, b, ri)
        out = np.zeros((len(li), len(self.names)))
        for k, (i, j) in enumerate(zip(li.tolist(), ri.tolist(), strict=True)):
            x, y = a.nodes[i], b.nodes[j]
            out[k] = self._resemblance(memory, near_a[i], near_b[j], {x, y}) + (
                self._direct(memory, x, y)
            )
        return out

    def _closest(
        self, memory: Memory, near: list[tuple[float, Node]], skip: set[Node]
    ) -> dict[Node, float]:
        best: dict[Node, float] = {}
        for similarity, member in near:
            if member in skip:
                continue
            best.setdefault(memory.entity[member], similarity)
        return best

    def _resemblance(
        self,
        memory: Memory,
        near_x: list[tuple[float, Node]],
        near_y: list[tuple[float, Node]],
        skip: set[Node],
    ) -> list[float]:
        bx, by = (
            self._closest(memory, near_x, skip),
            self._closest(memory, near_y, skip),
        )
        # Dicts keep insertion order, and neighbours arrive most similar first.
        tx, ty = next(iter(bx), None), next(iter(by), None)
        sx = bx[tx] if tx is not None else 0.0
        sy = by[ty] if ty is not None else 0.0
        joint = max((min(v, by[e]) for e, v in bx.items() if e in by), default=0.0)
        x_in_y = bx.get(ty, 0.0) if ty is not None else 0.0
        y_in_x = by.get(tx, 0.0) if tx is not None else 0.0
        votes_x = {e: math.exp(_SOFT * v) for e, v in bx.items()}
        votes_y = {e: math.exp(_SOFT * v) for e, v in by.items()}
        agreement = sum(v * votes_y[e] for e, v in votes_x.items() if e in votes_y)
        total = sum(votes_x.values()) * sum(votes_y.values())
        apart = (
            tx is not None and ty is not None and frozenset((tx, ty)) in memory.apart
        )
        return [
            float(tx is not None and tx == ty),
            joint,
            sx,
            sy,
            min(x_in_y, y_in_x),
            max(x_in_y, y_in_x),
            float(apart),
            agreement / total if total else 0.0,
        ]

    def _direct(self, memory: Memory, x: Node, y: Node) -> list[float]:
        ex, ey = memory.entity.get(x), memory.entity.get(y)
        linked_x = ex is not None and memory.size[ex] > 1
        linked_y = ey is not None and memory.size[ey] > 1
        return [
            float(ex is not None and ex == ey),
            float(linked_x),
            float(linked_y),
            float(linked_x and linked_y and ex != ey),
            float(
                ex is not None
                and ey is not None
                and frozenset((ex, ey)) in memory.apart
            ),
        ]

    def cross_fitted(
        self,
        a: Side,
        b: Side,
        li: Array,
        ri: Array,
        labels: Array,
        *,
        folds: int = 5,
        dropout: float = 0.5,
        seed: int = 0,
    ) -> Array:
        """Features of the labelled pairs themselves, each from the other folds only."""
        if folds < 2:
            raise ValueError("cross-fitting needs at least two folds")
        rng = np.random.default_rng(seed)
        fold = rng.permutation(len(li)) % folds
        out = np.zeros((len(li), len(self.names)))
        for f in range(folds):
            held, rest = fold == f, fold != f
            memory = self.remember(a, b, li[rest], ri[rest], labels[rest])
            out[held] = self.compute(memory, a, b, li[held], ri[held])
        hidden = rng.random(len(li)) < dropout
        out[hidden, len(RESEMBLANCE) :] = 0.0
        return out
