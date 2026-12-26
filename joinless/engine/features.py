# SPDX-License-Identifier: MIT
"""Pair features: how alike two records are, field by field and as a whole.

Work is split the way ADR-0009 splits it for names: everything that depends on one
record alone (normal forms, TF-IDF rows, token, code and number sets) is computed once
per record by :meth:`FeatureSpace.prepare`, and :meth:`FeatureSpace.compute` only
combines two prepared tables over arrays of row indices, mostly as sparse row-wise
products.

Per field, by kind (``·`` marks a feature every kind has):

- ``·`` ``missing_left``, ``missing_right``: explicit indicators. Every similarity is
  NaN when either side is missing, which the gradient-boosted classifier routes on its
  own, so a missing value is evidence and never an error.
- ``exact``: equality of normal forms (all string kinds; numbers and dates too).
- ``jw``: Jaro-Winkler (name, code, categorical).
- ``token_set``: token-set ratio (name, text).
- ``token_jaccard``: Jaccard over word sets (name, text).
- ``tfidf_word`` / ``tfidf_char``: TF-IDF cosine over words and over character
  3-5-grams (2-4-grams of the separator-free value for codes), fitted on the union of
  both tables (name, text; char also code).
- ``idf_jaccard`` / ``idf_containment``: shared words weighted by inverse document
  frequency, over the union and over the smaller side, a BM25-like overlap (name, text).
- ``idf_unmatched_min`` / ``_max``: the share of each side's IDF weight that the other
  side lacks, and ``idf_unmatched_top_min`` / ``_max``: the IDF of the rarest word found
  on one side only, the smaller and the larger of the two sides (name, text). A rare
  word on one side only ("pro", "2010", "bundle") is how variants differ.
- ``contains``: one separator-free code contains the other (code).
- ``code_*`` and ``num_*``: model numbers and quantities found in the value (see
  :mod:`joinless.engine.text`): shared count, Jaccard, conflict (both sides have some,
  none shared), all equal, how many sides have none, and how many each side has that
  the other lacks, the smaller and the larger count (``*_unmatched_min`` / ``_max``;
  also over words as ``token_unmatched_*``) (name, text, code).
- ``code_best``: the closest two model numbers come (normalised edit similarity, 1 when
  one is shared); ``code_near_miss``: the same over the numbers each side has and the
  other lacks, so ``AB-1234`` against ``AB-1235`` scores high; ``code_digit_conflict``:
  two such numbers of the same shape that differ only in their digits (name, text,
  code). Unknown when a side has no model number.
- ``qty_units_shared``, ``qty_agree``, ``qty_conflict``: of the units both sides state
  a quantity in (``8GB``, ``46in``, ``7.2 MP``), how many, on how many they share a
  value and on how many they share none (name, text, code). Unlike ``num_*`` this
  ignores bare numbers, so a price that differs is no conflict and a capacity that
  differs is one, whatever the columns.
- ``rel_diff`` (number): ``|a - b| / max(|a|, |b|)``.
- ``days`` and ``same_year`` (date).

Across fields, the same text comparisons run once more over all string fields joined
(``all_*``), which is where a model number written in the title on one side and in the
description on the other is caught.

**Found in the other record.** ``found_in_other_min`` / ``_max`` (name, code,
categorical): whether each side's value, spaces and dots removed, occurs inside the
other record's string fields joined the same way, the smaller and the larger of the two
directions. A model number or brand kept in its own field on one side is often only
written in the title on the other ("AB-123" against "Varokin AB 123 camera kit").
Unknown for a side whose value is missing or shorter than two characters; long text
fields are not looked for.

**Context.** ``all__context_{char,word}_{left,right,min,max}``: the pair's TF-IDF
cosine over the joined text minus the best cosine either record reaches with any
*other* record of the opposite table, among the candidates blocking proposes for it. A
pair that is not the best either record can do is rarely a match, however alike it
reads; this is what tells a listing from its near-identical sibling. A record with no
other candidate has no alternative, and its margin is unknown (NaN), not the pair's
whole similarity: in a list of five records, the absence of a sibling says little.
``min`` and ``max`` are over the sides whose margin is known. Context depends on
the whole of both tables, so tables are always prepared whole. A record found in both
tables under the same id with the same content is one record, not its own alternative.

``all__context_alternatives_{min,max}``: how many other candidates the pair's two
records had, the fewer and the more, and ``all__context_records_{min,max}``: how many
records the smaller and the larger list held. A margin over many alternatives in a
whole catalogue is strong evidence and a margin over none is no evidence; these let the
classifier tell the two apart. :meth:`FeatureSpace.alone` re-reads rows as if each
pair's lists held only its two records.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np
import scipy.sparse as sp
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein
from rapidfuzz.process import cpdist
from sklearn.feature_extraction.text import TfidfVectorizer

from joinless.engine.blocking import candidate_pairs
from joinless.engine.schema import STRING_KINDS, FieldSpec, Schema
from joinless.engine.text import (
    extract_codes,
    extract_numbers,
    is_missing,
    normalize,
    parse_date,
    parse_number,
    quantities_agree,
    quantities_by_unit,
)

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]
Column = list[tuple[str, Array]]

_HASH_BITS = 24
_FUZZY_CHARS = 300
_CHAR_FEATURES = 200_000
_WORD_PATTERN = r"(?u)\b\w+\b"
_DIGIT = re.compile(r"\d")
_NEAR_MISS_MIN_LENGTH = 3
_CONTEXT_TOP_K = 10
_IDENTITY_KINDS = frozenset({"name", "code"})
_FOUND_KINDS = frozenset({"name", "code", "categorical"})
_FOUND_MIN_LENGTH = 2


# Features along which more means more likely a match, and less likely: what
# monotone_direction says about each.
_RISING = frozenset(
    {"exact", "jw", "token_set", "token_jaccard", "tfidf_word", "tfidf_char"}
    | {"idf_jaccard", "idf_containment", "contains", "same_year", "qty_agree"}
    | {"code_shared", "code_jaccard", "code_equal", "code_best"}
    | {"num_shared", "num_jaccard", "num_equal"}
    | {"found_in_other_min", "found_in_other_max"}
)
_FALLING = frozenset(
    {"code_conflict", "num_conflict", "qty_conflict", "code_digit_conflict"}
    | {f"{s}_unmatched_{m}" for s in ("token", "code", "num") for m in ("min", "max")}
    | {f"idf_unmatched_{m}" for m in ("min", "max", "top_min", "top_max")}
    | {"rel_diff", "days"}
)


def monotone_direction(name: str) -> int:
    """``1`` if a match grows more likely as feature ``name`` grows, ``-1`` if less,
    ``0`` if either can hold (indicators, counts of context, near misses).

    Similarities and context margins rise; conflicts, unmatched shares and differences
    fall. A classifier held to these cannot learn a quirk of one source, such as a
    conflict that happened to go with matches there.
    """
    feature = name.split("__", 1)[1]
    if feature in _RISING or feature.startswith(("context_char", "context_word")):
        return 1
    return -1 if feature in _FALLING else 0


def _key(text: str) -> int:
    return zlib.crc32(text.encode()) & ((1 << _HASH_BITS) - 1)


def set_matrix(sets: Sequence[frozenset[str]]) -> sp.csr_matrix:
    """Binary rows over a hashed vocabulary, so unseen values still meet each other."""
    indptr = np.zeros(len(sets) + 1, dtype=np.int64)
    columns: list[int] = []
    for i, values in enumerate(sets):
        columns.extend(sorted({_key(v) for v in values}))
        indptr[i + 1] = len(columns)
    data = np.ones(len(columns), dtype=np.float32)
    return sp.csr_matrix(
        (data, np.asarray(columns, dtype=np.int64), indptr),
        shape=(len(sets), 1 << _HASH_BITS),
    )


def _rowdot(a: sp.csr_matrix, b: sp.csr_matrix, li: Array, ri: Array) -> Array:
    return np.asarray(a[li].multiply(b[ri]).sum(axis=1), dtype=np.float64).ravel()


def _with_missing(values: Array, missing: Array) -> Array:
    out = values.astype(np.float64)
    out[missing] = np.nan
    return out


def _set_features(
    prefix: str,
    a: sp.csr_matrix,
    b: sp.csr_matrix,
    li: Array,
    ri: Array,
    missing: Array,
) -> Column:
    shared = _rowdot(a, b, li, ri)
    na = a.getnnz(axis=1)[li].astype(np.float64)
    nb = b.getnnz(axis=1)[ri].astype(np.float64)
    union = na + nb - shared
    with np.errstate(invalid="ignore", divide="ignore"):
        jaccard = np.where(union > 0, shared / union, np.nan)
    both = (na > 0) & (nb > 0)
    return [
        (f"{prefix}_shared", _with_missing(shared, missing)),
        (f"{prefix}_jaccard", _with_missing(jaccard, missing)),
        (f"{prefix}_conflict", _with_missing(both & (shared == 0), missing)),
        (
            f"{prefix}_equal",
            _with_missing(both & (shared == na) & (shared == nb), missing),
        ),
        (
            f"{prefix}_empty",
            _with_missing((na == 0).astype(float) + (nb == 0), missing),
        ),
        (
            f"{prefix}_unmatched_min",
            _with_missing(np.minimum(na - shared, nb - shared), missing),
        ),
        (
            f"{prefix}_unmatched_max",
            _with_missing(np.maximum(na - shared, nb - shared), missing),
        ),
    ]


def _weighted(rows: sp.csr_matrix, weights: Array) -> sp.csr_matrix:
    out = rows.tocsr(copy=True)
    out.data = weights[out.indices]
    return out


def _binary(rows: sp.csr_matrix) -> sp.csr_matrix:
    out = rows.copy()
    out.data[:] = 1.0
    return out


def _positive(rows: sp.csr_matrix) -> sp.csr_matrix:
    out = rows.tocsr()
    out.data[out.data < 1e-6] = 0.0
    out.eliminate_zeros()
    return out


def _code_near_misses(
    a: Sequence[frozenset[str]],
    b: Sequence[frozenset[str]],
    li: Array,
    ri: Array,
    missing: Array,
) -> Column:
    """How close the model numbers of two records come without being the same."""
    best = np.full(len(li), np.nan)
    near = np.full(len(li), np.nan)
    digits = np.full(len(li), np.nan)
    for k, (i, j) in enumerate(zip(li.tolist(), ri.tolist(), strict=True)):
        x, y = a[i], b[j]
        if not x or not y:
            continue
        only_x = [c for c in x - y if len(c) >= _NEAR_MISS_MIN_LENGTH]
        only_y = [c for c in y - x if len(c) >= _NEAR_MISS_MIN_LENGTH]
        near[k] = max(
            (Levenshtein.normalized_similarity(p, q) for p in only_x for q in only_y),
            default=0.0,
        )
        best[k] = (
            1.0
            if x & y
            else max(Levenshtein.normalized_similarity(p, q) for p in x for q in y)
        )
        shapes = {_DIGIT.sub("#", c) for c in only_x}
        digits[k] = float(any(_DIGIT.sub("#", c) in shapes for c in only_y))
    return [
        ("code_best", _with_missing(best, missing)),
        ("code_near_miss", _with_missing(near, missing)),
        ("code_digit_conflict", _with_missing(digits, missing)),
    ]


def _quantities(
    a: Sequence[dict[str, frozenset[str]]],
    b: Sequence[dict[str, frozenset[str]]],
    li: Array,
    ri: Array,
    missing: Array,
) -> Column:
    """Whether quantities stated in the same unit on both sides agree."""
    shared = np.zeros(len(li))
    agree = np.zeros(len(li))
    for k, (i, j) in enumerate(zip(li.tolist(), ri.tolist(), strict=True)):
        x, y = a[i], b[j]
        for unit in x.keys() & y.keys():
            shared[k] += 1
            agree[k] += quantities_agree(x[unit], y[unit])
    return [
        ("qty_units_shared", _with_missing(shared, missing)),
        ("qty_agree", _with_missing(agree, missing)),
        ("qty_conflict", _with_missing(shared - agree, missing)),
    ]


def _paired(
    scorer: Callable[..., float], a: Array, b: Array, li: Array, ri: Array
) -> Array:
    scores = cpdist(
        list(a[li]), list(b[ri]), scorer=scorer, dtype=np.float32, workers=-1
    )
    return np.asarray(scores, dtype=np.float64)


@dataclass
class _StringSide:
    full: list[str]
    code_sets: list[frozenset[str]]
    quantities: list[dict[str, frozenset[str]]]
    text: Array
    missing: Array
    keys: Array
    tokens: sp.csr_matrix
    codes: sp.csr_matrix
    numbers: sp.csr_matrix
    word: sp.csr_matrix | None
    char: sp.csr_matrix | None

    def subset(self, rows: Array) -> _StringSide:
        """The same records' side, keeping only ``rows``, in that order."""
        return _StringSide(
            full=[self.full[k] for k in rows.tolist()],
            code_sets=[self.code_sets[k] for k in rows.tolist()],
            quantities=[self.quantities[k] for k in rows.tolist()],
            text=self.text[rows],
            missing=self.missing[rows],
            keys=self.keys[rows],
            tokens=self.tokens[rows],
            codes=self.codes[rows],
            numbers=self.numbers[rows],
            word=None if self.word is None else self.word[rows],
            char=None if self.char is None else self.char[rows],
        )


class _Strings:
    """The comparisons for one string-valued field (or for all of them joined)."""

    def __init__(self, label: str, kind: str) -> None:
        self.label = label
        self.kind = kind
        self.word: TfidfVectorizer | None = None
        self.char: TfidfVectorizer | None = None

    def _normal(self, value: str) -> str:
        text = normalize(value)
        return text.replace(" ", "").replace(".", "") if self.kind == "code" else text

    def fit(self, raw: Sequence[str]) -> None:
        texts = [self._normal(v) for v in raw]
        if not any(texts):
            return
        if self.kind in ("name", "text"):
            self.word = TfidfVectorizer(
                token_pattern=_WORD_PATTERN, sublinear_tf=True, dtype=np.float32
            ).fit(texts)
        if self.kind in ("name", "text", "code"):
            analyzer, ngrams = (
                ("char", (2, 4)) if self.kind == "code" else ("char_wb", (3, 5))
            )
            self.char = TfidfVectorizer(
                analyzer=analyzer,
                ngram_range=ngrams,
                sublinear_tf=True,
                max_features=_CHAR_FEATURES,
                dtype=np.float32,
            ).fit(texts)

    def prepare(self, raw: Sequence[str | None]) -> _StringSide:
        missing = np.array([v is None for v in raw], dtype=bool)
        originals = [v or "" for v in raw]
        texts = [self._normal(v) for v in originals]
        scanned = [(extract_codes(v), extract_numbers(v)) for v in originals]
        return _StringSide(
            full=texts,
            code_sets=[c for c, _ in scanned],
            quantities=[quantities_by_unit(n) for _, n in scanned],
            text=np.array([t[:_FUZZY_CHARS] for t in texts], dtype=object),
            missing=missing,
            keys=np.array([_key(t) for t in texts], dtype=np.int64),
            tokens=set_matrix([frozenset(t.split()) for t in texts]),
            codes=set_matrix([c for c, _ in scanned]),
            numbers=set_matrix([n for _, n in scanned]),
            word=None if self.word is None else self.word.transform(texts).tocsr(),
            char=None if self.char is None else self.char.transform(texts).tocsr(),
        )

    def compute(self, a: _StringSide, b: _StringSide, li: Array, ri: Array) -> Column:
        missing = a.missing[li] | b.missing[ri]
        kind = self.kind
        out: Column = [
            ("missing_left", a.missing[li].astype(np.float64)),
            ("missing_right", b.missing[ri].astype(np.float64)),
            ("exact", _with_missing(a.keys[li] == b.keys[ri], missing)),
        ]
        if kind in ("name", "code", "categorical"):
            jw = _paired(JaroWinkler.normalized_similarity, a.text, b.text, li, ri)
            out.append(("jw", _with_missing(jw, missing)))
        if kind in ("name", "text"):
            ts = _paired(fuzz.token_set_ratio, a.text, b.text, li, ri) / 100.0
            out.append(("token_set", _with_missing(ts, missing)))
            out += [
                column
                for column in _set_features(
                    "token", a.tokens, b.tokens, li, ri, missing
                )
                if column[0].endswith(("_jaccard", "_unmatched_min", "_unmatched_max"))
            ]
        if kind == "code":
            contains = [
                bool(x) and bool(y) and (x in y or y in x)
                for x, y in zip(a.text[li], b.text[ri], strict=True)
            ]
            out.append(
                ("contains", _with_missing(np.array(contains, dtype=bool), missing))
            )
        if self.word is not None and a.word is not None and b.word is not None:
            out.append(
                ("tfidf_word", _with_missing(_rowdot(a.word, b.word, li, ri), missing))
            )
            out += self._idf_overlap(a.word, b.word, li, ri, missing)
        if self.char is not None and a.char is not None and b.char is not None:
            out.append(
                ("tfidf_char", _with_missing(_rowdot(a.char, b.char, li, ri), missing))
            )
        if kind in ("name", "text", "code"):
            out += _set_features("code", a.codes, b.codes, li, ri, missing)
            out += _code_near_misses(a.code_sets, b.code_sets, li, ri, missing)
            out += _set_features("num", a.numbers, b.numbers, li, ri, missing)
            out += _quantities(a.quantities, b.quantities, li, ri, missing)
        return [(f"{self.label}__{name}", values) for name, values in out]

    def _idf_overlap(
        self, a: sp.csr_matrix, b: sp.csr_matrix, li: Array, ri: Array, missing: Array
    ) -> Column:
        assert self.word is not None
        idf = np.asarray(self.word.idf_, dtype=np.float32)
        a_idf, b_idf = _weighted(a[li], idf), _weighted(b[ri], idf)
        a_bin, b_bin = _binary(a_idf), _binary(b_idf)
        shared = np.asarray(a_bin.multiply(b_idf).sum(axis=1)).ravel()
        ta = np.asarray(a_idf.sum(axis=1)).ravel()
        tb = np.asarray(b_idf.sum(axis=1)).ravel()
        # Words of one side the other side lacks, weighted by rarity: a rare word
        # present on one side only ("pro", "2010", "bundle") is a variant signal.
        a_only = _positive(a_idf - a_idf.multiply(b_bin))
        b_only = _positive(b_idf - b_idf.multiply(a_bin))
        top_a = a_only.max(axis=1).toarray().ravel()
        top_b = b_only.max(axis=1).toarray().ravel()
        with np.errstate(invalid="ignore", divide="ignore"):
            jaccard = shared / (ta + tb - shared)
            containment = shared / np.minimum(ta, tb)
            share_a, share_b = (ta - shared) / ta, (tb - shared) / tb
        return [
            ("idf_jaccard", _with_missing(jaccard, missing)),
            ("idf_containment", _with_missing(containment, missing)),
            ("idf_unmatched_min", _with_missing(np.fmin(share_a, share_b), missing)),
            ("idf_unmatched_max", _with_missing(np.fmax(share_a, share_b), missing)),
            ("idf_unmatched_top_min", _with_missing(np.minimum(top_a, top_b), missing)),
            ("idf_unmatched_top_max", _with_missing(np.maximum(top_a, top_b), missing)),
        ]


def _squashed(side: _StringSide, rows: Array) -> dict[int, str]:
    return {
        i: side.full[i].replace(" ", "").replace(".", "") for i in set(rows.tolist())
    }


def _found(
    values: dict[int, str], texts: dict[int, str], vi: Array, ti: Array
) -> Array:
    out = np.full(len(vi), np.nan)
    for k, (i, j) in enumerate(zip(vi.tolist(), ti.tolist(), strict=True)):
        value = values[i]
        if len(value) >= _FOUND_MIN_LENGTH:
            out[k] = float(value in texts[j])
    return out


def _found_in_other(
    label: str,
    a: _StringSide,
    b: _StringSide,
    joined_a: _StringSide,
    joined_b: _StringSide,
    li: Array,
    ri: Array,
) -> Column:
    """Whether each side's value of one field is written in the other record's text."""
    left = _found(_squashed(a, li), _squashed(joined_b, ri), li, ri)
    right = _found(_squashed(b, ri), _squashed(joined_a, li), ri, li)
    return [
        (f"{label}__found_in_other_min", np.fmin(left, right)),
        (f"{label}__found_in_other_max", np.fmax(left, right)),
    ]


@dataclass
class _NumberSide:
    values: Array
    years: Array

    def subset(self, rows: Array) -> _NumberSide:
        return _NumberSide(self.values[rows], self.years[rows])


class _Scalars:
    """Numbers and dates: a value per record, compared by difference."""

    def __init__(self, label: str, kind: str) -> None:
        self.label = label
        self.kind = kind

    def prepare(self, raw: Sequence[object]) -> _NumberSide:
        parse = parse_number if self.kind == "number" else parse_date
        parsed = [None if is_missing(v) else parse(v) for v in raw]
        values = np.array(
            [np.nan if v is None else v for v in parsed], dtype=np.float64
        )
        years = np.array(
            [np.nan if v is None else date.fromordinal(int(v)).year for v in parsed]
            if self.kind == "date"
            else values,
            dtype=np.float64,
        )
        return _NumberSide(values, years)

    def compute(self, a: _NumberSide, b: _NumberSide, li: Array, ri: Array) -> Column:
        x, y = a.values[li], b.values[ri]
        missing = np.isnan(x) | np.isnan(y)
        diff = np.abs(x - y)
        out: Column = [
            ("missing_left", np.isnan(x).astype(np.float64)),
            ("missing_right", np.isnan(y).astype(np.float64)),
            ("exact", _with_missing(diff == 0, missing)),
        ]
        if self.kind == "number":
            scale = np.maximum(np.maximum(np.abs(x), np.abs(y)), 1e-12)
            out.append(("rel_diff", diff / scale))
        else:
            out.append(("days", diff))
            out.append(
                ("same_year", _with_missing(a.years[li] == b.years[ri], missing))
            )
        return [(f"{self.label}__{name}", values) for name, values in out]


@dataclass
class _Context:
    """Per record of each side, its two best similarities to the other side.

    ``count_left`` / ``count_right``: how many candidates each record has, and
    ``pairs``: every candidate pair as ``left_row * len(right) + right_row``.
    """

    left: dict[str, tuple[Array, Array]]
    right: dict[str, tuple[Array, Array]]
    count_left: Array
    count_right: Array
    pairs: Array


def _top_two(rows: Array, cols: Array, values: Array, n: int) -> tuple[Array, Array]:
    best = np.zeros((n, 2))
    where = np.full((n, 2), -1, dtype=np.int64)
    order = np.lexsort((-values, rows))
    r, c, v = rows[order], cols[order], values[order]
    first = np.flatnonzero(np.r_[True, r[1:] != r[:-1]]) if len(r) else r
    second = first + 1
    second = second[(second < len(r)) & (r[np.minimum(second, len(r) - 1)] == r[first])]
    for slot, at in ((0, first), (1, second)):
        best[r[at], slot] = v[at]
        where[r[at], slot] = c[at]
    return best, where


def _best_other(top: tuple[Array, Array], rows: Array, own: Array) -> Array:
    """Each record's best similarity to a record other than ``own``; NaN if none."""
    best, where = top
    first = where[rows, 0] == own
    value = np.where(first, best[rows, 1], best[rows, 0])
    slot = np.where(first, where[rows, 1], where[rows, 0])
    return np.where(slot >= 0, value, np.nan)


@dataclass
class Prepared:
    """One table, prepared once, ready to be compared with any other prepared table."""

    sides: list[Any]
    combined: _StringSide
    ids: list[str]
    identity: list[str] | None = None
    contexts: list[tuple[Prepared, _Context]] = field(default_factory=list)

    def subset(self, rows: Array) -> Prepared:
        """A table of only the records at ``rows``, as if they had been prepared alone.

        Its context is its own: a record's alternatives are only the records kept.
        """
        rows = np.asarray(rows, dtype=np.int64)
        keep = rows.tolist()
        return Prepared(
            [side.subset(rows) for side in self.sides],
            self.combined.subset(rows),
            [self.ids[k] for k in keep],
            None if self.identity is None else [self.identity[k] for k in keep],
        )


def _value(record: Record, key: str) -> object:
    value = record.get(key)
    return None if is_missing(value) else value


class FeatureSpace:
    """Fitted comparison features for a :class:`Schema`."""

    def __init__(self, schema: Schema) -> None:
        self.schema = schema
        self.comparators: list[_Strings | _Scalars] = [
            _Strings(f.name, f.kind)
            if f.kind in STRING_KINDS
            else _Scalars(f.name, f.kind)
            for f in schema.fields
        ]
        self.combined = _Strings("all", "text")
        self.names: list[str] = []

    def _strings(
        self, records: Sequence[Record], spec: FieldSpec, side: str
    ) -> list[str | None]:
        key = spec.left if side == "left" else spec.right
        values = [_value(r, key) for r in records]
        return [None if v is None else str(v) for v in values]

    def _joined(self, records: Sequence[Record], side: str) -> list[str | None]:
        columns = [
            self._strings(records, spec, side)
            for spec in self.schema.fields
            if spec.kind in STRING_KINDS
        ]
        joined = [" ".join(v for v in row if v) for row in zip(*columns, strict=True)]
        return [j or None for j in joined] if columns else [None] * len(records)

    def fit(self, left: Sequence[Record], right: Sequence[Record]) -> FeatureSpace:
        for spec, comparator in zip(self.schema.fields, self.comparators, strict=True):
            if isinstance(comparator, _Strings):
                values = self._strings(left, spec, "left") + self._strings(
                    right, spec, "right"
                )
                comparator.fit([v for v in values if v is not None])
        joined = self._joined(left, "left") + self._joined(right, "right")
        self.combined.fit([v for v in joined if v is not None])
        probe = self.prepare(left[:1], "left")
        self.names = [
            name for name, _ in self._columns(probe, probe, np.zeros(1, dtype=np.int64))
        ]
        return self

    def prepare(self, records: Sequence[Record], side: str) -> Prepared:
        """Everything about ``records`` that does not depend on what they meet."""
        sides: list[Any] = []
        for spec, comparator in zip(self.schema.fields, self.comparators, strict=True):
            if isinstance(comparator, _Strings):
                sides.append(comparator.prepare(self._strings(records, spec, side)))
            else:
                key = spec.left if side == "left" else spec.right
                sides.append(comparator.prepare([_value(r, key) for r in records]))
        return Prepared(
            sides,
            self.combined.prepare(self._joined(records, side)),
            [str(r.get("id")) for r in records],
            self._identity(records, side),
        )

    def _identity(self, records: Sequence[Record], side: str) -> list[str] | None:
        """Names and codes alone, when other string fields would otherwise drown them."""
        identity = [f for f in self.schema.fields if f.kind in _IDENTITY_KINDS]
        strings = [f for f in self.schema.fields if f.kind in STRING_KINDS]
        if not identity or len(identity) == len(strings):
            return None
        columns = [self._strings(records, spec, side) for spec in identity]
        return [
            normalize(" ".join(v for v in row if v))
            for row in zip(*columns, strict=True)
        ]

    def neighbourhood(
        self, a: Prepared, b: Prepared, top_k: int = _CONTEXT_TOP_K
    ) -> tuple[Array, Array]:
        """Candidate pairs by blocking over the joined text and over names alone."""
        ca, cb = a.combined, b.combined
        views = (
            [(a.identity, b.identity)]
            if a.identity is not None and b.identity is not None
            else []
        )
        return candidate_pairs(
            ca.full,
            cb.full,
            top_k=top_k,
            left_codes=ca.code_sets,
            right_codes=cb.code_sets,
            extra_views=views,
        )

    def _context(self, a: Prepared, b: Prepared) -> _Context:
        for other, known in a.contexts:
            if other is b:
                return known
        ca, cb = a.combined, b.combined
        li, ri = self.neighbourhood(a, b)
        # A record met in both tables, same id and same content, is one record and
        # not its own alternative: that is what matching a table to itself looks like.
        itself = (
            np.asarray(a.ids, dtype=object)[li] == np.asarray(b.ids, dtype=object)[ri]
        ) & (ca.keys[li] == cb.keys[ri])
        li, ri = li[~itself], ri[~itself]
        context = _Context(
            {},
            {},
            np.bincount(li, minlength=len(a.ids)),
            np.bincount(ri, minlength=len(b.ids)),
            np.unique(li * len(b.ids) + ri),
        )
        for name, ma, mb in (("char", ca.char, cb.char), ("word", ca.word, cb.word)):
            if ma is not None and mb is not None:
                values = _rowdot(ma, mb, li, ri)
                context.left[name] = _top_two(li, ri, values, len(a.ids))
                context.right[name] = _top_two(ri, li, values, len(b.ids))
        a.contexts.append((b, context))
        return context

    def _context_columns(
        self, a: Prepared, b: Prepared, li: Array, ri: Array
    ) -> Column:
        context = self._context(a, b)
        # How many alternatives each record had: a margin over few is weak evidence.
        candidate = np.isin(li * len(b.ids) + ri, context.pairs)
        alt_left = context.count_left[li] - candidate
        alt_right = context.count_right[ri] - candidate
        sizes = np.ones(len(li))
        out: Column = [
            ("all__context_alternatives_min", np.minimum(alt_left, alt_right) * 1.0),
            ("all__context_alternatives_max", np.maximum(alt_left, alt_right) * 1.0),
            ("all__context_records_min", sizes * min(len(a.ids), len(b.ids))),
            ("all__context_records_max", sizes * max(len(a.ids), len(b.ids))),
        ]
        for name, top_left in context.left.items():
            matrix_a = a.combined.char if name == "char" else a.combined.word
            matrix_b = b.combined.char if name == "char" else b.combined.word
            assert matrix_a is not None and matrix_b is not None
            similarity = _rowdot(matrix_a, matrix_b, li, ri)
            left = similarity - _best_other(top_left, li, ri)
            right = similarity - _best_other(context.right[name], ri, li)
            missing = a.combined.missing[li] | b.combined.missing[ri]
            out += [
                (f"all__context_{name}_left", _with_missing(left, missing)),
                (f"all__context_{name}_right", _with_missing(right, missing)),
                (
                    f"all__context_{name}_min",
                    _with_missing(np.fmin(left, right), missing),
                ),
                (
                    f"all__context_{name}_max",
                    _with_missing(np.fmax(left, right), missing),
                ),
            ]
        return out

    def _columns(
        self, a: Prepared, b: Prepared, li: Array, ri: Array | None = None
    ) -> Column:
        ri = li if ri is None else ri
        out: Column = []
        for comparator, sa, sb in zip(self.comparators, a.sides, b.sides, strict=True):
            out += comparator.compute(sa, sb, li, ri)
            if comparator.kind in _FOUND_KINDS:
                out += _found_in_other(
                    comparator.label, sa, sb, a.combined, b.combined, li, ri
                )
        out += self.combined.compute(a.combined, b.combined, li, ri)
        out += self._context_columns(a, b, li, ri)
        return out

    def alone(self, x: Array) -> Array:
        """Rows of :meth:`compute` re-read as if each pair's tables held only its two
        records: no alternatives, so no margins. Everything else is about the pair.
        """
        out = np.array(x, dtype=np.float64)
        for k, name in enumerate(self.names):
            if name.startswith(("all__context_char", "all__context_word")):
                out[:, k] = np.nan
            elif name.startswith("all__context_alternatives"):
                out[:, k] = 0.0
            elif name.startswith("all__context_records"):
                out[:, k] = 1.0
        return out

    def compute(self, a: Prepared, b: Prepared, li: Array, ri: Array) -> Array:
        """Feature matrix, one row per pair ``(a[li[k]], b[ri[k]])``."""
        return np.column_stack([values for _, values in self._columns(a, b, li, ri)])
