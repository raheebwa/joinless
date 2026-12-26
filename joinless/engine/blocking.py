# SPDX-License-Identifier: MIT
"""Candidate generation: the pairs worth scoring, found without a cross product.

Candidates are the union of

- each left record's ``top_k`` nearest right records by TF-IDF cosine over the whole
  record's text, and each right record's ``top_k`` nearest left records;
- the same again for each extra view of the records (``extra_views``), such as their
  identity fields alone, where a long description would otherwise drown a name that
  agrees; and
- every pair sharing a model number (see :func:`joinless.engine.text.extract_codes`).

Memory and time stay bounded on lists of millions of records:

- a word found in more than ``max_term_frequency`` records on either side is not used to
  propose pairs (it still counts in each row's TF-IDF norm), so one left row can reach at
  most ``max_term_frequency`` right rows per word;
- the sparse product is taken a chunk of rows at a time, the chunk sized so that its
  worst-case number of non-zeros stays under ``work_budget``;
- a model number shared by more than ``max_code_frequency`` records on a side is
  skipped for the same reason.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable, Sequence
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

Array = np.ndarray[Any, Any]

_WORD_PATTERN = r"(?u)\b\w+\b"


def _top_k(
    a: sp.csr_matrix, b: sp.csr_matrix, k: int, budget: int
) -> tuple[Array, Array]:
    """For each row of ``a``, its ``k`` most similar rows of ``b`` (positive scores only)."""
    bt = b.T.tocsr()
    df_b = np.diff(bt.indptr)
    a_bin = a.copy()
    a_bin.data[:] = 1.0
    cost = np.asarray(a_bin @ df_b, dtype=np.int64).ravel()
    rows_out: list[Array] = []
    cols_out: list[Array] = []
    start = 0
    n = a.shape[0]
    while start < n:
        stop = start + 1
        spent = cost[start]
        while stop < n and spent + cost[stop] <= budget:
            spent += cost[stop]
            stop += 1
        product = (a[start:stop] @ bt).tocsr()
        product.eliminate_zeros()
        rows = np.repeat(np.arange(stop - start), np.diff(product.indptr))
        order = np.lexsort((-product.data, rows))
        rank = np.arange(len(order)) - product.indptr[rows[order]]
        keep = order[rank < k]
        rows_out.append(rows[keep] + start)
        cols_out.append(product.indices[keep])
        start = stop
    return np.concatenate(rows_out), np.concatenate(cols_out)


def _code_pairs(
    left: Sequence[frozenset[str]], right: Sequence[frozenset[str]], cap: int
) -> tuple[list[int], list[int]]:
    where_left: dict[str, list[int]] = defaultdict(list)
    for i, codes in enumerate(left):
        for code in codes:
            where_left[code].append(i)
    where_right: dict[str, list[int]] = defaultdict(list)
    for j, codes in enumerate(right):
        for code in codes:
            where_right[code].append(j)
    li: list[int] = []
    ri: list[int] = []
    for code, lefts in where_left.items():
        rights = where_right.get(code, [])
        if len(lefts) > cap or len(rights) > cap:
            continue
        for i in lefts:
            li.extend([i] * len(rights))
            ri.extend(rights)
    return li, ri


def _text_pairs(
    left_texts: Sequence[str],
    right_texts: Sequence[str],
    top_k: int,
    max_term_frequency: int,
    work_budget: int,
) -> list[tuple[Array, Array]]:
    try:
        vectorizer = TfidfVectorizer(
            token_pattern=_WORD_PATTERN, sublinear_tf=True, dtype=np.float32
        ).fit([*left_texts, *right_texts])
    except ValueError:  # not a single word in either table
        return []
    a = vectorizer.transform(left_texts).tocsr()
    b = vectorizer.transform(right_texts).tocsr()
    common = (np.diff(a.tocsc().indptr) > max_term_frequency) | (
        np.diff(b.tocsc().indptr) > max_term_frequency
    )
    keep = sp.diags((~common).astype(np.float32))
    a, b = (a @ keep).tocsr(), (b @ keep).tocsr()
    a.eliminate_zeros()
    b.eliminate_zeros()
    forward = _top_k(a, b, top_k, work_budget)
    backward_right, backward_left = _top_k(b, a, top_k, work_budget)
    return [forward, (backward_left, backward_right)]


def candidate_pairs(
    left_texts: Sequence[str],
    right_texts: Sequence[str],
    *,
    top_k: int = 10,
    left_codes: Sequence[frozenset[str]] = (),
    right_codes: Sequence[frozenset[str]] = (),
    max_term_frequency: int = 2000,
    max_code_frequency: int = 20,
    work_budget: int = 20_000_000,
    extra_views: Sequence[tuple[Sequence[str], Sequence[str]]] = (),
) -> tuple[Array, Array]:
    """Unique candidate pairs as two aligned index arrays ``(left_rows, right_rows)``."""
    found: list[tuple[Array, Array]] = [(np.zeros(0), np.zeros(0))]
    if len(left_texts) and len(right_texts):
        for view_left, view_right in [(left_texts, right_texts), *extra_views]:
            found += _text_pairs(
                view_left, view_right, top_k, max_term_frequency, work_budget
            )
    code_li, code_ri = _code_pairs(left_codes, right_codes, max_code_frequency)
    found.append((np.asarray(code_li), np.asarray(code_ri)))
    stacked = np.stack(
        [
            np.concatenate([li for li, _ in found]).astype(np.int64),
            np.concatenate([ri for _, ri in found]).astype(np.int64),
        ]
    )
    pairs = np.unique(stacked, axis=1)
    return pairs[0], pairs[1]


def blocking_recall(
    candidates: Iterable[tuple[Hashable, Hashable]],
    true_matches: Iterable[tuple[Hashable, Hashable]],
) -> float:
    """The share of ``true_matches`` that appear among ``candidates``."""
    truth = set(true_matches)
    if not truth:
        raise ValueError("blocking recall needs at least one true match")
    return len(truth & set(candidates)) / len(truth)
