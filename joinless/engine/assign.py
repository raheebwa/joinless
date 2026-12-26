# SPDX-License-Identifier: MIT
"""One-to-one links: each record linked to at most one record on the other side.

The candidate graph is split into connected components. A component whose dense
weight matrix has at most ``max_size`` cells is solved exactly for maximum total
probability with :func:`scipy.optimize.linear_sum_assignment`; a larger one is solved
greedily, highest probability first. Either way no record keeps two links.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

Array = np.ndarray[Any, Any]


def _greedy(li: Array, ri: Array, weights: Array) -> Array:
    keep = np.zeros(len(li), dtype=bool)
    used_left: set[int] = set()
    used_right: set[int] = set()
    for k in np.argsort(-weights, kind="stable"):
        if li[k] not in used_left and ri[k] not in used_right:
            keep[k] = True
            used_left.add(int(li[k]))
            used_right.add(int(ri[k]))
    return keep


def _exact(li: Array, ri: Array, weights: Array) -> Array:
    rows, row_of = np.unique(li, return_inverse=True)
    cols, col_of = np.unique(ri, return_inverse=True)
    matrix = np.zeros((len(rows), len(cols)))
    matrix[row_of, col_of] = weights
    chosen_rows, chosen_cols = linear_sum_assignment(matrix, maximize=True)
    chosen = np.zeros_like(matrix, dtype=bool)
    chosen[chosen_rows, chosen_cols] = True
    return np.asarray(chosen[row_of, col_of])


def one_to_one(
    li: Array, ri: Array, weights: Array, max_size: int = 1_000_000
) -> Array:
    """A mask over the pairs ``(li[k], ri[k])`` keeping at most one link per record."""
    keep = np.ones(len(li), dtype=bool)
    if len(li) == 0:
        return keep
    n_left = int(li.max()) + 1
    graph = sp.coo_matrix(
        (np.ones(len(li)), (li, ri + n_left)), shape=(n_left + int(ri.max()) + 1,) * 2
    )
    _, labels = connected_components(graph, directed=False)
    component = labels[li]
    order = np.argsort(component, kind="stable")
    bounds = np.flatnonzero(np.diff(component[order])) + 1
    for group in np.split(order, bounds):
        if len(group) == 1:
            continue
        gl, gr, gw = li[group], ri[group], weights[group]
        cells = len(np.unique(gl)) * len(np.unique(gr))
        keep[group] = _exact(gl, gr, gw) if cells <= max_size else _greedy(gl, gr, gw)
    return keep
