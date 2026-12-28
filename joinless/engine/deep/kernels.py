# SPDX-License-Identifier: MIT
"""The one step of the model that PyTorch has no fast operation for.

numba compiles it to the machine it runs on, the first time it is called, which takes a second
or two and spares anyone who installs this a C compiler. It runs without the interpreter's
lock, so that several texts can be read at once.

numba could also spread the loop over cores, and must not: its idle threads keep a core busy
waiting for more, and PyTorch, which has threads of its own, then runs many times slower.
"""

from __future__ import annotations

import math
from typing import Any

import numba
import numpy as np


@numba.njit(nogil=True, fastmath=True)  # type: ignore[misc, unused-ignore]
def delta_rule(
    query: Any, key: Any, value: Any, decay: Any, gate: Any, out: Any
) -> None:
    """Gated delta rule over one text; every array is indexed by token and then head.

    A head keeps a matrix that maps keys to values. At each token it fades by ``exp(decay)``,
    is corrected towards ``value`` for ``key`` by the share ``gate``, and is then asked for
    ``query``. The matrix outgrows the processor's fastest cache, so each token goes over it
    once: a correction is held back and written together with the next token's fade.
    """
    tokens, heads, inner = query.shape
    width = value.shape[2]
    for head in range(heads):
        memory = np.zeros((inner, width), np.float32)
        correction = np.zeros(width, np.float32)
        recalled = np.empty(width, np.float32)
        written = key[0, head]
        for token in range(tokens):
            asked, wanted = query[token, head], key[token, head]
            given, answer = value[token, head], out[token, head]
            fade = np.float32(math.exp(decay[token, head]))
            overlap = np.float32(0)
            recalled[:] = 0
            answer[:] = 0
            for i in range(inner):
                q, k, w, line = asked[i], wanted[i], written[i], memory[i]
                overlap += q * k
                for j in range(width):
                    kept = (line[j] + w * correction[j]) * fade
                    line[j] = kept
                    recalled[j] += k * kept
                    answer[j] += q * kept
            share = gate[token, head]
            for j in range(width):
                correction[j] = (given[j] - recalled[j]) * share
                answer[j] += overlap * correction[j]
            written = wanted
