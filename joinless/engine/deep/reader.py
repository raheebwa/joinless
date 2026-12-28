# SPDX-License-Identifier: MIT
"""``Reader``: pairs of records in, a margin for each out."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from joinless.engine.deep.prompt import PRODUCT, Question, prompt
from joinless.engine.types import Row

Pair = tuple[Row, Row]


class Reader:
    """The model, loaded once and asked many times.

    ``threads`` is how many pairs it reads at once, each on one processor core; left out, as
    many as PyTorch sees cores. A single pair is therefore no quicker with more of them.
    """

    def __init__(self, path: Path | str, threads: int | None = None) -> None:
        try:
            from joinless.engine.deep.network import Network
        except ImportError as error:
            raise RuntimeError(
                f"reading pairs needs {error.name}, which the `deep` extra installs: "
                "pip install 'joinless[deep]'"
            ) from error
        self._network = Network(Path(path), threads)

    def margins(
        self, pairs: Sequence[Pair], *, question: Question = PRODUCT
    ) -> list[float]:
        """For each pair, in order, the log-odds that both records are the same entity.

        Above zero leans to the same. It is a raw score, not a calibrated one, and it only
        compares with margins asked with the same ``question``.
        """
        texts = [prompt(left, right, question) for left, right in pairs]
        return self._network.margins(texts)
