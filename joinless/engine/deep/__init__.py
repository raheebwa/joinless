# SPDX-License-Identifier: MIT
"""A frozen 4B language model as one more source of evidence, on an ordinary computer.

Optional in every sense (ADR-0014, ADR-0018): it needs the extra ``deep`` and a file that
:mod:`joinless.engine.deep.prepare` makes, and importing this package loads neither.
"""

from __future__ import annotations

from joinless.engine.deep.prompt import PAPER, PARTY, PRODUCT, QUESTIONS, Question
from joinless.engine.deep.reader import Reader

__all__ = ["PAPER", "PARTY", "PRODUCT", "QUESTIONS", "Question", "Reader"]
