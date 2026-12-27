# SPDX-License-Identifier: MIT
"""A second opinion on the pairs the engine is unsure of, from a frozen local model.

Optional and off by default. A :class:`Judge` reads two records and returns the
probability that a language model answers "Yes" to "do these refer to the same
real-world entity?". The model is frozen and runs on the local CPU (ADR-0018: frozen
pretrained models may run locally; no language model is trained or fine-tuned, and no
hosted model is called). Its answer is a feature, never the decision: an
:class:`Arbiter` is a logistic regression over the logits of the engine's calibrated
probability and the judge's, fitted on validation pairs in a band of the engine's
probability, and :class:`~joinless.engine.Matcher` keeps it only when it ranks the
validation pairs better than the engine alone on at least 95% of paired bootstrap
resamples. Pairs outside the band never reach the model.

**What it costs.** Seconds per pair, not microseconds: the measured model
(:data:`MODEL`) reads about 5 to 11 pairs a minute on two cores. It pays where the
engine's own evidence runs out (WDC Products) and is dropped where it does not
(Walmart-Amazon, DBLP-Scholar); see ``benchmarks/public/experiments/llm-arbiter.md``.

**Fail closed (ADR-0013).** :class:`LlamaJudge` loads nothing until it is first asked,
and then refuses, naming the reason, when ``llama-cpp-python`` is not installed, when
the model file is missing, or when its SHA-256 is not the pinned one. Nothing here
fetches a model: ``scripts/fetch_arbiter_model.py`` does, and verifies it. The runtime is
imported inside :meth:`LlamaJudge._session`, never at module level (ADR-0014).

**Prompt.** A fixed system message, optional worked examples (training pairs only),
then the pair as ``field: value; ...`` per record with ``id`` and empty values left
out and long values cut at a word. The examples and system message are the same for
every pair, so the model's key-value cache keeps them and each pair pays only for its
own tokens. ``P(yes)`` is read from the next-token logits, never parsed from text.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from joinless.engine.thresholds import Thresholds

Record = Mapping[str, object]
Array = np.ndarray[Any, Any]

MODEL = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
MODEL_SHA256 = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
MODEL_URL = (
    "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/" + MODEL
)
MODEL_LICENCE = "Apache-2.0"

SYSTEM = (
    "You compare two records taken from different sources. The same real-world entity "
    "is often written with different wording, abbreviations, categories or prices, and "
    "with fields missing. Answer Yes if both records refer to the same real-world "
    "entity, and No if they refer to different ones (for example another model, "
    "version, size, capacity or colour). Answer with a single word: Yes or No."
)
_CAPS = {"description": 300, "authors": 200}
_CAP = 200
# The judge's probability is clipped before its logit is taken: a 4B model says 1e-9
# as readily as 0.1, and one such answer would otherwise outweigh the engine.
_CLIP = 2.5e-3
_HASH_CHUNK = 1 << 24


class Judge(Protocol):
    """Anything that gives ``P(yes)`` for pairs of records."""

    def judge(self, pairs: Sequence[tuple[Record, Record]]) -> Array:
        """``P(yes)`` for each ``(left_record, right_record)``, in order."""
        ...


def serialize(record: Record) -> str:
    """``field: value; ...`` without ``id`` and empty values, each value cut at a word."""
    parts = []
    for name, value in record.items():
        if name == "id" or value is None:
            continue
        text = " ".join(str(value).split())
        if not text:
            continue
        cap = _CAPS.get(name, _CAP)
        if len(text) > cap:
            text = text[:cap].rsplit(" ", 1)[0] + " ..."
        parts.append(f"{name}: {text}")
    return "; ".join(parts) if parts else "(empty)"


def question(a: Record, b: Record, noun: str) -> str:
    return (
        f"Record A: {serialize(a)}\nRecord B: {serialize(b)}\n"
        f"Do Record A and Record B refer to the same real-world {noun}? "
        "Answer Yes or No."
    )


def chat(turns: Sequence[tuple[str, str]]) -> str:
    """ChatML, as Qwen instruct models read it, ending on an open assistant turn."""
    body = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns)
    return body + "<|im_start|>assistant\n"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


class LlamaJudge:
    """A frozen GGUF instruct model run by ``llama-cpp-python`` on the local CPU.

    ``shots`` are worked examples ``(record_a, record_b, is_match)`` taken from
    training pairs. ``noun`` names what a record is ("product", "publication").
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        sha256: str = MODEL_SHA256,
        threads: int = 2,
        noun: str = "entity",
        shots: Sequence[tuple[Record, Record, bool]] = (),
        context: int = 4096,
    ) -> None:
        self.model_path = Path(model_path)
        self.sha256 = sha256
        self.threads = threads
        self.noun = noun
        self.shots = list(shots)
        self.context = context
        self._llm: Any = None

    def __getstate__(self) -> dict[str, Any]:
        # A loaded model is a C handle: a saved matcher keeps the judge's settings and
        # loads (and verifies) the model again when it is next asked.
        state = dict(self.__dict__)
        state["_llm"] = None
        return state

    def _session(self) -> Any:
        if self._llm is None:
            try:
                import llama_cpp
            except ImportError:
                raise RuntimeError(
                    "the LLM arbiter needs llama-cpp-python: pip install llama-cpp-python"
                ) from None
            if not self.model_path.is_file():
                raise RuntimeError(
                    f"arbiter model missing at {self.model_path}: fetch it with "
                    "scripts/fetch_arbiter_model.py"
                )
            digest = file_sha256(self.model_path)
            if digest != self.sha256:
                raise RuntimeError(
                    f"arbiter model checksum mismatch at {self.model_path}: "
                    f"expected {self.sha256}, got {digest}"
                )
            self._llm = llama_cpp.Llama(
                model_path=str(self.model_path),
                n_ctx=self.context,
                n_threads=self.threads,
                n_threads_batch=self.threads,
                verbose=False,
            )
        return self._llm

    def _first_tokens(self, llm: Any, words: Sequence[str]) -> list[int]:
        return sorted({llm.tokenize(w.encode(), add_bos=False)[0] for w in words})

    def judge(self, pairs: Sequence[tuple[Record, Record]]) -> Array:
        if not pairs:
            return np.zeros(0)
        llm = self._session()
        yes = self._first_tokens(llm, ("Yes", "yes", " Yes"))
        no = self._first_tokens(llm, ("No", "no", " No"))
        prefix: list[tuple[str, str]] = [("system", SYSTEM)]
        for a, b, label in self.shots:
            prefix += [("user", question(a, b, self.noun))]
            prefix += [("assistant", "Yes" if label else "No")]
        out = np.zeros(len(pairs))
        for k, (a, b) in enumerate(pairs):
            text = chat([*prefix, ("user", question(a, b, self.noun))])
            logits = self._next_logits(
                llm, llm.tokenize(text.encode(), add_bos=False, special=True)
            )
            out[k] = 1.0 / (
                1.0
                + math.exp(
                    np.logaddexp.reduce(logits[no]) - np.logaddexp.reduce(logits[yes])
                )
            )
        return out

    @staticmethod
    def _next_logits(llm: Any, tokens: list[int]) -> Array:
        """Logits after ``tokens``, re-reading only what differs from the last call."""
        cached = list(llm.input_ids[: llm.n_tokens])
        same = 0
        limit = min(len(cached), len(tokens) - 1)
        while same < limit and cached[same] == tokens[same]:
            same += 1
        llm.n_tokens = same
        llm.eval(tokens[same:])
        vocabulary = llm.n_vocab()
        pointer = ctypes.cast(llm._ctx.get_logits(), ctypes.POINTER(ctypes.c_float))
        return np.ctypeslib.as_array(pointer, shape=(vocabulary,)).astype(np.float64)


def _logits(p: Array, q: Array) -> Array:
    eps = 1e-6
    p = np.clip(p, eps, 1 - eps)
    q = np.clip(q, _CLIP, 1 - _CLIP)
    return np.column_stack([np.log(p / (1 - p)), np.log(q / (1 - q))])


@dataclass
class Arbiter:
    """Where the judge is asked, and how its answer is combined with the engine's.

    Pairs whose calibrated probability ``p`` lies in ``[low, high]`` get
    ``sigmoid(w0 + w1 logit p + w2 logit q)``; every other pair keeps ``p``.
    """

    low: float = 0.05
    high: float = 0.95
    folds: int = 5
    seed: int = 0
    model: LogisticRegression | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 <= self.low < self.high <= 1.0:
            raise ValueError("the arbiter band needs 0 <= low < high <= 1")

    def inside(self, p: Array) -> Array:
        return (p >= self.low) & (p <= self.high)

    def fit(self, p: Array, q: Array, labels: Array) -> Array:
        """Fit on the in-band pairs; return every pair's combined probability, the
        in-band ones out of fold so that thresholds fitted on them stay honest.

        ``q`` holds the judge's answer for the in-band pairs only, in order.
        """
        band = self.inside(p)
        y = labels[band]
        x = _logits(p[band], q)
        combined = p.astype(np.float64)
        folds = min(self.folds, int(y.sum()), int((1 - y).sum()))
        if folds < 2:
            raise ValueError("the arbiter band holds too few matches or non-matches")
        self.model = LogisticRegression().fit(x, y)
        honest = np.zeros(len(y))
        split = StratifiedKFold(folds, shuffle=True, random_state=self.seed)
        for fit, held in split.split(x, y):
            honest[held] = (
                LogisticRegression().fit(x[fit], y[fit]).predict_proba(x[held])[:, 1]
            )
        combined[band] = honest
        return combined

    def combine(self, p: Array, q: Array) -> Array:
        """``p`` with its in-band entries replaced; ``q`` as for :meth:`fit`."""
        if self.model is None:
            raise RuntimeError("the arbiter must be fitted first: call fit()")
        band = self.inside(p)
        out = p.astype(np.float64)
        if band.any():
            out[band] = self.model.predict_proba(_logits(p[band], q))[:, 1]
        return out


def forced_out_of_fold(p: Array, labels: Array, *, folds: int, seed: int) -> Array:
    """The two-way label of each pair at a forced threshold fitted on the other folds."""
    said = np.zeros(len(labels), dtype=bool)
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fit, held in split.split(p, labels):
        said[held] = p[held] >= Thresholds.fit(p[fit], labels[fit]).forced
    return said


def f1_win_share(
    labels: Array,
    challenger: Array,
    incumbent: Array,
    *,
    seed: int,
    resamples: int = 200,
) -> float:
    """The share of paired bootstrap resamples on which the ``challenger``'s two-way
    labels reach a strictly higher F1 than the ``incumbent``'s.

    F1 rather than average precision: within a step of the engine's calibration many
    pairs tie, and any tie-breaker, however weak, raises average precision while it
    can still move the pairs on either side of the threshold the wrong way.
    """
    rng = np.random.default_rng(seed)
    wins = 0
    for _ in range(resamples):
        drawn = rng.integers(0, len(labels), len(labels))
        y = labels[drawn]
        positives = int(y.sum())
        scores = []
        for said in (challenger[drawn], incumbent[drawn]):
            scores.append(
                2 * int((said & (y == 1)).sum()) / (int(said.sum()) + positives)
            )
        wins += int(scores[0] > scores[1])
    return wins / resamples
