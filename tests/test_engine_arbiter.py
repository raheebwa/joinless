# SPDX-License-Identifier: MIT
"""The optional second opinion: a frozen local model's P(yes), combined with the engine.

The real runtime (``llama-cpp-python``) and a 2.5 GB model are never needed here. The
stand-in for ``llama_cpp`` is as awkward as the real one where this code depends on
it: it hands logits back as a raw C ``float`` pointer, keeps its own key-value cache
whose length the caller must set before evaluating more tokens, and computes the next
token's logits from every token in that cache, so a caller that reuses the cache wrong
gets a wrong answer rather than a right one by luck.
"""

from __future__ import annotations

import ctypes
import hashlib
import pickle
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from _engine_catalogue import Catalogue, build_catalogue

from joinless.engine import Matcher, Schema
from joinless.engine.arbiter import (
    MODEL_SHA256,
    SYSTEM,
    Arbiter,
    LlamaJudge,
    chat,
    f1_win_share,
    file_sha256,
    forced_out_of_fold,
    question,
    serialize,
)

# -- prompt --------------------------------------------------------------------------


def test_a_record_is_written_as_its_fields_without_id_or_empty_values() -> None:
    record = {"id": "7", "title": "  Acme   drill ", "brand": None, "colour": " "}
    assert serialize(record) == "title: Acme drill"


def test_long_values_are_cut_at_a_word_and_a_record_with_nothing_says_so() -> None:
    text = serialize({"description": "word " * 100, "title": "x" * 250})
    description, title = text.split("; ")
    assert description.endswith("word ...") and len(description) < 330
    assert title == "title: " + "x" * 200 + " ..."
    assert serialize({"id": 1, "title": None}) == "(empty)"


def test_the_question_names_both_records_and_the_kind_of_entity() -> None:
    text = question({"title": "a"}, {"title": "b"}, "publication")
    assert "Record A: title: a" in text and "Record B: title: b" in text
    assert "same real-world publication?" in text


def test_the_chat_ends_on_an_open_assistant_turn() -> None:
    text = chat([("system", "s"), ("user", "u")])
    assert text == (
        "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def test_the_file_digest_is_the_sha256_of_its_bytes(tmp_path: Path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"weights" * 1000)
    assert file_sha256(path) == hashlib.sha256(b"weights" * 1000).hexdigest()


# -- a stand-in for llama_cpp --------------------------------------------------------


class _Context:
    def __init__(self, owner: _FakeLlama) -> None:
        self.owner = owner

    def get_logits(self) -> Any:
        # The real call returns a bare pointer into the runtime's buffer.
        buffer = self.owner.buffer
        return ctypes.cast(buffer, ctypes.POINTER(ctypes.c_float))


class _FakeLlama:
    """Words are tokens. It answers Yes when the two records of the last question
    read the same, and how sure it is grows with the number of worked examples."""

    instances: ClassVar[list[_FakeLlama]] = []

    def __init__(self, model_path: str, **kwargs: Any) -> None:
        self.model_path, self.kwargs = model_path, kwargs
        self.words: dict[str, int] = {}
        self.names: list[str] = []
        self.input_ids = np.zeros(8192, dtype=np.intc)
        self.n_tokens = 0
        self.evaluated = 0
        self.buffer = (ctypes.c_float * 64)()
        self._ctx = _Context(self)
        _FakeLlama.instances.append(self)

    def n_vocab(self) -> int:
        return 64

    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> list[int]:
        if add_bos:
            raise AssertionError("a Qwen prompt carries no beginning-of-text token")
        ids = []
        for word in text.decode().split():
            if word not in self.words:
                self.words[word] = len(self.names)
                self.names.append(word)
            ids.append(self.words[word])
        return ids

    def eval(self, tokens: list[int]) -> None:
        start = self.n_tokens
        self.input_ids[start : start + len(tokens)] = tokens
        self.n_tokens += len(tokens)
        self.evaluated += len(tokens)
        text = " ".join(self.names[t] for t in self.input_ids[: self.n_tokens])
        last = text.rsplit("Record A:", 1)[1]
        a, rest = last.split("Record B:")
        b = rest.split("Do Record A")[0]
        shots = text.count("<|im_start|>assistant") - 1
        margin = (2.0 + shots) * (1 if a.strip() == b.strip() else -1)
        for k in range(64):
            self.buffer[k] = -5.0
        self.buffer[self.words["Yes"]] = margin / 2
        self.buffer[self.words["No"]] = -margin / 2


@pytest.fixture
def fake_runtime(monkeypatch: pytest.MonkeyPatch) -> type[_FakeLlama]:
    module = types.ModuleType("llama_cpp")
    module.Llama = _FakeLlama  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llama_cpp", module)
    _FakeLlama.instances = []
    return _FakeLlama


@pytest.fixture
def model(tmp_path: Path) -> tuple[Path, str]:
    path = tmp_path / "model.gguf"
    path.write_bytes(b"not really a model")
    return path, hashlib.sha256(b"not really a model").hexdigest()


SAME = ({"id": 1, "title": "Acme drill 500"}, {"id": 2, "title": "Acme drill 500"})
OTHER = ({"id": 1, "title": "Acme drill 500"}, {"id": 3, "title": "Acme drill 700"})


def test_the_judge_says_yes_to_the_same_entity_and_no_to_another(
    fake_runtime: type[_FakeLlama], model: tuple[Path, str]
) -> None:
    judge = LlamaJudge(model[0], sha256=model[1], threads=3, noun="product")
    p = judge.judge([SAME, OTHER, SAME])
    assert p[0] > 0.8 and p[1] < 0.2 and p[2] == pytest.approx(p[0])
    (llm,) = fake_runtime.instances
    assert llm.kwargs["n_threads"] == 3 and llm.model_path == str(model[0])


def test_the_judge_reads_the_shared_prompt_once_and_each_pair_alone(
    fake_runtime: type[_FakeLlama], model: tuple[Path, str]
) -> None:
    judge = LlamaJudge(
        model[0], sha256=model[1], shots=[(*SAME, True), (*OTHER, False)]
    )
    judge.judge([SAME])
    (llm,) = fake_runtime.instances
    first = llm.evaluated
    judge.judge([OTHER, OTHER])
    per_pair = (llm.evaluated - first) / 2
    assert per_pair < first / 3


def test_worked_examples_reach_the_model(
    fake_runtime: type[_FakeLlama], model: tuple[Path, str]
) -> None:
    plain = LlamaJudge(model[0], sha256=model[1]).judge([SAME])[0]
    taught = LlamaJudge(model[0], sha256=model[1], shots=[(*SAME, True)]).judge([SAME])
    assert taught[0] > plain


def test_asking_about_no_pairs_loads_nothing(tmp_path: Path) -> None:
    judge = LlamaJudge(tmp_path / "absent.gguf")
    assert judge.judge([]).shape == (0,)


def test_without_the_runtime_the_judge_refuses_and_names_the_install(
    monkeypatch: pytest.MonkeyPatch, model: tuple[Path, str]
) -> None:
    monkeypatch.setitem(sys.modules, "llama_cpp", None)
    with pytest.raises(RuntimeError, match="pip install llama-cpp-python"):
        LlamaJudge(model[0], sha256=model[1]).judge([SAME])


def test_a_missing_model_is_refused_with_the_fetch_command(
    fake_runtime: type[_FakeLlama], tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="fetch_arbiter_model.py"):
        LlamaJudge(tmp_path / "absent.gguf").judge([SAME])
    assert fake_runtime.instances == []


def test_a_model_with_another_checksum_is_refused(
    fake_runtime: type[_FakeLlama], model: tuple[Path, str]
) -> None:
    with pytest.raises(RuntimeError, match=f"expected {MODEL_SHA256}"):
        LlamaJudge(model[0]).judge([SAME])
    assert fake_runtime.instances == []


def test_a_pickled_judge_keeps_its_settings_and_loads_the_model_again(
    fake_runtime: type[_FakeLlama], model: tuple[Path, str]
) -> None:
    judge = LlamaJudge(model[0], sha256=model[1], noun="product")
    judge.judge([SAME])
    copy = pickle.loads(pickle.dumps(judge))
    assert copy.noun == "product" and copy._llm is None
    assert copy.judge([OTHER])[0] < 0.2
    assert len(fake_runtime.instances) == 2


def test_the_system_message_asks_for_one_word() -> None:
    assert SYSTEM.endswith("Answer with a single word: Yes or No.")


# -- combining two answers -----------------------------------------------------------


def _probabilities(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = (rng.random(n) < 0.4).astype(int)
    p = np.clip(rng.normal(0.5, 0.25, n) + 0.05 * labels, 0.0, 1.0)
    q = np.where(labels == 1, 0.9, 0.1)
    return p, q, labels


def test_an_informative_judge_reorders_the_band_and_leaves_the_rest() -> None:
    p, q_all, labels = _probabilities(400, 0)
    arbiter = Arbiter(0.2, 0.8)
    band = arbiter.inside(p)
    combined = arbiter.fit(p, q_all[band], labels)
    assert np.array_equal(combined[~band], p[~band])
    assert (combined[band & (labels == 1)].min()) > combined[band & (labels == 0)].max()
    scored = arbiter.combine(p, q_all[band])
    assert np.array_equal(scored[~band], p[~band])
    assert scored[band & (labels == 1)].min() > 0.5


def test_a_band_without_pairs_changes_nothing_once_fitted() -> None:
    p, q, labels = _probabilities(200, 1)
    arbiter = Arbiter(0.0, 1.0)
    arbiter.fit(p, q, labels)
    far = np.array([0.0, 1.0])
    assert np.array_equal(
        Arbiter(0.3, 0.4, model=arbiter.model).combine(far, q[:0]), far
    )


def test_the_arbiter_refuses_a_band_without_both_answers_and_a_bad_band() -> None:
    p = np.array([0.5, 0.5, 0.5, 0.01])
    with pytest.raises(ValueError, match="too few"):
        Arbiter().fit(p, np.array([0.5, 0.5, 0.5]), np.array([1, 1, 0, 0]))
    with pytest.raises(ValueError, match="band"):
        Arbiter(0.9, 0.1)
    with pytest.raises(RuntimeError, match="fitted"):
        Arbiter().combine(p, p)


def test_better_labels_win_on_almost_every_resample_and_equal_ones_on_none() -> None:
    rng = np.random.default_rng(3)
    labels = (rng.random(500) < 0.3).astype(int)
    right = labels == 1
    wrong = right ^ (rng.random(500) < 0.2)
    assert f1_win_share(labels, right, wrong, seed=0) > 0.99
    assert f1_win_share(labels, wrong, right, seed=0) == 0.0
    assert f1_win_share(labels, wrong, wrong, seed=0) == 0.0


def test_out_of_fold_labels_come_from_thresholds_the_pair_did_not_shape() -> None:
    labels = np.array([0, 1] * 10)
    p = labels * 0.6 + 0.2
    assert np.array_equal(forced_out_of_fold(p, labels, folds=5, seed=0), labels == 1)
    # One positive scored like the negatives: its own fold's threshold, fitted
    # without it, cannot have moved down to catch it.
    p[1] = 0.2
    assert not forced_out_of_fold(p, labels, folds=5, seed=0)[1]


# -- inside the matcher --------------------------------------------------------------


@pytest.fixture(scope="module")
def blurred() -> tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]]:
    """Right listings stripped of every number: siblings read the same to the engine,
    so it is unsure of every pair in a family, and only a judge can tell them apart."""
    catalogue = build_catalogue(n_families=60)
    left = [
        {"id": r["id"], "title": r["title"], "category": r["category"]}
        for r in catalogue.left
    ]
    right = [
        {
            "id": r["id"],
            "title": " ".join(
                w for w in str(r["title"]).split() if not any(c.isdigit() for c in w)
            ),
            "category": r["category"],
        }
        for r in catalogue.right
    ]
    return catalogue, left, right


class _Oracle:
    """Knows the true matches; counts what it is asked."""

    def __init__(self, matches: list[tuple[str, str]], sure: float = 0.9) -> None:
        self.matches = set(matches)
        self.sure = sure
        self.asked = 0

    def judge(self, pairs: Any) -> np.ndarray:
        self.asked += len(pairs)
        return np.array(
            [
                self.sure if (a["id"], b["id"]) in self.matches else 1 - self.sure
                for a, b in pairs
            ]
        )


def test_an_informative_judge_is_kept_and_settles_what_the_engine_could_not(
    blurred: tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]],
) -> None:
    catalogue, left, right = blurred
    schema = Schema.infer(left, right)
    alone = Matcher(schema, target_precision=0.95).fit(
        left, right, catalogue.train, catalogue.valid
    )
    oracle = _Oracle(catalogue.matches)
    helped = Matcher(schema, target_precision=0.95, judge=oracle).fit(
        left, right, catalogue.train, catalogue.valid
    )
    assert alone.arbiter is None and alone.arbiter_win is None
    assert helped.arbiter is not None and helped.arbiter_win == 1.0
    asked_at_fit = oracle.asked
    assert 0 < asked_at_fit < len(catalogue.valid)

    truth = {(a, b) for a, b, label in catalogue.test if label}
    before = alone.score_pairs(left, right, catalogue.test)
    after = helped.score_pairs(left, right, catalogue.test)
    assert 0 < oracle.asked - asked_at_fit < len(catalogue.test)

    def f1(scored: list[Any]) -> float:
        said = {(s.left_id, s.right_id) for s in scored if s.forced_label}
        return 2 * len(said & truth) / (len(said) + len(truth))

    assert f1(before) < 0.6
    assert f1(after) > 0.95
    linked = {
        (s.left_id, s.right_id) for s in helped.link(left, right) if s.forced_label
    }
    assert len(linked & set(catalogue.matches)) > 0.9 * len(linked)


def test_a_judge_that_knows_nothing_is_dropped_and_changes_nothing(
    blurred: tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]],
) -> None:
    catalogue, left, right = blurred
    schema = Schema.infer(left, right)
    alone = Matcher(schema).fit(left, right, catalogue.train, catalogue.valid)
    useless = _Oracle(catalogue.matches, sure=0.5)
    matcher = Matcher(schema, judge=useless).fit(
        left, right, catalogue.train, catalogue.valid
    )
    assert matcher.arbiter is None and matcher.arbiter_win is not None
    asked = useless.asked
    assert [
        s.probability for s in matcher.score_pairs(left, right, catalogue.test)
    ] == [s.probability for s in alone.score_pairs(left, right, catalogue.test)]
    assert useless.asked == asked


def test_a_band_holding_too_few_matches_keeps_no_arbiter(
    blurred: tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]],
) -> None:
    catalogue, left, right = blurred
    matcher = Matcher(
        Schema.infer(left, right),
        judge=_Oracle(catalogue.matches),
        arbiter_band=(0.999, 1.0),
    ).fit(left, right, catalogue.train, catalogue.valid)
    assert matcher.arbiter is None and matcher.arbiter_win is None


def test_short_lists_keep_their_own_answer_and_never_ask_the_judge(
    blurred: tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]],
) -> None:
    catalogue, left, right = blurred
    oracle = _Oracle(catalogue.matches)
    matcher = Matcher(Schema.infer(left, right), judge=oracle).fit(
        left, right, catalogue.train, catalogue.valid
    )
    assert matcher.arbiter is not None
    asked = oracle.asked
    a, b = catalogue.test[0][:2]
    few_left = [r for r in left if r["id"] == a]
    few_right = [r for r in right if r["id"] == b]
    matcher.score_pairs(few_left, few_right, [(a, b)])
    matcher.link(few_left, few_right)
    assert oracle.asked == asked


def test_a_matcher_with_a_judge_saves_and_loads(
    blurred: tuple[Catalogue, list[dict[str, object]], list[dict[str, object]]],
    tmp_path: Path,
) -> None:
    catalogue, left, right = blurred
    matcher = Matcher(Schema.infer(left, right), judge=_Oracle(catalogue.matches)).fit(
        left, right, catalogue.train, catalogue.valid
    )
    matcher.save(tmp_path / "m.pkl")
    loaded = Matcher.load(tmp_path / "m.pkl")
    assert [s.probability for s in loaded.score_pairs(left, right, catalogue.test)] == [
        s.probability for s in matcher.score_pairs(left, right, catalogue.test)
    ]
