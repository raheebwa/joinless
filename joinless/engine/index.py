# SPDX-License-Identifier: MIT
"""Candidate generation: the few rows worth comparing, out of a list of any size.

An inverted index over words, codes and adjacent pairs of words, all as 64-bit hashes. Every
value is pooled whatever its field is called, because two lists rarely name their fields alike.

Three choices keep it on an ordinary computer:

- Building spills to 64 partitions by hash, and each is sorted alone, so memory holds one
  partition and never the list. The finished arrays are memory-mapped.
- A query reads its rarest terms first and stops at a budget of postings. The common terms it
  did not read still count: they are looked up for the leading candidates.
- Two common words together can be rare. When the terms left unread could make a row about as
  good as the best one found, they are read too, by adding up scores over the whole list.
- Typos are handled on the vocabulary rather than on the rows. A token rare enough to be a
  misspelling is widened to the tokens that meet it once one character is dropped from each.
"""

from __future__ import annotations

import json
import re
import unicodedata
import zlib
from array import array
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

from joinless.engine.types import Row

_SCHEMA = 1
_META = "index.json"

_PARTITION_BITS = 6
_SPILL = 1 << 21  # postings held in memory before they are partitioned
_CACHE = 1 << 18  # distinct strings whose analysis is remembered

_BUDGET = 10_000  # postings read per query, unless common terms alone could decide it
_PASSES = 4  # then, at most this many postings per row of the list
_GOOD = 0.6  # a row scoring this share of the best one is never left out silently
_BATCH = 16  # queries scored together: the packing below takes 32, the cache 16
_SHORTLIST = 100  # candidates whose common terms are looked up, at least

# Scores are added up as whole units, so rows that match equally tie exactly whichever way
# their scores were put together.
_SCORE_BITS = 26
_SCORE_UNIT = 1 << 24
_ROW_MASK = np.int64(0xFFFFFFFF)

_FIELD_LENGTH = 0.1  # a word of a short field says more than one of a long description
_ROW_LENGTH = 0.3  # long rows meet everything; this keeps them from winning by size
_TYPO = 0.6  # what a near spelling is worth beside an exact one
_TYPO_ROWS = 10  # a token in more rows than this is a word, not a misspelling

_POSTING = np.dtype([("term", "<u8"), ("row", "<u4"), ("code", "u1")])
_NEIGHBOUR = np.dtype([("key", "<u4"), ("term", "<u8")])
_ARRAYS: dict[str, np.dtype[Any]] = {
    "terms": np.dtype("<u8"),
    "starts": np.dtype("<i8"),
    "rows": np.dtype("<u4"),
    "codes": np.dtype("u1"),
    "near_keys": np.dtype("<u4"),
    "near_terms": np.dtype("<u8"),
    "ids": np.dtype("u1"),
    "id_starts": np.dtype("<i8"),
}

# Row weights are stored as one byte on a log scale: 2 ** (-code / 32), within 1.1%.
_DECODE = (2.0 ** (-np.arange(256) / 32)).astype(np.float32)

_MODULUS = 0xF2A74DE452E6B551  # an arbitrary 64-bit prime
_MIX = np.uint64(0x9E3779B97F4A7C15)

# Letters that carry no decomposition, so stripping accents leaves them behind.
_LETTERS = str.maketrans(
    {
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "ð": "d",
        "ħ": "h",
        "ı": "i",
        "æ": "ae",
        "œ": "oe",
        "þ": "th",
    }
)
# Vowel signs are letters to a reader of Hindi or Thai, and punctuation to ``\w``.
_MARKS = "".join(
    chr(c) for c in range(0x300, 0x1D00) if unicodedata.category(chr(c))[0] == "M"
)
# Scripts written without spaces, where a pair of characters stands in for a word: Thai, Lao,
# Burmese, Khmer, kana, Han and Hangul.
_UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af"
    "\U00020000-\U0003ffff"
)
_WORD = re.compile(rf"(?:[^\W_]|[{_MARKS}])+")
_RUN = re.compile(rf"\d+|[{_UNSPACED}]+|(?:(?![{_UNSPACED}])(?:[^\W\d_]|[{_MARKS}]))+")
_UNSPACED_START = re.compile(f"[{_UNSPACED}]")
_WHOLE_NUMBER = re.compile(r"(\d+)\.0+")

_Floats: TypeAlias = NDArray[np.float64]
_Ints: TypeAlias = NDArray[np.int64]
_Hashes: TypeAlias = NDArray[np.uint64]


@dataclass(frozen=True, slots=True)
class Candidate:
    """A row worth comparing. A copy of the query scores 1; scores rank, they do not decide."""

    id: str
    score: float


class Candidates(list[Candidate]):
    """Best first. ``cut`` says that rows about as good as the best may have been left out."""

    cut = False


def _fold(text: str) -> str:
    """Drop case, accents and width, so one word typed two ways is one string."""
    if text.isascii():
        return text.lower()
    split = unicodedata.normalize("NFKD", text.casefold().translate(_LETTERS))
    kept = "".join(c for c in split if not unicodedata.combining(c))
    return unicodedata.normalize("NFC", kept)


def _hash(text: str) -> int:
    return int.from_bytes(text.encode("utf-8", "surrogatepass"), "big") % _MODULUS


def _mixed(hashes: Sequence[int] | array[int]) -> _Hashes:
    """Spread the hashes of short strings, which are small numbers, over all 64 bits."""
    return np.asarray(hashes, dtype=np.uint64) * _MIX


def _can_be_misspelt(word: str) -> bool:
    """One character off is a typo in a long word and a different thing in a short code."""
    shortest = 6 if any(c.isdigit() for c in word) else 4
    return shortest <= len(word) <= 24 and not _UNSPACED_START.match(word)


def _neighbour_keys(word: str) -> set[int]:
    """Two words one edit apart share a key: a word, or that word less one character."""
    shorter = (word[:i] + word[i + 1 :] for i in range(len(word)))
    return {
        zlib.crc32(form.encode("utf-8", "surrogatepass")) for form in (word, *shorter)
    }


@dataclass(frozen=True, slots=True)
class _Chunk:
    """What one stretch of text between spaces contributes."""

    joined: str
    terms: tuple[int, ...]
    words: tuple[tuple[str, int], ...]


def _chunk(text: str) -> _Chunk:
    number = _WHOLE_NUMBER.fullmatch(text)
    parts = _WORD.findall(number[1] if number else text)
    joined = "".join(parts)
    words = {part: None for part in (joined, *parts) if part}
    terms = dict(words)
    for part in parts:
        for run in _RUN.findall(part):
            if len(run) > 1:
                terms[run] = None
            if _UNSPACED_START.match(run):
                terms.update((run[i : i + 2], None) for i in range(len(run) - 1))
    return _Chunk(
        joined,
        tuple(_hash(term) for term in terms),
        tuple((word, _hash(word)) for word in words if _can_be_misspelt(word)),
    )


class _Analyser:
    """Turns a row into weighted terms, remembering the strings that keep coming back."""

    def __init__(self) -> None:
        self._chunks: dict[str, _Chunk] = {}

    def chunk(self, text: str) -> _Chunk:
        known = self._chunks.get(text)
        if known is None:
            if len(self._chunks) >= _CACHE:
                self._chunks.clear()
            known = self._chunks[text] = _chunk(text)
        return known

    def row(self, fields: Mapping[str, str]) -> tuple[dict[int, float], dict[str, int]]:
        """The row's terms with their weights, and its words that could be misspelt."""
        weights: dict[int, float] = {}
        words: dict[str, int] = {}
        for text in fields.values():
            terms: list[int] = []
            previous = ""
            for piece in _fold(text).split():
                chunk = self.chunk(piece)
                if not chunk.joined:
                    continue
                terms += chunk.terms
                words.update(chunk.words)
                if previous:
                    terms.append(_hash(previous + chunk.joined))
                previous = chunk.joined
            weight = (1 + _FIELD_LENGTH * len(terms)) ** -0.5
            for term in terms:
                if weights.get(term, 0.0) < weight:
                    weights[term] = weight
        return weights, words


class _Store:
    """Named arrays that only grow, in a directory or in memory."""

    def __init__(self, directory: Path | None) -> None:
        self._directory = directory
        self._memory: dict[str, bytearray] = {}

    def append(self, name: str, values: NDArray[Any]) -> None:
        if self._directory is None:
            self._memory.setdefault(name, bytearray()).extend(values.tobytes())
        else:
            with (self._directory / name).open("ab") as file:
                file.write(values.tobytes())

    def load(self, name: str, dtype: np.dtype[Any]) -> NDArray[Any]:
        if self._directory is None:
            return np.frombuffer(self._memory.get(name, b""), dtype)
        path = self._directory / name
        if not path.stat().st_size:
            return np.empty(0, dtype)
        return np.asarray(np.memmap(path, dtype, mode="r"))

    def take(self, name: str, dtype: np.dtype[Any]) -> NDArray[Any]:
        """Load into memory and delete, so no mapping holds the file open."""
        if self._directory is None:
            return np.frombuffer(self._memory.pop(name), dtype)
        values = np.fromfile(self._directory / name, dtype)
        self.delete(name)
        return values

    def delete(self, name: str) -> None:
        if self._directory is None:
            self._memory.pop(name, None)
        else:
            (self._directory / name).unlink(missing_ok=True)


def _firsts(changed: NDArray[np.bool_]) -> _Ints:
    """Where each run of equal sorted values starts, given where neighbours differ."""
    return np.flatnonzero(np.concatenate(([True], changed)))


def _sizes(counts: _Ints) -> NDArray[np.intp]:
    """Counts as numpy wants them for repeating. A browser's Python is 32-bit."""
    return counts.astype(np.intp, copy=False)


def _units(value: _Floats | float, codes: NDArray[Any]) -> _Floats:
    """What holding a term adds: never nothing, even for a word that is in every row."""
    worth = np.rint(value * _DECODE.take(codes).astype(np.float64))
    return np.clip(worth, 1, (1 << _SCORE_BITS) - 1)


def _ranges(starts: _Ints, counts: _Ints) -> _Ints:
    """``starts[0] .. starts[0]+counts[0]``, then the next range, as one array."""
    ends = np.cumsum(counts)
    return np.repeat(starts - ends + counts, _sizes(counts)) + np.arange(counts.sum())


def _still_to_come(most: _Floats) -> _Floats:
    """What each term and all after it could add; last, the nothing after the last."""
    return np.append(np.cumsum(most[::-1])[::-1], 0.0)


@dataclass(frozen=True, slots=True)
class _Unread:
    """Postings one query has not read, by term and rarest first.

    ``values`` is what a term is worth, ``most`` the most it adds to any row holding it.
    """

    starts: _Ints
    ends: _Ints
    values: _Floats
    most: _Floats

    def terms(self) -> Iterable[tuple[int, int, float]]:
        return zip(
            self.starts.tolist(),
            self.ends.tolist(),
            self.values.tolist(),
            strict=True,
        )

    def part(self, which: slice) -> _Unread:
        return _Unread(
            self.starts[which], self.ends[which], self.values[which], self.most[which]
        )


class _Builder:
    """Collects postings, spills them by partition, then sorts one partition at a time."""

    _PARTITIONS = range(1 << _PARTITION_BITS)

    def __init__(self, store: _Store) -> None:
        self._store = store
        self._rows = 0
        self._id_bytes = 0
        self._id_hashes = array("q")
        for name in _ARRAYS:
            store.delete(f"{name}.bin")
            self._append(name, np.empty(0))
        for partition in self._PARTITIONS:
            store.delete(f"postings.spill{partition}")
            store.delete(f"near.spill{partition}")
        self._append("id_starts", np.zeros(1))
        self._clear()

    def _clear(self) -> None:
        self._terms = array("Q")
        self._weights = array("d")
        self._row_terms = array("q")
        self._near_keys = array("Q")
        self._near_terms = array("Q")
        self._ids: list[bytes] = []

    def _append(self, name: str, values: NDArray[Any]) -> None:
        self._store.append(f"{name}.bin", values.astype(_ARRAYS[name], copy=False))

    def add_all(self, rows: Iterable[Row]) -> int:
        analyser = _Analyser()
        seen: set[str] = set()
        for row in rows:
            weights, words = analyser.row(row.fields)
            self._terms.extend(weights)
            self._weights.extend(weights.values())
            self._row_terms.append(len(weights))
            self._id_hashes.append(hash(row.id))
            self._ids.append(row.id.encode("utf-8", "surrogatepass"))
            for word in words.keys() - seen:
                keys = _neighbour_keys(word)
                self._near_keys.extend(keys)
                self._near_terms.extend([words[word]] * len(keys))
                seen.add(word)
            if len(seen) >= _CACHE:
                seen.clear()
            if len(self._terms) + len(self._near_keys) + len(self._ids) >= _SPILL:
                self._spill()
        self._spill()
        return self._rows

    def _spill(self) -> None:
        lengths = np.array([len(name) for name in self._ids], dtype=np.int64)
        self._append("id_starts", self._id_bytes + np.cumsum(lengths))
        self._append("ids", np.frombuffer(b"".join(self._ids), np.uint8))
        self._id_bytes += int(lengths.sum())

        batch = np.repeat(np.arange(len(lengths)), np.asarray(self._row_terms, np.intp))
        weights = np.asarray(self._weights)
        size = np.bincount(batch, weights, minlength=len(lengths))
        weights = weights * size[batch] ** -_ROW_LENGTH
        postings = np.empty(len(batch), _POSTING)
        postings["term"] = _mixed(self._terms)
        postings["row"] = batch + self._rows
        postings["code"] = np.clip(np.rint(-32 * np.log2(weights)), 0, 255)
        self._scatter(
            "postings", postings, postings["term"] >> np.uint64(64 - _PARTITION_BITS)
        )

        near = np.empty(len(self._near_keys), _NEIGHBOUR)
        near["key"] = np.asarray(self._near_keys)
        near["term"] = _mixed(self._near_terms)
        self._scatter("near", near, near["key"] >> np.uint32(32 - _PARTITION_BITS))

        self._rows += len(lengths)
        self._clear()

    def _scatter(
        self, name: str, records: NDArray[Any], partitions: NDArray[Any]
    ) -> None:
        small = partitions.astype(np.uint8)
        records = records[np.argsort(small, kind="stable")]
        ends = np.cumsum(np.bincount(small, minlength=len(self._PARTITIONS)))
        for partition, part in enumerate(np.split(records, ends[:-1])):
            self._store.append(f"{name}.spill{partition}", part)

    def finish(self) -> None:
        self._refuse_repeated_ids()
        written = 0
        for partition in self._PARTITIONS:
            postings = self._store.take(f"postings.spill{partition}", _POSTING)
            order = np.argsort(postings["term"], kind="stable")
            if order.size:
                terms = postings["term"][order]
                firsts = _firsts(terms[1:] != terms[:-1])
                self._append("terms", terms[firsts])
                self._append("starts", written + firsts)
                self._append("rows", postings["row"][order])
                self._append("codes", postings["code"][order])
                written += order.size
        self._append("starts", np.array([written]))

        for partition in self._PARTITIONS:
            near = self._store.take(f"near.spill{partition}", _NEIGHBOUR)
            order = np.lexsort((near["term"], near["key"]))
            if order.size:
                keys, terms = near["key"][order], near["term"][order]
                firsts = _firsts((keys[1:] != keys[:-1]) | (terms[1:] != terms[:-1]))
                self._append("near_keys", keys[firsts])
                self._append("near_terms", terms[firsts])

    def _refuse_repeated_ids(self) -> None:
        """Two rows under one identifier would make every later link ambiguous."""
        hashes = np.asarray(self._id_hashes)
        order = np.argsort(hashes, kind="stable")
        names = self._store.load("ids.bin", _ARRAYS["ids"])
        starts = self._store.load("id_starts.bin", _ARRAYS["id_starts"])
        alike = np.flatnonzero(hashes[order][1:] == hashes[order][:-1])
        pairs = [
            [_text(names, starts, int(order[i])) for i in (at, at + 1)] for at in alike
        ]
        if repeated := [first for first, second in pairs if first == second]:
            raise ValueError(f"identifier {repeated[0]!r} is used by more than one row")


def _text(names: NDArray[Any], starts: _Ints, row: int) -> str:
    return (
        names[starts[row] : starts[row + 1]].tobytes().decode("utf-8", "surrogatepass")
    )


class Index:
    """The rows of one list, ready to be asked which of them resemble another row."""

    def __init__(self, store: _Store, size: int) -> None:
        """Use :meth:`build` or :meth:`open`."""
        self._size = size
        arrays = {
            name: store.load(f"{name}.bin", dtype) for name, dtype in _ARRAYS.items()
        }
        self._terms: _Hashes = arrays["terms"]
        self._starts: _Ints = arrays["starts"]
        self._rows = arrays["rows"]
        self._codes = arrays["codes"]
        self._near_keys = arrays["near_keys"]
        self._near_terms = arrays["near_terms"]
        self._ids = arrays["ids"]
        self._id_starts: _Ints = arrays["id_starts"]
        self._analyser = _Analyser()
        self._known_weights: dict[str, float] = {}
        self._known_lowest: dict[int, int] = {}

    @classmethod
    def build(cls, rows: Iterable[Row], *, directory: Path | None = None) -> Index:
        """Index a list read once, in order. An index already in ``directory`` is replaced."""
        store = _Store(directory)
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
            # Gone first and written last: an interrupted build leaves nothing that opens.
            store.delete(_META)
        builder = _Builder(store)
        size = builder.add_all(rows)
        builder.finish()
        if directory is not None:
            files = {
                f"{n}.bin": (directory / f"{n}.bin").stat().st_size for n in _ARRAYS
            }
            meta = {"schema": _SCHEMA, "rows": size, "files": files}
            (directory / _META).write_text(json.dumps(meta), encoding="utf-8")
        return cls(store, size)

    @classmethod
    def open(cls, directory: Path) -> Index:
        """Reopen an index built in ``directory``; refuse one that is incomplete or altered."""
        try:
            meta = json.loads((directory / _META).read_text(encoding="utf-8"))
            sound = meta["schema"] == _SCHEMA and all(
                (directory / name).stat().st_size == size
                for name, size in meta["files"].items()
            )
        except (OSError, ValueError, KeyError) as error:
            raise ValueError(
                f"no usable index in {directory}: build it again"
            ) from error
        if not sound:
            raise ValueError(
                f"the index in {directory} is damaged or outdated: build it again"
            )
        return cls(_Store(directory), meta["rows"])

    def __len__(self) -> int:
        return self._size

    def weight(self, token: str) -> float:
        """Inverse document frequency; a token no row holds weighs the most."""
        known = self._known_weights.get(token)
        if known is None:
            if len(self._known_weights) >= _CACHE:
                self._known_weights.clear()
            joined = "".join(
                self._analyser.chunk(piece).joined for piece in _fold(token).split()
            )
            rows = self._find(_mixed([_hash(joined)]))[1]
            known = self._known_weights[token] = float(self._rarity(rows)[0])
        return known

    def candidates(self, row: Row, limit: int = 20) -> Candidates:
        """The rows most like ``row``, best first."""
        return next(self.candidates_many([row], limit))[1]

    def candidates_many(
        self, rows: Iterable[Row], limit: int = 20
    ) -> Iterator[tuple[str, Candidates]]:
        """:meth:`candidates` for many rows, in their order, read as answers are taken."""
        if limit < 1:
            raise ValueError(f"limit must be at least 1, got {limit}")
        waiting = iter(rows)
        while batch := list(islice(waiting, _BATCH)):
            yield from zip(
                (row.id for row in batch), self._answer(batch, limit), strict=True
            )

    def _find(self, terms: _Hashes) -> tuple[_Ints, _Ints]:
        """Each term's place in the vocabulary, and how many rows hold it (0 if none)."""
        if not self._terms.size:
            return np.zeros(len(terms), np.int64), np.zeros(len(terms), np.int64)
        places = np.searchsorted(self._terms, terms)
        places[places == len(self._terms)] = 0
        held = self._starts[places + 1] - self._starts[places]
        return places, np.where(self._terms[places] == terms, held, 0)

    def _rarity(self, rows: _Ints) -> _Floats:
        return np.log1p((self._size - rows + 0.5) / (rows + 0.5))

    def _near(
        self, slots: _Ints, words: Sequence[str], hashes: _Hashes, weights: _Floats
    ) -> tuple[_Ints, _Hashes, _Floats]:
        """Spellings close to the words that are rare enough to be mistakes."""
        rows = self._find(hashes)[1]
        rare = np.flatnonzero(rows <= max(_TYPO_ROWS, self._size // 5000))
        keys = [_neighbour_keys(words[i]) for i in rare.tolist()]
        word = np.repeat(rare, [len(k) for k in keys])
        wanted = np.array([key for k in keys for key in k], dtype=np.uint32)
        starts = np.searchsorted(self._near_keys, wanted)
        counts = np.searchsorted(self._near_keys, wanted, side="right") - starts
        word = np.repeat(word, counts)
        return (
            slots[word],
            self._near_terms[_ranges(starts, counts)],
            weights[word] * _TYPO,
        )

    def _answer(self, batch: Sequence[Row], limit: int) -> list[Candidates]:
        slot, place, held, value = self._query_terms(batch)

        # Rarest first within each row, reading until its budget of postings is spent.
        order = np.lexsort((held, slot))
        slot, place, held, value = slot[order], place[order], held[order], value[order]
        spent = np.cumsum(held) - held
        spent -= spent[np.searchsorted(slot, slot)]
        read = np.clip(_BUDGET - spent, 0, held)
        slots, rows, scores = self._partial_scores(slot, place, read, value)

        answers = []
        terms_from = np.searchsorted(slot, np.arange(len(batch) + 1))
        rows_from = np.searchsorted(slots, np.arange(len(batch) + 1))
        keep = max(_SHORTLIST, 4 * limit)
        for number in range(len(batch)):
            first, last = terms_from[number], terms_from[number + 1]
            unread = np.flatnonzero(read[first:last] < held[first:last]) + first
            found = slice(rows_from[number], rows_from[number + 1])
            near, score, missed = self._complete(
                rows[found],
                scores[found],
                _Unread(
                    self._starts[place[unread]] + read[unread],
                    self._starts[place[unread] + 1],
                    value[unread],
                    _units(value[unread], self._lowest_codes(place[unread])),
                ),
                keep,
            )
            answers.append(self._ranked(near, score, missed, limit))
        return answers

    def _ranked(
        self, rows: _Ints, score: _Floats, missed: float, limit: int
    ) -> Candidates:
        """The best rows; ``missed`` is the most that a row not among them could score."""
        order = np.lexsort((rows, -score))
        best = order[:limit]
        share = score / _SCORE_UNIT
        answer = Candidates(
            Candidate(_text(self._ids, self._id_starts, int(rows[i])), float(share[i]))
            for i in best
        )
        if order.size > limit:
            missed = max(missed, float(score[order[limit]]))
        answer.cut = bool(best.size) and missed >= _GOOD * float(score[best[0]])
        return answer

    def _lowest_codes(self, places: _Ints) -> _Ints:
        """The code of the heaviest weight each term has in any row that holds it."""
        lowest = []
        for place in places.tolist():
            known = self._known_lowest.get(place)
            if known is None:
                if len(self._known_lowest) >= _CACHE:
                    self._known_lowest.clear()
                codes = self._codes[self._starts[place] : self._starts[place + 1]]
                known = self._known_lowest[place] = int(codes.min())
            lowest.append(known)
        return np.array(lowest, dtype=np.int64)

    def _complete(
        self, rows: _Ints, score: _Floats, unread: _Unread, keep: int
    ) -> tuple[_Ints, _Floats, float]:
        """The rows that could be good, in full, and the most any row left out could score."""
        near, full = self._credit(rows, score, unread, keep)
        good = _GOOD * full.max(initial=0)
        rest = _still_to_come(unread.most)
        if rest[0] < good or not near.size:
            return near, full, 0.0

        # Unread terms alone could make a good row, so read on, rarest first, for as long
        # as that holds. Memory is one number per row of the list.
        affordable = np.cumsum(unread.ends - unread.starts) <= _PASSES * self._size
        depth = int(np.count_nonzero((rest[:-1] >= good) & affordable))
        total = np.zeros(self._size)
        total[rows] = score
        for start, end, value in unread.part(slice(depth)).terms():
            span = slice(start, end)
            total[self._rows[span]] += _units(value, self._codes[span])
        met = np.flatnonzero(total > 0).astype(np.int64)
        near, full = self._credit(
            met, total[met], unread.part(slice(depth, None)), keep
        )
        return near, full, float(rest[depth])

    def _credit(
        self, rows: _Ints, score: _Floats, unread: _Unread, keep: int
    ) -> tuple[_Ints, _Floats]:
        """Add what the unread terms are worth to the leaders, then to all that could be good."""
        order = np.arange(rows.size)
        if rows.size > keep:
            order = np.argpartition(-score, keep)
        top, others = np.sort(order[:keep]), order[keep:]
        leaders, lead = rows[top], score[top]
        for start, end, value in unread.terms():
            self._add_unread(leaders, lead, start, end, value)

        good = _GOOD * lead.max(initial=0)
        rest = _still_to_come(unread.most)
        others = np.sort(others[score[others] + rest[0] >= good])
        rows, score = rows[others], score[others]
        for (start, end, value), left in zip(unread.terms(), rest[1:], strict=True):
            self._add_unread(rows, score, start, end, value)
            able = score + left >= good
            rows, score = rows[able], score[able]
        return np.concatenate((leaders, rows)), np.concatenate((lead, score))

    def _query_terms(self, batch: Sequence[Row]) -> tuple[_Ints, _Ints, _Ints, _Floats]:
        """Every indexed term each row asks for: whose, where, how common, worth what.

        Worth is a share of what the row would score against its own copy.
        """
        hashes: list[int] = []
        weights: list[float] = []
        sizes: list[int] = []
        words: list[str] = []
        word_hashes: list[int] = []
        word_weights: list[float] = []
        word_sizes: list[int] = []
        for row in batch:
            row_weights, row_words = self._analyser.row(row.fields)
            hashes += row_weights
            weights += row_weights.values()
            sizes.append(len(row_weights))
            words += row_words
            word_hashes += row_words.values()
            word_weights += (row_weights[term] for term in row_words.values())
            word_sizes.append(len(row_words))

        numbers = np.arange(len(batch))
        slot, weight, term = (
            np.repeat(numbers, sizes),
            np.array(weights),
            _mixed(hashes),
        )
        place, held = self._find(term)
        own = weight * self._rarity(held) ** 2
        size = np.bincount(slot, weight, minlength=len(batch))
        best = np.bincount(slot, own * weight, minlength=len(batch))
        best = best * np.maximum(size, 1e-9) ** -_ROW_LENGTH

        near_slot, near_term, near_weight = self._near(
            np.repeat(numbers, word_sizes),
            words,
            _mixed(word_hashes),
            np.array(word_weights),
        )
        near_place, near_held = self._find(near_term)
        slot = np.concatenate((slot, near_slot))
        place = np.concatenate((place, near_place))
        held = np.concatenate((held, near_held))
        weight = np.concatenate((weight, near_weight))

        # A term asked for twice, spelt right and as a near spelling, counts once.
        order = np.lexsort((-weight, place, slot))
        order = order[held[order] > 0]
        if order.size:
            repeated = (np.diff(slot[order]) != 0) | (np.diff(place[order]) != 0)
            order = order[_firsts(repeated)]
        value = weight[order] * self._rarity(held[order]) ** 2
        value *= _SCORE_UNIT / best[slot[order]]
        return slot[order], place[order], held[order], value

    def _partial_scores(
        self, slot: _Ints, place: _Ints, read: _Ints, value: _Floats
    ) -> tuple[_Ints, _Ints, _Floats]:
        """The sum over the postings read, for each asking row and each row it met.

        Who asked, who was met and the score share one integer, so a single sort of plain
        integers does the grouping: several times faster than sorting an index.
        """
        at = _ranges(self._starts[place], read)
        if not at.size:
            return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
        score = _units(np.repeat(value, _sizes(read)), self._codes[at])
        packed = np.repeat(slot.astype(np.int64), _sizes(read)) << (32 + _SCORE_BITS)
        packed |= self._rows[at].astype(np.int64) << _SCORE_BITS
        packed |= score.astype(np.int64)
        packed.sort()
        pair = packed >> _SCORE_BITS
        firsts = _firsts(pair[1:] != pair[:-1])
        total = np.add.reduceat(packed & ((1 << _SCORE_BITS) - 1), firsts)
        return pair[firsts] >> 32, pair[firsts] & _ROW_MASK, total.astype(np.float64)

    def _add_unread(
        self, rows: _Ints, score: _Floats, start: int, end: int, value: float
    ) -> None:
        """Credit the rows that hold a term, found in the postings of it left unread."""
        holders = self._rows[start:end]
        at = np.minimum(
            np.searchsorted(holders, rows.astype(np.uint32)), len(holders) - 1
        )
        score += np.where(
            holders[at] == rows, _units(value, self._codes[start + at]), 0
        )
