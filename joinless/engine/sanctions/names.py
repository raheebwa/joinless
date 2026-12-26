# SPDX-License-Identifier: MIT
"""Person and organisation names: normalised tokens, phonetic keys, similarity.

**Normalisation** (:func:`name_tokens`): any script is transliterated to Latin
letters with ``anyascii`` (ISC licence), case and diacritics are folded, apostrophes
are removed (*O'Neill* is one word, as is a Cyrillic name with a soft sign), and other
punctuation becomes a space. For a person, honorifics, ranks and generational suffixes are
dropped wherever they stand (``Dr``, ``Shaykh``, ``Haji``, ``Jr`` ...); for an
organisation, legal forms are dropped from either end (``Ltd``, ``LLC``, ``OOO``,
``GmbH``, ``S.A.``, spelled-out forms such as "Limited Liability Company"). When the
kind is unknown, a leading honorific and legal forms at either end are dropped. A name
that would be left empty is kept as it was.

**Phonetic key** (:func:`phonetic_key`): a Metaphone-style consonant skeleton tuned
for names transliterated from Arabic, Cyrillic and other scripts. Common spelling
alternations are merged first (``ph``/``f``, ``kh``/``h``, ``q``/``k``, ``w``/``v``,
``tch``/``ch``, ``dh``/``d`` ...), then vowels after the first letter are dropped,
any initial vowel is written ``a``, doubled letters collapse, a final ``h`` goes and a
final ``f`` is read as ``v``. So *Mohammed*, *Muhammad* and *Mohamad* share a key, as
do *Yevgeny* and *Evgeniy*. It is not Double Metaphone: it is smaller, and built
for transliteration variants rather than English spelling.

**Similarity** (:func:`name_similarity`): the tokens of the two names are aligned one
to one, best pairs first, ignoring word order. A token pair scores its Jaro-Winkler
similarity, at least 0.88 when the phonetic keys agree, 0.9 when one token is the
other's initial, and 1 when equal; pairs under 0.7 are left unaligned. The name score
is the weighted mean over aligned pairs, where each token left unaligned adds a share
of its weight to the denominator: 0.35 for a token of the query, 0.2 for a token of
the listed name (the second argument), because a name as given to a business often
omits middle names the list records. A surname alone is still weak evidence.
Particles (``al``, ``bin``, ``van`` ...) and East Slavic patronymics (*-ovich*,
*-evna* ...) weigh 0.3 of a token. When the two names have different numbers of tokens, their
concatenations are also compared (Indel similarity, times 0.95), so *Abd al Karim*
and *Abdalkarim* score high.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from functools import lru_cache

from anyascii import anyascii
from rapidfuzz.distance import Indel, JaroWinkler

KINDS = ("person", "organization", "vessel", "aircraft")

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
# Apostrophes (and the soft and hard signs transliterated as them) join a word.
_APOSTROPHES = re.compile(r"['`\u2019\u02b9\u02bc\u02bb]")

_HONORIFICS = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "miss",
        "mx",
        "dr",
        "prof",
        "professor",
        "sir",
        "dame",
        "lord",
        "lady",
        "sheikh",
        "shaykh",
        "sheik",
        "shaikh",
        "haji",
        "hajji",
        "hadji",
        "alhaj",
        "alhajj",
        "mullah",
        "mulla",
        "maulavi",
        "mawlawi",
        "maulvi",
        "maulana",
        "qari",
        "imam",
        "ayatollah",
        "general",
        "gen",
        "colonel",
        "col",
        "major",
        "maj",
        "captain",
        "capt",
        "lieutenant",
        "lt",
        "admiral",
        "adm",
        "brigadier",
        "sergeant",
        "sgt",
        "commander",
        "cmdr",
        "herr",
        "frau",
        "monsieur",
        "mme",
        "mlle",
        "senor",
        "senora",
        "sra",
        "jr",
        "jnr",
        "sr",
        "snr",
        "ii",
        "iii",
        "iv",
    }
)

_LEGAL_FORMS: tuple[tuple[str, ...], ...] = tuple(
    sorted(
        (
            tuple(form.split())
            for form in (
                "ltd",
                "limited",
                "llc",
                "l l c",
                "inc",
                "incorporated",
                "corp",
                "corporation",
                "co",
                "company",
                "plc",
                "llp",
                "lp",
                "gmbh",
                "ag",
                "kg",
                "se",
                "sa",
                "s a",
                "sarl",
                "s a r l",
                "srl",
                "s r l",
                "spa",
                "s p a",
                "sas",
                "bv",
                "b v",
                "nv",
                "n v",
                "oy",
                "oyj",
                "ab",
                "as",
                "asa",
                "aps",
                "sp z o o",
                "ooo",
                "oao",
                "zao",
                "pao",
                "ao",
                "jsc",
                "pjsc",
                "ojsc",
                "cjsc",
                "tov",
                "too",
                "fze",
                "fzco",
                "fzc",
                "fz llc",
                "pte",
                "pty",
                "sdn bhd",
                "bhd",
                "kft",
                "zrt",
                "doo",
                "d o o",
                "sro",
                "s r o",
                "ltda",
                "cia",
                "limited liability company",
                "limited liability partnership",
                "joint stock company",
                "closed joint stock company",
                "open joint stock company",
                "public joint stock company",
                "public limited company",
                "obshchestvo s ogranichennoy otvetstvennostyu",
                "obshchestvo s ogranichennoi otvetstvennostiu",
                "aktsionernoe obshchestvo",
                "publichnoe aktsionernoe obshchestvo",
                "zakrytoe aktsionernoe obshchestvo",
                "otkrytoe aktsionernoe obshchestvo",
            )
        ),
        key=len,
        reverse=True,
    )
)

_PARTICLES = frozenset(
    {
        "al",
        "el",
        "ul",
        "bin",
        "ibn",
        "bint",
        "abu",
        "ben",
        "de",
        "da",
        "di",
        "del",
        "der",
        "van",
        "von",
        "la",
        "le",
        "the",
        "of",
        "and",
    }
)
_PARTICLE_WEIGHT = 0.3
_UNALIGNED_QUERY_COST = 0.35
_UNALIGNED_LISTED_COST = 0.2
# East Slavic patronymics: commonly left out of a name as given.
_PATRONYMIC = re.compile(
    r"^[a-z]{3,}(?:ovich|evich|yevich|ievich|ich|ovna|evna|yevna|ievna|ichna)$"
)
_MIN_ALIGNED = 0.7
_PHONETIC_FLOOR = 0.88
_INITIAL_SCORE = 0.9
_JOINED_DISCOUNT = 0.95

_VOWELS = frozenset("aeiouy")
# Applied in order; upper-case letters are placeholders so later rules cannot touch
# what an earlier rule wrote.
_SPELLING_RULES: tuple[tuple[str, str], ...] = (
    ("dzh", "J"),
    ("zh", "J"),
    ("dj", "J"),
    ("j", "J"),
    ("tsch", "C"),
    ("tch", "C"),
    ("sch", "s"),
    ("ch", "C"),
    ("sh", "s"),
    ("kh", "h"),
    ("gh", "g"),
    ("ph", "f"),
    ("th", "t"),
    ("dh", "d"),
    ("ck", "k"),
    ("ts", "s"),
    ("tz", "s"),
    ("ce", "se"),
    ("ci", "si"),
    ("cy", "si"),
    ("c", "k"),
    ("q", "k"),
    ("x", "ks"),
    ("w", "v"),
    ("z", "s"),
)


def _fold(value: str) -> list[str]:
    latin = anyascii(unicodedata.normalize("NFKC", value)).casefold()
    latin = _APOSTROPHES.sub("", latin)
    return _NON_ALNUM.sub(" ", latin).split()


def _strip_legal_forms(tokens: list[str]) -> list[str]:
    changed = True
    while changed and tokens:
        changed = False
        for form in _LEGAL_FORMS:
            n = len(form)
            if len(tokens) > n and tuple(tokens[-n:]) == form:
                tokens, changed = tokens[:-n], True
            elif len(tokens) > n and tuple(tokens[:n]) == form:
                tokens, changed = tokens[n:], True
            if changed:
                break
    return tokens


def name_tokens(value: str, kind: str | None = None) -> tuple[str, ...]:
    """The normalised tokens of a name; ``kind`` is one of :data:`KINDS` or None."""
    tokens = _fold(value)
    if kind == "person":
        kept = [t for t in tokens if t not in _HONORIFICS]
    elif kind is None:
        kept = list(tokens)
        while len(kept) > 1 and kept[0] in _HONORIFICS:
            kept = kept[1:]
        kept = _strip_legal_forms(kept)
    else:
        kept = _strip_legal_forms(list(tokens))
    return tuple(kept or tokens)


@lru_cache(maxsize=1 << 18)
def phonetic_key(token: str) -> str:
    """The consonant skeleton of one token (see the module docstring)."""
    s = "".join(c for c in token.casefold() if "a" <= c <= "z")
    if not s:
        return ""
    for old, new in _SPELLING_RULES:
        s = s.replace(old, new)
    s = s.lower()
    first = "a" if s[0] in _VOWELS else s[0]
    rest = [c for c in s[1:] if c not in _VOWELS]
    while rest and rest[-1] == "h":
        rest.pop()
    key = [first]
    for c in rest:
        if c != key[-1]:
            key.append(c)
    if len(key) > 1 and key[-1] == "f":
        key[-1] = "v"
    return "".join(key)


def _token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(a) == 1 or len(b) == 1:
        return _INITIAL_SCORE if a[0] == b[0] else 0.0
    score = JaroWinkler.normalized_similarity(a, b)
    if score < _PHONETIC_FLOOR and phonetic_key(a) == phonetic_key(b):
        score = _PHONETIC_FLOOR
    return score


def _default_weight(token: str) -> float:
    return 1.0


def name_similarity(
    query: Sequence[str],
    candidate: Sequence[str],
    weight: Callable[[str], float] = _default_weight,
) -> float:
    """How alike two token sequences are, in [0, 1] (see the module docstring)."""
    if not query or not candidate:
        return 0.0

    def w(token: str) -> float:
        minor = token in _PARTICLES or _PATRONYMIC.match(token) is not None
        return weight(token) * (_PARTICLE_WEIGHT if minor else 1.0)

    cells = sorted(
        (
            (_token_similarity(q, c), i, j)
            for i, q in enumerate(query)
            for j, c in enumerate(candidate)
        ),
        reverse=True,
    )
    used_q: set[int] = set()
    used_c: set[int] = set()
    numerator = denominator = 0.0
    for score, i, j in cells:
        if score < _MIN_ALIGNED:
            break
        if i in used_q or j in used_c:
            continue
        used_q.add(i)
        used_c.add(j)
        pair_weight = (w(query[i]) + w(candidate[j])) / 2
        numerator += score * pair_weight
        denominator += pair_weight
    denominator += _UNALIGNED_QUERY_COST * sum(
        w(t) for i, t in enumerate(query) if i not in used_q
    ) + _UNALIGNED_LISTED_COST * sum(
        w(t) for j, t in enumerate(candidate) if j not in used_c
    )
    aligned = numerator / denominator if denominator else 0.0
    if len(query) == len(candidate):
        return aligned
    joined = Indel.normalized_similarity("".join(query), "".join(candidate))
    return max(aligned, _JOINED_DISCOUNT * joined)
