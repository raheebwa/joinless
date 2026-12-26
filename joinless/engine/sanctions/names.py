# SPDX-License-Identifier: MIT
"""Person and organisation names: normalised tokens, phonetic keys, similarity.

**Normalisation** (:func:`name_tokens`): any script is transliterated to Latin
letters with ``anyascii`` (ISC licence), except Arabic script, whose letters are
written so the long vowels survive (alif ``a``, waw ``u``, yeh ``i``, ``w`` and ``y``
at the start of a word), and each Han character or Hangul syllable is kept a word of
its own (one syllable of a name); case and diacritics are folded, apostrophes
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
``tch``/``ch``, ``dh``/``d``, ``qu`` before a vowel/``kv`` ...; a Belarusian final
``-au``/``-ou`` reads as Russian ``-ov``), then vowels after the first letter are
dropped, any initial vowel is written ``a``, doubled letters collapse, a final ``h``
goes and a final ``f`` is read as ``v``. So *Mohammed*, *Muhammad* and *Mohamad* share
a key, as do *Yevgeny* and *Evgeniy*, and *Marshalau* and *Marshalov*. It is not
Double Metaphone: it is smaller, and built for transliteration variants rather than
English spelling. The **coarse key** (:func:`coarse_key`) also merges voicing pairs
(``b``/``p``, ``d``/``t`` ...) and ``g``/``h``/``kh``/``ch``/``j``/``k``, for Korean
romanisations (*Jong*/*Chong*) and Belarusian or Ukrainian *h* for Russian *g*.

**Given names** that sound alike in no spelling (Belarusian *Aleh*, Russian *Oleg*;
*Uladzimir*, *Volodymyr*, *Vladimir*; *Siarhei*, *Sergey* ...) are listed in a small
table of equivalents, which also reads the stem of a patronymic (*Uladzimiravich*,
*Vladimirovich*).

**Similarity** (:func:`compare`, :func:`name_similarity`): the tokens of the two
names are aligned one to one, best pairs first, ignoring word order. A token may also
align with two or three adjacent tokens of the other name written as one word
(*Abdelghaffar* with *Abdul Ghaffar*, *Jamaleddine* with *Jamal al Din*), at 0.97 of
their similarity. A token pair scores its Jaro-Winkler similarity, at least 0.95 for
equivalent given names, 0.88 when the phonetic keys agree and 0.86 when only the
coarse keys of two letters or more do, 0.8 when one token of four letters or more
ends the other (*Kader*, *Abdelkader*), 0.9 when one token is the other's initial,
and 1 when equal; pairs under 0.7 are left unaligned. The name score is the weighted
mean over aligned pairs, where each token left unaligned adds a share of its weight
to the denominator: 0.35 for a token of the query, 0.2 for a token of the listed name
(the second argument), because a name as given to a business often omits middle
names the list records. A surname alone is still weak evidence. Particles (``al``,
``bin``, ``van`` ...) and East Slavic patronymics (*-ovich*, *-evna* ...) weigh 0.3 of
a token. When the two names have different numbers of tokens, their concatenations
are also compared (Indel similarity, times 0.95). A one-word name that is the other's
**acronym** (its initials, with or without minor words such as *of* and *the*) scores
at least 0.85. :class:`Comparison` keeps the evidence behind the score, which the
fitted scorer (:mod:`joinless.engine.sanctions.scorer`) reads.

:func:`quick_similarity` is the same alignment without compounds, acronyms or the
given-name and coarse equivalences; it is cheaper, and ranks the candidates that are
then compared in full.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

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
                "sa de cv",
                "s a de c v",
                "s de rl de cv",
                "s de r l de c v",
                "sal",
                "s a l",
                "dmcc",
                "ptc",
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
    r"^[a-z]{3,}(?:ovich|evich|yevich|ievich|ich|ych|ovna|evna|yevna|ievna|ichna"
    r"|ivna|auna|euna)$"
)
_MIN_ALIGNED = 0.7
_PHONETIC_FLOOR = 0.88
_COARSE_FLOOR = 0.86
_SUFFIX_SCORE = 0.8
_MIN_SUFFIX = 4
_GIVEN_NAME_SCORE = 0.95
_INITIAL_SCORE = 0.9
_JOINED_DISCOUNT = 0.95
_SPAN_DISCOUNT = 0.97
_SPAN_PREFERENCE = 0.05
_MAX_SPAN = 3
_ACRONYM_SCORE = 0.85
# Belarusian and Ukrainian spellings: a final -au/-ou is Russian -ov
# (Marshalau, Petrou), as is -au-/-ou- before ts (Shautsou, Shevtsov).
_BELARUSIAN_OV = re.compile(r"(?<=[a-z]{3})[ao]u$")
_BELARUSIAN_V = re.compile(r"(?<=[aeo])u(?=ts)")
_QU = re.compile(r"qu(?=[aeio])")
_COARSE = str.maketrans("cjhgbdvwzq", "kkkkptffsk")
_ACRONYM_SKIP = frozenset({"and", "of", "the", "for", "de", "la", "y", "i", "e", "et"})

# Spellings of one given name in neighbouring languages that letters and sounds
# alone do not bring together (Belarusian, Ukrainian and Russian forms above all);
# the first of each group is its canonical form.
_GIVEN_NAME_GROUPS: tuple[tuple[str, ...], ...] = (
    (
        "aleksandr",
        "alexander",
        "aleksander",
        "alexandr",
        "oleksandr",
        "aliaksandr",
        "alyaksandr",
        "aleksandar",
        "alexandre",
        "alessandro",
        "alejandro",
    ),
    (
        "aleksey",
        "alexey",
        "aleksei",
        "alexei",
        "oleksiy",
        "oleksii",
        "aliaksei",
        "alyaksey",
        "aleksiy",
    ),
    ("andrey", "andrei", "andriy", "andrii", "andrej", "andrzej", "andrew"),
    ("anatoly", "anatoliy", "anatolii", "anatoli", "anatol"),
    (
        "dmitry",
        "dmitriy",
        "dmitri",
        "dmitrii",
        "dmytro",
        "dzmitry",
        "dzmitriy",
        "dimitri",
        "dimitry",
    ),
    (
        "yevgeny",
        "evgeny",
        "yevgeniy",
        "evgeniy",
        "evgenii",
        "yevgenii",
        "yevhen",
        "yevheniy",
        "yevhenii",
        "ievgen",
        "yauhen",
        "yauheni",
        "evgen",
        "evgenij",
    ),
    ("georgy", "georgiy", "georgii", "heorhiy", "heorhii", "georgi"),
    ("grigory", "grigoriy", "grigorii", "hryhoriy", "hryhorii", "ryhor", "grigori"),
    ("igor", "ihor", "ihar"),
    ("mikhail", "mykhailo", "mikhailo", "mikhal", "michail", "mikhas"),
    ("nikolay", "nikolai", "mykola", "mikalai", "mikalay", "nicolae", "nikola"),
    ("oleg", "aleh", "oleh"),
    ("pavel", "pavlo", "paval", "pavol", "pawel"),
    ("pyotr", "petr", "petro", "piotr", "piatro", "pyatro", "petar", "pyotor"),
    (
        "sergey",
        "sergei",
        "serhiy",
        "serhii",
        "siarhei",
        "siarhey",
        "sergii",
        "serguei",
        "sergiy",
        "serge",
    ),
    (
        "vladimir",
        "volodymyr",
        "uladzimir",
        "uladzimer",
        "vladimer",
        "wladimir",
        "vladymyr",
    ),
    ("viktor", "victor", "viktar", "wiktor"),
    ("vasily", "vasiliy", "vasilii", "vasili", "vasyl", "vasil", "vasilij"),
    ("yury", "yuri", "yuriy", "yurii", "iurii", "yurij", "jury", "juri", "yurie"),
    ("vitaly", "vitaliy", "vitalii", "vitali", "vital"),
    (
        "konstantin",
        "kostiantyn",
        "kostyantyn",
        "kanstantsin",
        "konstiantyn",
        "constantin",
    ),
    ("leonid", "leanid"),
    ("valery", "valeriy", "valerii", "valeri", "valer"),
    ("yaroslav", "jaroslav", "yaraslau", "iaroslav"),
    ("maksim", "maxim", "maksym", "maksimilian"),
    ("tatyana", "tatiana", "tetiana", "tatsiana", "tetyana"),
    ("natalya", "natalia", "nataliya", "natallia", "nataliia"),
    ("yelena", "elena", "olena", "alena", "alyona", "helena"),
    ("olga", "olha", "volha"),
    (
        "yekaterina",
        "ekaterina",
        "kateryna",
        "katsiaryna",
        "katsyaryna",
        "katerina",
        "katarina",
    ),
    ("vyacheslav", "viacheslav", "viacheslau", "viachaslau", "vjaceslav"),
    ("irina", "iryna", "iryna"),
    ("svetlana", "sviatlana", "svitlana"),
    ("lyudmila", "ludmila", "liudmyla", "liudmila", "lyudmyla"),
    (
        "yusuf",
        "yousef",
        "youssef",
        "yousif",
        "youcef",
        "yousuf",
        "yosef",
        "joseph",
        "jusuf",
        "yussuf",
    ),
    ("ibrahim", "ebrahim", "ibraheem", "brahim", "abraham"),
    ("ismail", "ismael", "esmail", "ismayil"),
    ("uthman", "othman", "osman", "usman", "outhmane"),
)
_GIVEN_NAMES = {name: group[0] for group in _GIVEN_NAME_GROUPS for name in group}
_PATRONYMIC_SUFFIX = re.compile(
    r"^([a-z]{3,}?)(?:ievich|yevich|aevich|evich|ovich|avich|ovych|evych|ievna|"
    r"yevna|aevna|evna|ovna|avna|ivna|ichna|auna|euna)$"
)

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


# Arabic-script letters, written so the vowels they carry survive: anyascii drops
# alif and writes waw and yeh as consonants, so "nwr" would never meet "Nur".
_ARABIC = str.maketrans(
    {
        **dict.fromkeys("\u0621\u0640", ""),  # hamza, tatweel
        **dict.fromkeys("\u0622\u0623\u0625\u0627\u0649\u0629\u0639", "a"),
        "\u0624": "u",
        "\u0626": "i",
        "\u0628": "b",
        "\u062a": "t",
        "\u062b": "th",
        "\u062c": "j",
        "\u062d": "h",
        "\u062e": "kh",
        "\u062f": "d",
        "\u0630": "dh",
        "\u0631": "r",
        "\u0632": "z",
        "\u0633": "s",
        "\u0634": "sh",
        "\u0635": "s",
        "\u0636": "d",
        "\u0637": "t",
        "\u0638": "z",
        "\u063a": "gh",
        "\u0641": "f",
        "\u0642": "q",
        "\u0643": "k",
        "\u0644": "l",
        "\u0645": "m",
        "\u0646": "n",
        "\u0647": "h",
        "\u0648": "u",
        "\u064a": "i",
        "\u06cc": "i",  # Persian yeh
        "\u06a9": "k",  # keheh
        "\u06af": "g",
        "\u067e": "p",
        "\u0686": "ch",
        "\u0698": "zh",
        **dict.fromkeys(map(chr, range(0x064B, 0x0653)), ""),  # harakat
    }
)
# Word-initial waw and yeh are consonants.
_ARABIC_INITIAL = re.compile(r"(?<![\u0600-\u06ff])([\u0648\u064a\u06cc])")
# A Han character or Hangul syllable is one syllable of a name: keep it a word.
_SYLLABIC = re.compile(r"([\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7a3])")


def _fold(value: str) -> list[str]:
    value = unicodedata.normalize("NFKC", value)
    value = _ARABIC_INITIAL.sub(
        lambda m: "w" if m.group(1) == "\u0648" else "y", value
    ).translate(_ARABIC)
    value = _SYLLABIC.sub(r" \1 ", value)
    latin = anyascii(value).casefold()
    latin = _APOSTROPHES.sub("", latin).replace("&", " and ")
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
    s = _BELARUSIAN_V.sub("v", _BELARUSIAN_OV.sub("ov", s))
    s = _QU.sub("kv", s)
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


@lru_cache(maxsize=1 << 18)
def coarse_key(token: str) -> str:
    """The phonetic key with voicing and romanisation differences merged.

    ``b``/``p``, ``d``/``t``, ``v``/``f`` and ``z``/``s`` are one letter, as are
    ``g``, ``h``, ``kh``, ``ch``, ``j`` and ``k`` (Korean *Jong*/*Chong*,
    Belarusian *Haidukevich* for Russian *Gaidukevich*). Coarser than
    :func:`phonetic_key`, so it is weaker evidence.
    """
    key = phonetic_key(token).translate(_COARSE)
    out: list[str] = []
    for c in key:
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)


@lru_cache(maxsize=1 << 18)
def _given_name(token: str) -> str | None:
    if token in _GIVEN_NAMES:
        return _GIVEN_NAMES[token]
    match = _PATRONYMIC_SUFFIX.match(token)
    if match is None:
        return None
    stem = match.group(1)
    for guess in (stem, stem + "i", stem + "y", stem + "o", stem + "a"):
        if guess in _GIVEN_NAMES:
            return _GIVEN_NAMES[guess] + "/"
    return None


def acronyms(tokens: Sequence[str]) -> set[str]:
    """The initials of a name of two words or more, with and without minor words."""
    if len(tokens) < 2:
        return set()
    major = [t for t in tokens if t not in _ACRONYM_SKIP and t not in _PARTICLES]
    found = {"".join(t[0] for t in tokens)}
    if len(major) >= 2:
        found.add("".join(t[0] for t in major))
    return found


def as_acronym(tokens: Sequence[str]) -> str | None:
    """The letters a name would be as an acronym: one short word, or initials."""
    if len(tokens) == 1 and 2 <= len(tokens[0]) <= 8 and tokens[0].isalpha():
        return tokens[0]
    if len(tokens) >= 2 and all(len(t) == 1 for t in tokens):
        return "".join(tokens)
    return None


@lru_cache(maxsize=1 << 20)
def _token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(a) == 1 or len(b) == 1:
        return _INITIAL_SCORE if a[0] == b[0] else 0.0
    score = JaroWinkler.normalized_similarity(a, b)
    if score >= _GIVEN_NAME_SCORE:
        return score
    given = _given_name(a)
    if given is not None and given == _given_name(b):
        return _GIVEN_NAME_SCORE
    if score < _PHONETIC_FLOOR:
        pa, pb = phonetic_key(a), phonetic_key(b)
        if pa == pb:
            return _PHONETIC_FLOOR
        ca = coarse_key(a)
        if len(ca) >= 2 and ca == coarse_key(b):
            score = max(score, _COARSE_FLOOR)
    short, long = (a, b) if len(a) < len(b) else (b, a)
    if len(short) >= _MIN_SUFFIX and long.endswith(short):
        score = max(score, _SUFFIX_SCORE)
    return score


def _default_weight(token: str) -> float:
    return 1.0


def _spans(tokens: Sequence[str]) -> list[tuple[int, int, str]]:
    return [
        (i, n, "".join(tokens[i : i + n]))
        for i in range(len(tokens))
        for n in range(1, _MAX_SPAN + 1)
        if i + n <= len(tokens)
    ]


@dataclass(frozen=True, slots=True)
class Comparison:
    """How two names compare: the score, and the evidence behind it.

    ``score`` is the name similarity of the module docstring. The rest describe the
    alignment: the weighted share of each name's tokens that were aligned, the weakest
    aligned pair that is not a particle or patronymic, the heaviest token left
    unaligned on each side, the token counts, the share of aligned pairs that are
    exact, the similarity of the two names written as one word, whether one name is
    the other's acronym, the letters (Indel similarity) and length of the weakest
    pair, the mean similarity of the aligned pairs, and the weight of the rarest
    aligned token.
    """

    score: float
    query_coverage: float
    listed_coverage: float
    weakest_pair: float
    query_unaligned: float
    listed_unaligned: float
    query_tokens: int
    listed_tokens: int
    exact_share: float
    joined: float
    aligned_weight: float
    acronym: bool
    weakest_letters: float
    weakest_length: int
    mean_pair: float
    rarest_aligned: float

    FEATURES: ClassVar[tuple[str, ...]] = (
        "score",
        "query_coverage",
        "listed_coverage",
        "weakest_pair",
        "query_unaligned",
        "listed_unaligned",
        "query_tokens",
        "listed_tokens",
        "exact_share",
        "joined",
        "aligned_weight",
        "acronym",
        "weakest_letters",
        "weakest_length",
        "mean_pair",
        "rarest_aligned",
    )

    def features(self) -> tuple[float, ...]:
        """The fields named in :attr:`FEATURES`, as numbers."""
        return (
            self.score,
            self.query_coverage,
            self.listed_coverage,
            self.weakest_pair,
            self.query_unaligned,
            self.listed_unaligned,
            float(self.query_tokens),
            float(self.listed_tokens),
            self.exact_share,
            self.joined,
            self.aligned_weight,
            float(self.acronym),
            self.weakest_letters,
            float(self.weakest_length),
            self.mean_pair,
            self.rarest_aligned,
        )


_NOTHING = Comparison(
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0.0, False, 0.0, 0, 0.0, 0.0
)


def compare(
    query: Sequence[str],
    candidate: Sequence[str],
    weight: Callable[[str], float] = _default_weight,
) -> Comparison:
    """Align two token sequences and describe the result (see the module docstring)."""
    if not query or not candidate:
        return _NOTHING

    def minor(token: str) -> bool:
        return token in _PARTICLES or _PATRONYMIC.match(token) is not None

    def w(token: str) -> float:
        return weight(token) * (_PARTICLE_WEIGHT if minor(token) else 1.0)

    cells = []
    for i, n, a in _spans(query):
        for j, m, b in _spans(candidate):
            if n > 1 and m > 1:
                continue
            score = _token_similarity(a, b)
            if n > 1 or m > 1:
                score *= _SPAN_DISCOUNT
            if score >= _MIN_ALIGNED:
                # A pair covering more tokens goes first when nearly as alike, so
                # "jamaleddine" takes "jamal al din" rather than "jamal" alone.
                cells.append(
                    (score + _SPAN_PREFERENCE * (n + m - 2), score, i, n, j, m)
                )
    cells.sort(reverse=True)
    used_q = [False] * len(query)
    used_c = [False] * len(candidate)
    numerator = denominator = 0.0
    weakest = weakest_letters = 1.0
    weakest_length = 0
    rarest = 0.0
    pairs = major_pairs = exact = 0
    for _, score, i, n, j, m in cells:
        if any(used_q[i : i + n]) or any(used_c[j : j + m]):
            continue
        for k in range(i, i + n):
            used_q[k] = True
        for k in range(j, j + m):
            used_c[k] = True
        q_part, c_part = query[i : i + n], candidate[j : j + m]
        pair_weight = (sum(map(w, q_part)) + sum(map(w, c_part))) / 2
        numerator += score * pair_weight
        denominator += pair_weight
        pairs += 1
        exact += score == 1.0
        if not all(minor(t) for t in (*q_part, *c_part)):
            major_pairs += 1
            rarest = max(rarest, *map(w, q_part), *map(w, c_part))
            if score < weakest or major_pairs == 1:
                a, b = "".join(q_part), "".join(c_part)
                weakest = score
                weakest_letters = Indel.normalized_similarity(a, b)
                weakest_length = min(len(a), len(b))
    q_weights = [w(t) for t in query]
    c_weights = [w(t) for t in candidate]
    q_free = [x for x, used in zip(q_weights, used_q, strict=True) if not used]
    c_free = [x for x, used in zip(c_weights, used_c, strict=True) if not used]
    total = (
        denominator
        + _UNALIGNED_QUERY_COST * sum(q_free)
        + _UNALIGNED_LISTED_COST * sum(c_free)
    )
    score = numerator / total if denominator else 0.0
    joined = Indel.normalized_similarity("".join(query), "".join(candidate))
    if len(query) != len(candidate):
        score = max(score, _JOINED_DISCOUNT * joined)
    short_q, short_c = as_acronym(query), as_acronym(candidate)
    acronym = (short_q is not None and short_q in acronyms(candidate)) or (
        short_c is not None and short_c in acronyms(query)
    )
    if acronym:
        score = max(score, _ACRONYM_SCORE)
    return Comparison(
        score=score,
        query_coverage=1.0 - sum(q_free) / sum(q_weights),
        listed_coverage=1.0 - sum(c_free) / sum(c_weights),
        weakest_pair=weakest if major_pairs else 0.0,
        query_unaligned=max(q_free, default=0.0),
        listed_unaligned=max(c_free, default=0.0),
        query_tokens=len(query),
        listed_tokens=len(candidate),
        exact_share=exact / pairs if pairs else 0.0,
        joined=joined,
        aligned_weight=denominator,
        acronym=acronym,
        weakest_letters=weakest_letters if major_pairs else 0.0,
        weakest_length=weakest_length,
        mean_pair=numerator / denominator if denominator else 0.0,
        rarest_aligned=rarest,
    )


def name_similarity(
    query: Sequence[str],
    candidate: Sequence[str],
    weight: Callable[[str], float] = _default_weight,
) -> float:
    """How alike two token sequences are, in [0, 1] (see the module docstring)."""
    return compare(query, candidate, weight).score


def _quick_token_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if len(a) == 1 or len(b) == 1:
        return _INITIAL_SCORE if a[0] == b[0] else 0.0
    score = JaroWinkler.normalized_similarity(a, b)
    if score < _PHONETIC_FLOOR and phonetic_key(a) == phonetic_key(b):
        score = _PHONETIC_FLOOR
    return score


def quick_similarity(
    query: Sequence[str],
    candidate: Sequence[str],
    weight: Callable[[str], float] = _default_weight,
) -> float:
    """A cheaper :func:`name_similarity` for ranking many candidates: one token to
    one token, no compounds or acronyms, and no given-name or coarse equivalences."""
    if not query or not candidate:
        return 0.0

    def w(token: str) -> float:
        minor = token in _PARTICLES or _PATRONYMIC.match(token) is not None
        return weight(token) * (_PARTICLE_WEIGHT if minor else 1.0)

    cells = sorted(
        (
            (_quick_token_similarity(q, c), i, j)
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
