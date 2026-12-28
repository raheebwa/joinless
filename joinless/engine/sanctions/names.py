# SPDX-License-Identifier: MIT
"""Turns a name into tokens that survive transliteration, and compares two tokens.

Every token has a folded spelling, where the usual romanisation choices (y/i/j, ou/u,
kh/h, q/k, doubled letters) are already equal, and its bones, the consonants alone. Arabic
script writes few vowels, so a name read from it has only bones to compare.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import NamedTuple

from rapidfuzz.distance import OSA

from joinless.engine.sanctions import words
from joinless.engine.sanctions.parties import Kind


class Token(NamedTuple):
    """One word of a name. ``bare`` marks a word read from a script without vowels."""

    word: str
    text: str
    bones: str
    bare: bool = False


_CYRILLIC = {
    "а": "a", "б": "b", "в": "v", "г": "g", "ґ": "g", "д": "d", "е": "e", "ё": "e",
    "є": "e", "ж": "zh", "з": "z", "и": "i", "і": "i", "ї": "i", "й": "i", "к": "k",
    "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t",
    "у": "u", "ў": "v", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "ә": "a", "ғ": "g", "қ": "k", "ң": "n", "ө": "o", "ұ": "u", "ү": "u", "һ": "h",
    "ј": "j", "љ": "lj", "њ": "nj", "ћ": "c", "ђ": "dj", "џ": "dz",
}  # fmt: skip
_ARABIC = {
    "ا": "a", "أ": "a", "إ": "a", "آ": "a", "ٱ": "a", "ب": "b", "پ": "p", "ت": "t",
    "ث": "t", "ج": "j", "چ": "ch", "ح": "h", "خ": "kh", "د": "d", "ذ": "d", "ر": "r",
    "ز": "z", "ژ": "zh", "س": "s", "ش": "sh", "ص": "s", "ض": "d", "ط": "t", "ظ": "z",
    "ع": "a", "غ": "gh", "ف": "f", "ق": "k", "ك": "k", "ک": "k", "گ": "g", "ل": "l",
    "م": "m", "ن": "n", "ه": "h", "ة": "", "و": "u", "ي": "i", "ی": "i", "ى": "a",
    "ئ": "i", "ؤ": "u", "ء": "",
    # Persian, Urdu, Pashto and Kurdish
    "ھ": "h", "ہ": "h", "ە": "a", "ں": "n", "ڼ": "n", "ے": "i", "ې": "i", "ۍ": "i",
    "ڈ": "d", "ډ": "d", "ٹ": "t", "ټ": "t", "ڑ": "r", "ړ": "r", "ځ": "z", "څ": "ts",
    "ږ": "zh", "ښ": "sh", "ګ": "g", "ڤ": "v", "ۆ": "u", "ۏ": "v", "ۇ": "u", "ێ": "i",
    "ڕ": "r", "ڵ": "l",
}  # fmt: skip
_LETTERS = str.maketrans(
    {
        **_CYRILLIC,
        "ı": "i",
        "ß": "ss",
        "ø": "o",
        "ł": "l",
        "đ": "d",
        "æ": "ae",
        "œ": "oe",
        "ħ": "h",
        "ŧ": "t",
        "ŋ": "n",
        "ĸ": "k",
    }
    | {"ð": "d", "þ": "th", "ə": "a", "š": "sh", "ş": "sh", "č": "ch", "ž": "zh"}
)
_ARABIC_LETTERS = str.maketrans(_ARABIC)

# Applied in order to a lower-case Latin word.
_FOLDS = [
    (re.compile(pattern), replacement)
    for pattern, replacement in (
        (r"schtsch|sjtj|shch", "S"),
        (r"tsch|tch|ch|tj", "C"),
        (r"sch|sh|sj", "S"),
        (r"dzh|^dj", "j"),
        (r"zh|zj", "z"),
        (r"kh|gh(?=[aeiou])|q", "K"),
        (r"ph", "f"),
        (r"th", "t"),
        (r"dh", "d"),
        (r"ck|c(?![eiy])", "k"),
        (r"tz|ts", "c"),
        (r"x", "ks"),
        (r"w", "v"),
        (r"[yj]", "i"),
        (r"ou|oo", "u"),
        (r"ee", "i"),
        (r"K", "k"),
        (r"(.)\1+", r"\1"),
        (r"^ie", "e"),
        (r"(?<=..)h$", ""),
    )
]
_ARABIC_BLOCK = re.compile(r"[\u0600-\u06ff]")
_WORD = re.compile(r"[^\W_]+")
_INITIALS = re.compile(r"\b(?:[^\W\d_]\.[ ]?){2,}")

_PARTICLES = words.ARTICLES | frozenset(words.PARTICLES.split())
_SHIP_PREFIXES = frozenset({"mv", "mt", "the", "of"})
_MEANINGS = {
    stem: tuple(meaning.split())
    for stem, _, meaning in (
        line.partition("=") for line in words.MEANINGS.strip().splitlines()
    )
}
# Place names decline: Omsk plant is Omskii zavod in one list and Omskoe in another.
_DECLINED = re.compile("(?<=..)sk(?:ii?|oi|aia|oe|ogo)$")
_LONGEST_STEM = max(map(len, _MEANINGS))


def _latin(text: str) -> str:
    text = re.sub("[ьъ]е", "ие", unicodedata.normalize("NFC", text).casefold())
    text = text.translate(_LETTERS)
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


@lru_cache(maxsize=200_000)
def _folded(word: str) -> str:
    for pattern, replacement in _FOLDS:
        word = pattern.sub(replacement, word)
    return word


@lru_cache(maxsize=200_000)
def _token(word: str) -> Token:
    if _ARABIC_BLOCK.search(word):
        if word.startswith("ال") and len(word) > 4:  # the article
            word = word[2:]
        return Token(
            word, word, _bones(_folded(word.translate(_ARABIC_LETTERS))), bare=True
        )
    text = _folded(word)
    return Token(word, text, _bones(text))


def _bones(text: str) -> str:
    """The consonants, with a leading vowel kept only as the fact that there was one."""
    rest = re.sub("[aeiou]", "", text)
    return f"A{rest}" if text[:1] in tuple("aeiou") else rest


def _folded_words(text: str) -> frozenset[str]:
    return frozenset(map(_folded, text.split()))


_COMMON = _folded_words(words.COMMON_NAMES)
_FORMS = _folded_words(words.LEGAL_FORMS)
_STOCK_FORMS = _folded_words(words.STOCK_FORMS)
_LIMITED_FORMS = _folded_words(words.LIMITED_FORMS)
_TITLES = _folded_words(words.TITLES)
_GROUPS: dict[str, frozenset[int]] = {}
for _number, _group in enumerate(words.VARIANTS.strip().splitlines()):
    for _key in _folded_words(_group):
        _GROUPS[_key] = _GROUPS.get(_key, frozenset()) | {_number}


def tokens(name: str, kind: Kind) -> tuple[Token, ...]:
    """The parts of a name that carry identity, without particles, titles or legal forms.

    Du, Di and Le are particles in one language and surnames in another, so they go only
    when two other parts remain. A name made of nothing else keeps every word.
    """
    text = _INITIALS.sub(lambda run: re.sub(r"[. ]", "", run[0]) + " ", _cleaned(name))
    text = re.sub(r"\bM/([VT])\b", r"M\1", text)
    parts = [
        part for word in _WORD.findall(text) for part in _WORD.findall(_latin(word))
    ]
    if kind is Kind.PERSON:
        parts = _joined_abd(parts)
    known = [_token(word) for word in parts]
    if kind is Kind.ORGANISATION:
        known = [part for token in known for part in _translated(token)]
    kept = [token for token in known if not _is_noise(token, kind)]
    if kind is Kind.PERSON and len(kept) < 2:
        kept = [token for token in known if token.word not in words.ARTICLES]
    return tuple(kept or known)


def letters_of(name: str) -> list[str]:
    """The words of a name in lower-case Latin letters where its script allows it."""
    return [
        part
        for word in _WORD.findall(_cleaned(name))
        for part in _WORD.findall(_latin(word))
    ]


def unread_scripts(name: str) -> list[str]:
    """The scripts of the letters that have no Latin reading here."""
    letters = "".join(letters_of(name)).translate(_ARABIC_LETTERS).lower()
    found = [
        unicodedata.name(char, "UNKNOWN").split()[0]
        for char in letters
        if char.isalpha() and not "a" <= char <= "z"
    ]
    return [
        "Chinese" if script == "CJK" else script.title()
        for script in dict.fromkeys(found)
    ]


def _cleaned(text: str) -> str:
    """Drops marks that are not letters, and the spaces inside a Chinese name."""
    text = re.sub(
        r"['’‘`ʼʻʿʾ´ʹʺ\u0640\u200b-\u200f]", "", unicodedata.normalize("NFC", text)
    )
    text = "".join(char for char in text if not unicodedata.combining(char))
    return re.sub(r"(?<=[\u3400-\u9fff]) +(?=[\u3400-\u9fff])", "", text)


def _joined_abd(parts: list[str]) -> list[str]:
    """Writes Abd al-Rahman, Abdul Rahman and Abdulrahman as one word."""
    joined: list[str] = []
    waiting = ""
    for word in parts:
        if word in {"abd", "abdul", "abdel", "abdal", "abdoul", "abdur", "عبد"}:
            waiting = word[:3]
        elif not (waiting and word in _PARTICLES):
            word = re.sub(
                r"^abd[aeou]+(?:l|r(?=r))(?!l?ah$)(?=.{3})", "abd", waiting + word
            )
            joined.append(re.sub("^عبدال(?=..)", "عبد", word))
            waiting = ""
    return [*joined, waiting] if waiting else joined


def _is_noise(token: Token, kind: Kind) -> bool:
    if kind is Kind.VESSEL:
        return token.word in _SHIP_PREFIXES
    if token.word in _PARTICLES:
        return True
    if kind is Kind.PERSON:
        return token.text in _TITLES
    return token.text in _FORMS or token.text.startswith(words.LEGAL_FORM_STEMS)


def _translated(token: Token) -> tuple[Token, ...]:
    """The English words a Russian company word stands for, or the word itself."""
    if token.bare:
        return (token,)
    if token.text in _MEANINGS:
        meaning = _MEANINGS[token.text]
    else:
        stems = (
            token.text[:size]
            for size in range(min(len(token.text), _LONGEST_STEM), 3, -1)
        )
        meaning = next((_MEANINGS[stem] for stem in stems if stem in _MEANINGS), ())
    if meaning:
        return tuple(_token(word)._replace(word=token.word) for word in meaning)
    text = _DECLINED.sub("sk", token.text)
    return (token._replace(text=text, bones=_bones(text)),)


def is_stock_company(name: str) -> bool | None:
    """Whether a company issues shares, or None when its name does not say.

    One name with two legal forms is often two companies.
    """
    found = {
        _token(part).text for word in _WORD.findall(name) for part in [_latin(word)]
    }
    if found & _STOCK_FORMS or any(word.startswith("akcionern") for word in found):
        return True
    if found & _LIMITED_FORMS or any(word.startswith("ograniCen") for word in found):
        return False
    return None


def joined(first: Token, second: Token) -> Token:
    """Two neighbouring words read as one, for names spaced differently."""
    return _token(first.word + second.word)


def is_common(token: Token) -> bool:
    """Whether a word is a widespread personal name somewhere in the world.

    The lists themselves say how common a name is among listed people, which says nothing
    about names such as Smith. A short Chinese name is common whatever its characters.
    """
    return token.text in _COMMON or (
        len(token.word) <= 3 and "\u3400" <= token.word[0] <= "\u9fff"
    )


def variant_groups(token: Token) -> frozenset[int]:
    """The groups of equivalent spellings a word belongs to."""
    return _GROUPS.get(token.text, frozenset())


@lru_cache(maxsize=500_000)
def likeness(left: Token, right: Token) -> float:
    """How alike two words are, 0 to 1. Numbers are equal or they are not."""
    if left.text == right.text:
        return 1.0
    if any(char.isdigit() for char in left.text + right.text):
        return 0.0
    if len(left.text) == 1 or len(right.text) == 1:
        return 0.8 if left.text[0] == right.text[0] else 0.0
    if variant_groups(left) & variant_groups(right):
        return 0.95
    if left.text.startswith("abd") and right.text.startswith("abd"):
        # Abdulmalik and Abdulkhaliq differ in the only part that tells them apart.
        left, right = _without_abd(left), _without_abd(right)
    bones = OSA.normalized_similarity(left.bones, right.bones)
    if left.bare != right.bare:
        return 0.9 * bones
    alike = _spelling_likeness(left, right, bones)
    # A slip on the first letter is rare; Malik and Khaliq differ there.
    return alike if left.text[0] == right.text[0] else 0.92 * alike


def _without_abd(token: Token) -> Token:
    text = token.text[3:] or token.text
    return Token(token.word, text, _bones(text))


def _spelling_likeness(left: Token, right: Token, bones: float) -> float:
    text = OSA.normalized_similarity(left.text, right.text)
    if min(len(left.text), len(right.text)) <= 3:
        return 0.9 * text  # one letter is most of a short name
    if min(len(left.bones), len(right.bones)) < 3 or left.bare:
        return text
    return max(text, 0.4 * text + 0.6 * bones)
