# SPDX-License-Identifier: MIT
"""What may be asked, and what of it cannot be compared."""

from __future__ import annotations

from joinless.engine.sanctions.countries import country_code
from joinless.engine.sanctions.names import letters_of, unread_scripts
from joinless.engine.sanctions.parties import Party, identifier_codes, parse_birth

# Above anything on the lists (245 letters, 34 words, words of 36), and small enough that
# one request stays cheap.
_LONGEST_TEXT = 500
_LONGEST_WORD = 100
_MOST_WORDS = 60
_MOST_WORDS_IN_ALL = 600
_MOST_VALUES = 50


class Unscreenable(ValueError):
    """A party that cannot be compared. The message quotes nothing, so it can be logged."""


def unread(party: Party) -> list[str]:
    """What the party holds that was not compared, for a reader who sees no hit."""
    names = " ".join((party.name, *party.aliases))
    lines = [
        f"{script} letters cannot be put into Latin ones, so they were compared only "
        f"with names listed in {script}"
        for script in unread_scripts(names)
    ]
    if party.birth and not parse_birth(party.birth):
        lines.append(
            f'birth "{party.birth}" was not understood, so it was not compared'
        )
    lines += [
        f'country "{country}" was not recognised, so it was not compared'
        for country in party.countries
        if not country_code(country)
    ]
    lines += [
        f'identifier "{text}" is too short to look up'
        for text in party.identifiers
        if not identifier_codes(text)
    ]
    return lines


def refuse_unscreenable(party: Party) -> None:
    names = (party.name, *party.aliases)
    for texts, what in (
        (names, "a name"),
        ((party.birth,), "a birth"),
        (party.countries, "a country"),
        (party.identifiers, "an identifier"),
    ):
        if any(len(text) > _LONGEST_TEXT for text in texts):
            raise Unscreenable(f"{what} may hold at most {_LONGEST_TEXT} characters")
    for values, what in (
        (party.aliases, "aliases"),
        (party.countries, "countries"),
        (party.identifiers, "identifiers"),
    ):
        if len(values) > _MOST_VALUES:
            raise Unscreenable(f"a party may have at most {_MOST_VALUES} {what}")
    in_all = 0
    for name in names:
        words = letters_of(name)
        in_all += len(words)
        if in_all > _MOST_WORDS_IN_ALL:
            raise Unscreenable(
                f"a party's names may hold at most {_MOST_WORDS_IN_ALL} words in all"
            )
        if not any(char.isalpha() for word in words for char in word):
            raise Unscreenable("a name holds no letters, so nothing can be compared")
        if len(words) > _MOST_WORDS:
            raise Unscreenable(f"a name may hold at most {_MOST_WORDS} words")
        if max(map(len, words)) > _LONGEST_WORD:
            raise Unscreenable(
                f"a word of a name may hold at most {_LONGEST_WORD} letters"
            )
