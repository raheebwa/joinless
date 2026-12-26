# SPDX-License-Identifier: MIT
"""Product words and units written in other languages meet their English form."""

from __future__ import annotations

import pytest

from joinless.engine.lexicon import canonical


@pytest.mark.parametrize(
    ("french", "english"),
    [
        ("Disque Dur SEAGATE IronWolf - 6 To", "Seagate IronWolf 6TB hard drive"),
        ("Mémoire DDR3 8 Go", "DDR3 memory 8GB"),
        ("Festplatte 4TB schwarz", "hard drive 4TB black"),
    ],
)
def test_the_same_product_described_in_another_language_shares_its_words(
    french: str, english: str
) -> None:
    assert set(canonical(french).split()) >= set(canonical(english).split()) - {
        "seagate",
        "ironwolf",
    }


def test_capacity_in_octets_reads_as_bytes_only_after_a_number() -> None:
    assert canonical("500 Go SSD") == canonical("500GB SSD")
    assert "tb" not in canonical("ready to go").split()
    assert canonical("Go Pro to go") == "go pro to go"


def test_inch_marks_and_words_read_as_inches() -> None:
    assert canonical('Privacy filter 27"') == canonical("privacy filter 27 inch")
    assert canonical("Monitor 24 Zoll") == canonical("monitor 24 inch")


def test_words_are_only_replaced_whole() -> None:
    # "rot" (German red) inside "rotor", "uhr" inside "uhrwerk" stay as written.
    assert canonical("rotor uhrwerk") == "rotor uhrwerk"
    assert canonical("Tinte rot") == "ink red"


def test_text_with_nothing_to_translate_is_only_normalised() -> None:
    assert canonical("  Café-Olé DSC/W120 ") == "cafe ole dsc w120"
