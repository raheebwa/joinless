# SPDX-License-Identifier: MIT
"""A small invented product catalogue for the engine's tests (ADR-0004: synthetic only).

Products come in families that share a brand, a noun and a capacity and differ only in
their model number, because that is the shape of the hard negatives in real product
matching: two listings that read almost the same and are different products. Each
product is listed once on the left and once on the right, the right copy reworded,
re-separated and partly missing fields, so a matcher has to read model numbers to tell
siblings apart.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

BRANDS = ("Varokin", "Quilmet", "Ostrelo", "Bentiqa", "Marvexo", "Zundrel")
NOUNS = ("camera", "router", "headphones", "drive", "monitor", "keyboard")
ADJECTIVES = ("compact", "wireless", "portable", "silver", "rugged", "slim", "quiet")


@dataclass(frozen=True)
class Catalogue:
    left: list[dict[str, object]]
    right: list[dict[str, object]]
    train: list[tuple[str, str, int]]
    valid: list[tuple[str, str, int]]
    test: list[tuple[str, str, int]]
    matches: list[tuple[str, str]]


def build_catalogue(
    n_families: int = 40, family_size: int = 3, seed: int = 7
) -> Catalogue:
    rng = random.Random(seed)
    left: list[dict[str, object]] = []
    right: list[dict[str, object]] = []
    families: list[list[int]] = []
    for f in range(n_families):
        brand = rng.choice(BRANDS)
        noun = rng.choice(NOUNS)
        prefix = "".join(rng.choice("ABCDEFGHKMNPRSTX") for _ in range(2))
        capacity = rng.choice((128, 256, 500, 1000))
        members = []
        used: set[int] = set()
        for _ in range(family_size):
            digits = rng.randrange(100, 999)
            while digits in used:
                digits = rng.randrange(100, 999)
            used.add(digits)
            i = len(left)
            members.append(i)
            code = f"{prefix}-{digits}"
            adjective = rng.choice(ADJECTIVES)
            price = round(rng.uniform(20, 900), 2)
            left.append(
                {
                    "id": f"L{i}",
                    "title": f"{brand} {code} {adjective} {noun} {capacity}GB",
                    "description": (
                        f"The {brand} {noun} {code} is a {adjective} {noun} with "
                        f"{capacity} GB of storage, family {f} edition, ideal for home "
                        "and office use with a two year warranty"
                    ),
                    "price": price,
                    "sku": f"{prefix}{digits}",
                    "category": noun,
                }
            )
            capacity_text = (
                f"{capacity / 1000:g} TB" if capacity >= 1000 else f"{capacity} GB"
            )
            right.append(
                {
                    "id": f"R{i}",
                    "title": (
                        f"{brand.upper()} {noun.title()} {code.replace('-', ' ')} "
                        f"{capacity_text}"
                    ),
                    "description": None
                    if rng.random() < 0.3
                    else f"{adjective} {noun} by {brand}, model {code}, {capacity_text}",
                    "price": f"${price * rng.uniform(0.95, 1.05):.2f}",
                    "sku": "" if rng.random() < 0.2 else f"{prefix}-{digits}",
                    "category": noun,
                }
            )
        families.append(members)

    labelled: list[tuple[str, str, int]] = []
    for members in families:
        for i in members:
            labelled.append((f"L{i}", f"R{i}", 1))
            for j in members:
                if j != i:
                    labelled.append((f"L{i}", f"R{j}", 0))
            other = rng.randrange(len(left))
            if other not in members:
                labelled.append((f"L{i}", f"R{other}", 0))
    order = list(range(len(families)))
    rng.shuffle(order)
    third = len(order) // 3
    split: dict[int, str] = {}
    for rank, family in enumerate(order):
        split[family] = (
            "train" if rank < third else "valid" if rank < 2 * third else "test"
        )
    family_of = {i: f for f, members in enumerate(families) for i in members}
    buckets: dict[str, list[tuple[str, str, int]]] = {
        "train": [],
        "valid": [],
        "test": [],
    }
    for pair in labelled:
        buckets[split[family_of[int(pair[0][1:])]]].append(pair)
    return Catalogue(
        left=left,
        right=right,
        train=buckets["train"],
        valid=buckets["valid"],
        test=buckets["test"],
        matches=[(f"L{i}", f"R{i}") for i in range(len(left))],
    )


@dataclass(frozen=True)
class Listings:
    """One table of shop listings, matched against itself."""

    records: list[dict[str, object]]
    train: list[tuple[str, str, int]]
    valid: list[tuple[str, str, int]]
    test: list[tuple[str, str, int]]


def build_listings(
    n_families: int = 12, family_size: int = 3, listings: int = 7, seed: int = 3
) -> Listings:
    """Products listed by many shops, in families of siblings told apart by one
    number; training labels some listings of every product, and validation and test
    pairs are between listings never labelled (the products are known, the listings
    are new)."""
    rng = random.Random(seed)
    records: list[dict[str, object]] = []
    products: list[list[str]] = []
    families: list[list[int]] = []
    for f in range(n_families):
        brand, noun = rng.choice(BRANDS), rng.choice(NOUNS)
        series = "".join(rng.choice("ABCDEFGHKMNPRSTX") for _ in range(2))
        sizes = rng.sample((8, 12, 16, 24, 32, 48, 64), family_size)
        members = []
        for size in sizes:
            ids = []
            for k in range(listings):
                words = [brand, series, f"{size}GB", noun, rng.choice(ADJECTIVES)]
                rng.shuffle(words)
                if rng.random() < 0.5:
                    words = [w.upper() for w in words]
                i = f"P{len(products)}-{k}"
                ids.append(i)
                records.append({"id": i, "title": " ".join(words), "shop": f"s{k}"})
            members.append(len(products))
            products.append(ids)
        families.append(members)

    def pairs(first: int, last: int) -> list[tuple[str, str, int]]:
        out = []
        for members in families:
            for p in members:
                ids = products[p][first:last]
                out += [(a, b, 1) for a in ids for b in ids if a < b]
                for q in members:
                    if q != p:
                        out.append((ids[0], products[q][first:last][-1], 0))
        return out

    return Listings(
        records=records,
        train=pairs(0, listings - 3),
        valid=pairs(listings - 3, listings - 1),
        test=[
            (products[p][-1], products[q][-2], int(p == q))
            for members in families
            for p in members
            for q in members
        ],
    )


EDITIONS = ("lite", "plus", "max", "mini", "pro", "air", "ultra", "neo")
FILLERS = tuple(f"{a}{b}" for a in ("zor", "vel", "pim", "dak") for b in "aeiouxyqrs")


@dataclass(frozen=True)
class Variants:
    left: list[dict[str, object]]
    right: list[dict[str, object]]
    train: list[tuple[str, str, int]]
    valid: list[tuple[str, str, int]]
    test: list[tuple[str, str, int]]


def build_variants(
    n_families: int = 60, family_size: int = 3, seed: int = 7
) -> Variants:
    """Products told apart by one edition word, in one free-text field.

    No model numbers: siblings read the same but for "lite" against "plus", and every
    listing carries three filler words of its own, so a match also has words the other
    side lacks. In whole tables a listing's sibling sits next to it and the closest
    listing is the match; in a short list the sibling may be the only listing there.
    """
    rng = random.Random(seed)
    left: list[dict[str, object]] = []
    right: list[dict[str, object]] = []
    families: list[list[int]] = []
    for _ in range(n_families):
        brand, noun = rng.choice(BRANDS), rng.choice(NOUNS)
        adjective = rng.choice(ADJECTIVES)
        members = []
        for edition in rng.sample(EDITIONS, family_size):
            i = len(left)
            members.append(i)
            mine, theirs = rng.sample(FILLERS, 3), rng.sample(FILLERS, 3)
            left.append(
                {
                    "id": f"L{i}",
                    "record": f"{brand} {adjective} {noun} {edition} {' '.join(mine)}",
                }
            )
            right.append(
                {
                    "id": f"R{i}",
                    "record": (
                        f"{noun} {edition} {brand.upper()} {adjective} "
                        f"{' '.join(theirs)}"
                    ),
                }
            )
        families.append(members)
    buckets: dict[str, list[tuple[str, str, int]]] = {
        "train": [],
        "valid": [],
        "test": [],
    }
    order = list(range(n_families))
    rng.shuffle(order)
    for rank, family in enumerate(order):
        bucket = ("train", "valid", "test")[min(2, 3 * rank // n_families)]
        for i in families[family]:
            for j in families[family]:
                buckets[bucket].append((f"L{i}", f"R{j}", int(i == j)))
    return Variants(left, right, buckets["train"], buckets["valid"], buckets["test"])
