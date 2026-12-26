# SPDX-License-Identifier: MIT
"""The sanctions-name edition: screen a name against watchlists held on local files.

>>> screener = Screener(load_watchlist("~/.cache/joinless/sanctions"))  # doctest: +SKIP
>>> screener.screen("Name To Check", birth_date="1970-01-01", kind="person")  # doctest: +SKIP

Lists are downloaded by ``scripts/fetch_sanctions_lists.py`` into a local cache and
read from there; screening makes no network call. See ``docs/engine/sanctions.md``.
"""

from __future__ import annotations

from joinless.engine.sanctions.screen import Hit, Screener
from joinless.engine.sanctions.watchlist import (
    BirthDate,
    Entry,
    WatchlistError,
    load_watchlist,
)

__all__ = [
    "BirthDate",
    "Entry",
    "Hit",
    "Screener",
    "WatchlistError",
    "load_watchlist",
]
