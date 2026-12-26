# SPDX-License-Identifier: MIT
"""Where the builder-visible data, the vault and the ledger live."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def data_root() -> Path:
    return Path(os.environ.get("JL_DATA", "/root/jl-data"))


def vault_root() -> Path:
    return Path(os.environ.get("JL_VAULT", "/root/jl-vault"))


def ledger_path() -> Path:
    return Path(
        os.environ.get("JL_LEDGER", str(REPO / "benchmarks" / "vault-ledger.jsonl"))
    )
