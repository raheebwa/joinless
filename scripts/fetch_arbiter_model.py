# SPDX-License-Identifier: MIT
"""Download the arbiter's frozen language model, for joinless.engine.arbiter.

    python scripts/fetch_arbiter_model.py [--dir DIR]

The directory defaults to ``$JOINLESS_MODEL_CACHE_DIR`` or ``~/.cache/joinless/models``.
The file is about 2.5 GB, is never committed, and keeps its own licence (Apache-2.0,
Qwen3-4B-Instruct-2507 by the Qwen team, quantized to GGUF Q4_K_M by Unsloth). It is
written under a temporary name, checked against the pinned SHA-256, and only then
given its own name; a file that does not match is deleted and the script exits 1.

The runtime is ``llama-cpp-python`` (MIT), installed separately:
``pip install llama-cpp-python``. Matching itself never touches the network.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

from joinless.engine.arbiter import MODEL, MODEL_SHA256, MODEL_URL, file_sha256


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default = os.environ.get("JOINLESS_MODEL_CACHE_DIR") or str(
        Path.home() / ".cache" / "joinless" / "models"
    )
    parser.add_argument("--dir", type=Path, default=Path(default))
    args = parser.parse_args(argv)
    args.dir.mkdir(parents=True, exist_ok=True)
    target = args.dir / MODEL
    if target.is_file() and file_sha256(target) == MODEL_SHA256:
        print(f"{target} is already present and verified")
        return 0
    partial = target.with_suffix(".part")
    with urllib.request.urlopen(MODEL_URL) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 24):
            out.write(chunk)
    digest = file_sha256(partial)
    if digest != MODEL_SHA256:
        partial.unlink()
        print(
            f"checksum mismatch: expected {MODEL_SHA256}, got {digest}", file=sys.stderr
        )
        return 1
    partial.replace(target)
    print(f"{target} verified ({MODEL_SHA256})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
