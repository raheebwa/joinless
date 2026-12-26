# SPDX-License-Identifier: MIT
"""Download public sanctions lists into a local cache, for joinless.engine.sanctions.

    python scripts/fetch_sanctions_lists.py [--cache DIR] [--source us-ofac-sdn ...]

The cache defaults to ``$JOINLESS_SANCTIONS_DIR`` or ``~/.cache/joinless/sanctions``.
It is never committed: lists change daily, and each keeps its own licence. Each run
replaces the files of the sources it fetches and rewrites ``manifest.json`` with the
URL, size, SHA-256, fetch time and licence of every file, so a screening result can
say which list version produced it.

This is the only part of the sanctions edition that touches the network. Screening
itself (``joinless serve --watchlist``, :mod:`joinless.engine.sanctions`) reads the
cache and makes no network call.

Sources:

- ``us-ofac-sdn`` (default): the US Treasury OFAC Specially Designated Nationals list,
  from the Sanctions List Service export endpoint. A work of the US Government, in the
  public domain in the United States (17 U.S.C. 105).
- ``uk-sanctions-list`` (opt-in): the UK Sanctions List published by the FCDO,
  under the Open Government Licence v3.0, which permits commercial use with the
  attribution "Contains public sector information licensed under the Open Government
  Licence v3.0."

The EU consolidated financial sanctions list is not offered: no licence for the file
itself that clearly permits commercial reuse was found when this script was written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

OFAC_BASE = (
    "https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/"
)

SOURCES: dict[str, dict[str, object]] = {
    "us-ofac-sdn": {
        "files": {name: OFAC_BASE + name for name in ("SDN.CSV", "ALT.CSV", "ADD.CSV")},
        "licence": "Public domain (work of the US Government, 17 U.S.C. 105)",
        "publisher": "US Department of the Treasury, Office of Foreign Assets Control",
    },
    "uk-sanctions-list": {
        "files": {
            "UK-Sanctions-List.csv": (
                "https://sanctionslist.fcdo.gov.uk/docs/UK-Sanctions-List.csv"
            )
        },
        "licence": "Open Government Licence v3.0",
        "attribution": (
            "Contains public sector information licensed under the Open Government "
            "Licence v3.0."
        ),
        "publisher": "UK Foreign, Commonwealth and Development Office",
    },
}


def default_cache() -> Path:
    configured = os.environ.get("JOINLESS_SANCTIONS_DIR")
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "joinless" / "sanctions"


def _download(url: str, target: Path) -> dict[str, object]:
    request = urllib.request.Request(url, headers={"User-Agent": "joinless-fetch"})
    digest = hashlib.sha256()
    size = 0
    target.parent.mkdir(parents=True, exist_ok=True)
    with (
        urllib.request.urlopen(request, timeout=120) as response,
        tempfile.NamedTemporaryFile("wb", dir=target.parent, delete=False) as handle,
    ):
        while chunk := response.read(1 << 16):
            handle.write(chunk)
            digest.update(chunk)
            size += len(chunk)
    if size == 0:
        Path(handle.name).unlink()
        raise RuntimeError(f"{url}: empty download")
    os.chmod(handle.name, 0o644)
    os.replace(handle.name, target)
    return {"url": url, "bytes": size, "sha256": digest.hexdigest()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cache", type=Path, default=default_cache())
    parser.add_argument(
        "--source",
        action="append",
        choices=sorted(SOURCES),
        help="List to fetch (repeatable; default: us-ofac-sdn).",
    )
    args = parser.parse_args(argv)
    chosen = args.source or ["us-ofac-sdn"]
    manifest_path = args.cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for source in chosen:
        spec = SOURCES[source]
        files = {}
        for name, url in spec["files"].items():  # type: ignore[attr-defined]
            print(f"fetching {source}/{name} from {url}", file=sys.stderr)
            files[name] = _download(url, args.cache / source / name)
        manifest[source] = {
            **{k: v for k, v in spec.items() if k != "files"},
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "files": files,
        }
    args.cache.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"cache: {args.cache}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
