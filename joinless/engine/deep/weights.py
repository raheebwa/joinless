# SPDX-License-Identifier: MIT
"""The int8 file: written a tensor at a time, and never read without checking it.

It is a safetensors file that also holds the tokenizer and the model's shape, so that one file
is all a machine needs. A flipped bit in a weight would only make answers a little worse, which
nobody would notice, so every tensor carries a checksum that is verified as it is loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import torch
from safetensors import SafetensorError, safe_open

from joinless.engine.model import UnusableModel

SCHEMA = "joinless/deep@1"

_ROOM = 1 << 20  # bytes kept for the header, which is only known at the end
_CODES = {
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
}


def _digest(tensor: torch.Tensor) -> str:
    return hashlib.sha256(_bytes(tensor)).hexdigest()


def _bytes(tensor: torch.Tensor) -> Any:
    return tensor.contiguous().flatten().view(torch.uint8).numpy().data


class Writer:
    """Writes tensors as they are given. The file gets its name only once it is whole.

    Tensors lie back to back, so give those with one byte per number last: the others must
    start at a multiple of their own width.
    """

    def __init__(self, path: Path, about: dict[str, Any]) -> None:
        self._path = path
        self._partial = path.with_name(path.name + ".partial")
        self._about = about
        self._header: dict[str, Any] = {}
        self._digests: dict[str, str] = {}
        self._end = 0

    def __enter__(self) -> Self:
        self._file = self._partial.open("wb")
        self._file.seek(8 + _ROOM)
        return self

    def add(self, name: str, tensor: torch.Tensor) -> None:
        start, self._end = self._end, self._end + tensor.nbytes
        self._header[name] = {
            "dtype": _CODES[tensor.dtype],
            "shape": list(tensor.shape),
            "data_offsets": [start, self._end],
        }
        self._digests[name] = _digest(tensor)
        self._file.write(_bytes(tensor))

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        with self._file as file:
            if error is None:
                about = json.dumps(
                    {"schema": SCHEMA, "sha256": self._digests, **self._about}
                )
                self._header["__metadata__"] = {
                    "about": about,
                    "sha256": hashlib.sha256(about.encode()).hexdigest(),
                }
                file.seek(0)
                file.write(_ROOM.to_bytes(8, "little"))
                file.write(json.dumps(self._header).encode().ljust(_ROOM))
        if error is None:
            os.replace(self._partial, self._path)
        else:
            self._partial.unlink()


class Weights:
    """An int8 file, open for reading. Anything unexpected in it is refused (ADR-0013)."""

    def __init__(self, path: Path) -> None:
        if not path.is_file():
            raise UnusableModel(
                f"there is no model at {path}: make it once with "
                "`python -m joinless.engine.deep.prepare`"
            )
        self._path = path
        try:
            self._file = safe_open(path, "pt")
            found = self._file.metadata() or {}
        except SafetensorError as error:
            raise self._damaged(str(error)) from error
        about = found.get("about", "")
        if hashlib.sha256(about.encode()).hexdigest() != found.get("sha256"):
            raise self._damaged("its description does not match its checksum")
        self.about: dict[str, Any] = json.loads(about)
        if self.about["schema"] != SCHEMA:
            raise UnusableModel(
                f"expected schema {SCHEMA!r}, found {self.about['schema']!r}"
            )

    def __getitem__(self, name: str) -> torch.Tensor:
        try:
            tensor: torch.Tensor = self._file.get_tensor(name)
        except SafetensorError as error:
            raise self._damaged(str(error)) from error
        if _digest(tensor) != self.about["sha256"][name]:
            raise self._damaged(f"{name} does not match its checksum")
        return tensor

    def _damaged(self, reason: str) -> UnusableModel:
        return UnusableModel(
            f"{self._path} is damaged or not a model of this kind ({reason}): make it again "
            "with `python -m joinless.engine.deep.prepare`"
        )
