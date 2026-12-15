#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""Layouts of packed buffers.

A layout such as `(k,j)->(j,k,j#16)` maps the dimensions of an operand, in
storage order, to the dimensions of its packed buffer, outermost first. The
names on the left side are local to the layout.

A plain name is the index of the biggest group of that dimension, or the
dimension itself if it is not cut. Each following `name#size` is the index
inside the previous group, counted in the groups of the next cut. The pieces
of a dimension thus go from big to small, starting with the plain name.

Both can be followed by `+pad`, which adds unused entries at the end of that
dimension of the buffer, such as in `(k,j)->(k,j+16)`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing_extensions import override

from .exceptions import ScheduleParseError, ScheduleValidationError

_NAME = r"[A-Za-z_][A-Za-z0-9_]*"
_NAME_RE = re.compile(_NAME)
_PIECE_RE = re.compile(
    rf"({_NAME})(?:\s*#\s*({_NAME}|[0-9]+))?(?:\s*\+\s*({_NAME}|[0-9]+))?"
)
_LAYOUT_RE = re.compile(r"\s*\(([^()]*)\)\s*->\s*\(([^()]*)\)\s*")


@dataclass(frozen=True)
class LayoutPiece:
    """Describes a dimension of a packed buffer.

    Attributes:
        dim: The name of the operand dimension.
        size: The size of the cut or the name of the parameter defining it, or
            None for a plain name.
        extra: The number of unused entries added at the end of the dimension
            or the name of the parameter defining it.
    """

    dim: str
    size: int | str | None = None
    extra: int | str = 0

    @property
    def cut(self) -> int | None:
        """The size of the cut, once the parameters have been replaced."""
        assert not isinstance(self.size, str), f"{self}: parameter not replaced"
        return self.size

    @property
    def pad(self) -> int:
        """The number of unused entries, once the parameters have been replaced."""
        assert not isinstance(self.extra, str), f"{self}: parameter not replaced"
        return self.extra

    @override
    def __str__(self) -> str:
        size = "" if self.size is None else f"#{self.size}"
        extra = "" if self.extra == 0 else f"+{self.extra}"
        return f"{self.dim}{size}{extra}"


@dataclass(frozen=True)
class Layout:
    """Describes the layout of a packed buffer, which may depend on parameters.

    Attributes:
        dims: The operand dimensions, in storage order.
        pieces: The packed buffer dimensions, outermost first.
    """

    dims: tuple[str, ...]
    pieces: tuple[LayoutPiece, ...]

    @override
    def __str__(self) -> str:
        # No spaces, such that it can be used in YAML specifications
        pieces = ",".join(str(piece) for piece in self.pieces)
        return f"({','.join(self.dims)})->({pieces})"

    def check_shape(self, shape: Sequence[int]) -> None:
        """Checks that the layout applies to an operand of the given shape.

        Args:
            shape: The shape of the operand, in storage order.

        Raises:
            ScheduleValidationError: If the operand rank is not the number of
                dimensions of the layout, or if the biggest cut of a dimension
                does not divide its size.
        """
        if len(shape) != len(self.dims):
            raise ScheduleValidationError(
                f"layout {self}: the operand has {len(shape)} dimensions, "
                f"not {len(self.dims)}"
            )
        sizes = dict(zip(self.dims, shape))
        checked: set[str] = set()
        for piece in self.pieces:
            cut = piece.cut
            if cut is None or piece.dim in checked:
                continue
            checked.add(piece.dim)
            if sizes[piece.dim] % cut != 0:
                raise self._error(
                    piece,
                    f"the cut {cut} does not divide the size "
                    f"{sizes[piece.dim]} of {piece.dim}",
                )

    def apply_sample(self, sample: Mapping[str, object]) -> Layout:
        """Replaces the parameters with the corresponding values in sample.

        Args:
            sample: The values of the parameters.

        Returns:
            The layout without parameters.

        Raises:
            ScheduleValidationError: If a parameter has no integer value or if
                the cuts or the paddings are invalid.
        """
        pieces: list[LayoutPiece] = []
        last: dict[str, int] = {}
        for piece in self.pieces:
            extra = self._resolve(piece, piece.extra, sample)
            if extra < 0:
                raise self._error(piece, f"the padding {extra} is negative")
            size = piece.size
            if size is not None:
                size = self._resolve(piece, size, sample)
                prev = last.get(piece.dim)
                if size < 1:
                    raise self._error(piece, f"the cut {size} is less than 1")
                if prev is not None and (size >= prev or prev % size != 0):
                    raise self._error(
                        piece,
                        f"the cut {size} must be smaller than, and divide, "
                        f"the previous cut {prev}",
                    )
                last[piece.dim] = size
            pieces.append(LayoutPiece(piece.dim, size, extra))
        return Layout(self.dims, tuple(pieces))

    def _resolve(
        self, piece: LayoutPiece, number: int | str, sample: Mapping[str, object]
    ) -> int:
        if not isinstance(number, str):
            return number
        if number not in sample:
            raise self._error(piece, f"{number} has no value")
        value = sample[number]
        if not isinstance(value, int) or isinstance(value, bool):
            raise self._error(piece, f"{number} is not an integer: {value!r}")
        return value

    def _error(self, piece: LayoutPiece, message: str) -> ScheduleValidationError:
        return ScheduleValidationError(f"layout {self}: {piece}: {message}")


def parse_layout(text: str) -> Layout:
    """Parses a layout.

    Args:
        text: The layout, for example `(k,j)->(j,k,j#16)`.

    Returns:
        The layout, whose cuts may depend on parameters. The cuts are only
        checked by Layout.apply_sample().

    Raises:
        ScheduleParseError: If the layout is not well-formed.
    """
    match = _LAYOUT_RE.fullmatch(text)
    if match is None:
        raise ScheduleParseError(
            f"layout {text!r}: expected a layout such as (k,j)->(j,k,j#16)"
        )
    dims = _parse_dims(text, match.group(1))
    pieces = _parse_pieces(text, match.group(2))

    seen: set[str] = set()
    for piece in pieces:
        if piece.dim not in dims:
            raise _parse_error(text, f"{piece}: unknown dimension {piece.dim}")
        if piece.dim not in seen and piece.size is not None:
            raise _parse_error(text, f"{piece}: plain {piece.dim} must come first")
        if piece.dim in seen and piece.size is None:
            raise _parse_error(text, f"{piece}: plain {piece.dim} is used twice")
        seen.add(piece.dim)
    for dim in dims:
        if dim not in seen:
            raise _parse_error(text, f"{dim} is missing on the right side")
    if pieces[0].extra != 0:
        raise _parse_error(
            text, f"{pieces[0]}: the outermost dimension cannot be padded"
        )
    return Layout(dims, pieces)


def _parse_dims(text: str, side: str) -> tuple[str, ...]:
    dims: list[str] = []
    for item in side.split(","):
        dim = item.strip()
        if _NAME_RE.fullmatch(dim) is None:
            raise _parse_error(text, f"expected a dimension name, got {dim!r}")
        if dim in dims:
            raise _parse_error(text, f"{dim} is repeated on the left side")
        dims.append(dim)
    return tuple(dims)


def _parse_pieces(text: str, side: str) -> tuple[LayoutPiece, ...]:
    pieces: list[LayoutPiece] = []
    for item in side.split(","):
        match = _PIECE_RE.fullmatch(item.strip())
        if match is None:
            raise _parse_error(
                text,
                f"expected name or name#size, with an optional +pad, "
                f"got {item.strip()!r}",
            )
        dim, size, extra = match.groups()
        pieces.append(
            LayoutPiece(
                dim,
                None if size is None else _parse_number(size),
                0 if extra is None else _parse_number(extra),
            )
        )
    return tuple(pieces)


def _parse_number(text: str) -> int | str:
    return int(text) if text.isdigit() else text


def _parse_error(text: str, message: str) -> ScheduleParseError:
    return ScheduleParseError(f"layout {text!r}: {message}")
