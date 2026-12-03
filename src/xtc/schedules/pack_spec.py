#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""Descriptions of the packed buffers of a schedule."""

from __future__ import annotations

from dataclasses import dataclass

from .layout import Layout


@dataclass(frozen=True, kw_only=True)
class PackSpec:
    """Describes a packed read buffer.

    Attributes:
        input_idx: The input buffer index.
        mtype: The memory type. None means default memory type.
        pad: Whether padding is enabled.
        alignment: The number of elements per async copy chunk, or None for
            no async copy.
        layout: The layout of the packed buffer, or None to keep the
            dimensions in storage order.
    """

    input_idx: int
    mtype: str | None = None
    pad: bool = False
    alignment: int | None = None
    layout: Layout | None = None


@dataclass(frozen=True, kw_only=True)
class ParameterPackSpec:
    """Describes a packed read buffer which may depend on parameters.

    Attributes:
        input_idx: The input buffer index.
        mtype: The memory type. None means default memory type.
        pad: Whether padding is enabled, or the name of the parameter
            enabling it.
        alignment: The number of elements per async copy chunk, or None for
            no async copy.
        layout: The layout of the packed buffer, or None to keep the
            dimensions in storage order. Its cuts may be parameters.
    """

    input_idx: int
    mtype: str | None = None
    pad: bool | str = False
    alignment: int | None = None
    layout: Layout | None = None

    def apply_sample(self, sample: dict[str, int]) -> PackSpec:
        """Replaces the parameters with the corresponding values in sample."""
        return PackSpec(
            input_idx=self.input_idx,
            mtype=self.mtype,
            pad=bool(sample[self.pad]) if isinstance(self.pad, str) else self.pad,
            alignment=self.alignment,
            layout=(
                self.layout.apply_sample(sample) if self.layout is not None else None
            ),
        )


def format_pack(pack: PackSpec | ParameterPackSpec) -> str:
    """Formats a pack for the pretty printing of loop nests."""
    parts = [str(pack.input_idx)]
    if pack.mtype is not None:
        parts.append(pack.mtype)
    if pack.pad:
        parts.append("pad")
    if pack.alignment is not None:
        parts.append(f"align={pack.alignment}")
    if pack.layout is not None:
        parts.append(f"layout={pack.layout}")
    return f"({', '.join(parts)})"
