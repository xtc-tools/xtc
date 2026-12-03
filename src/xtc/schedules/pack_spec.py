#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""Descriptions of the packed buffers of a schedule."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class PackSpec:
    """Describes a packed read buffer.

    Attributes:
        input_idx: The input buffer index.
        mtype: The memory type. None means default memory type.
        pad: Whether padding is enabled.
        alignment: The number of elements per async copy chunk, or None for
            no async copy.
    """

    input_idx: int
    mtype: str | None = None
    pad: bool = False
    alignment: int | None = None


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
    """

    input_idx: int
    mtype: str | None = None
    pad: bool | str = False
    alignment: int | None = None

    def apply_sample(self, sample: dict[str, int]) -> PackSpec:
        """Replaces the parameters with the corresponding values in sample."""
        return PackSpec(
            input_idx=self.input_idx,
            mtype=self.mtype,
            pad=bool(sample[self.pad]) if isinstance(self.pad, str) else self.pad,
            alignment=self.alignment,
        )
