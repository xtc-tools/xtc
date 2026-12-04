#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from __future__ import annotations

from typing import Any
from dataclasses import dataclass, replace
import re
import strictyaml
from typing_extensions import override

from .exceptions import ScheduleParseError
from .layout import Layout, parse_layout

literal = int | str
_GPU_DIM = {"x": 0, "y": 1, "z": 2}


def toliteral(s: str) -> literal:
    """Returns int(s) if possible, otherwise returns s."""
    if s.lstrip("-").isdigit():
        return int(s)
    return s


@dataclass(frozen=True, kw_only=True)
class PackDecl:
    """AST Type: a pack declaration.

    Attributes:
        matrix: The input buffer index, or the matrix name.
        mtype: The memory type. None means default memory type.
        pad: Whether padding is enabled, or the name of the parameter
            enabling it.
        alignment: The number of elements per async copy chunk, or None for
            no async copy.
        layout: The layout of the packed buffer, or None to keep the
            dimensions in storage order.
    """

    matrix: literal
    mtype: str | None = None
    pad: bool | str = False
    alignment: int | None = None
    layout: Layout | None = None


@dataclass(frozen=True)
class Annotations:
    """AST Type : annotations that can be applied to a loop.

    Attributes:
        unroll_factor: The unroll factor. None means "unroll fully" (use loop size).
            Only meaningful when unroll_specified is True.
        unroll_specified: True if unroll was explicitly requested.
        vectorize: True if vectorization was requested.
        parallelize: True if parallelization was requested.
        buffer: The memory type for the buffer. None means default memory type.
            Only meaningful when buffer_specified is True.
        buffer_specified: True if buffer was explicitly requested.
        pack: Pack configuration. None means no packing.
            Only meaningful when pack_specified is True.
        pack_specified: True if pack was explicitly requested.
        fuse_producer: the input_idx for the operand to fuse, None if not requested.
        fuse_consumer: True if consumer fusion was requested.
    """

    unroll_factor: literal | None = None
    unroll_specified: bool = False
    vectorize: bool | str = False
    parallelize: bool | str = False
    buffer: str | None = None
    buffer_specified: bool = False
    pack: PackDecl | None = None
    pack_specified: bool = False
    fuse_producer: int | None = None
    fuse_consumer: bool | None = False
    partial: bool = False
    full: bool = False
    gpu_lane: int | None = None
    gpu_warp: int | None = None
    gpu_block: int | None = None
    gpu_thread: int | None = None


@dataclass(frozen=True)
class SplitDecl:
    """AST Type: a split declaration like 'axis[start:end]' or 'axis[:size:]'."""

    axis: str
    start: literal | None
    end: literal | None
    size: literal | None
    body: ScheduleSpec

    @override
    def __str__(self) -> str:
        if self.size is not None:
            return f"{self.axis}[:{self.size}:]"
        start_str = "" if self.start is None else str(self.start)
        end_str = "" if self.end is None else str(self.end)
        decl = f"{self.axis}[{start_str}:{end_str}]"
        return decl


@dataclass(frozen=True)
class TileDecl:
    """AST Type: a tile declaration like 'axis#size'."""

    axis: str
    size: literal
    annotations: Annotations

    @override
    def __str__(self) -> str:
        return f"{self.axis}#{self.size}"


@dataclass(frozen=True)
class AxisDecl:
    """AST Type: a direct axis reference."""

    axis: str
    annotations: Annotations


ScheduleItem = SplitDecl | TileDecl | AxisDecl


@dataclass(frozen=True)
class ScheduleSpec:
    """AST Type: the complete parsed schedule specification."""

    items: tuple[ScheduleItem, ...]


@dataclass()
class ScheduleParser:
    """Parses a dict-based schedule specification into an AST."""

    _SPLIT_PATTERN = re.compile(r"^(.*)\[(-\w+|\w*)?:(-\w+|\w*)?\]$")
    _SPLIT_MIDDLE_PATTERN = re.compile(r"^(.*)\[:(\w*):\]$")

    def parse(self, spec: dict[str, Any]) -> ScheduleSpec:
        """Parse a schedule specification dict into an AST."""
        items: list[ScheduleItem] = []

        for declaration, value in spec.items():
            item = self._parse_declaration(declaration, value)
            items.append(item)

        return ScheduleSpec(items=tuple(items))

    def _parse_declaration(self, declaration: str, value: Any) -> ScheduleItem:
        """Parse a single declaration into a ScheduleItem."""
        assert isinstance(value, dict)
        # Try split declaration first (e.g., "axis[0:10]")
        if ":" in declaration:
            return self._parse_split(declaration, value)

        # Try tile declaration (e.g., "axis#32")
        if "#" in declaration:
            return self._parse_tile(declaration, value)

        # Must be a direct axis reference
        return self._parse_axis_ref(declaration, value)

    def _parse_split(self, declaration: str, value: dict) -> SplitDecl:
        """Parse a split declaration like 'axis[start:end]' or 'axis[:size:]'."""
        axis_name, start, end, size = self._parse_split_syntax(declaration)

        body = self.parse(value)
        return SplitDecl(axis=axis_name, start=start, end=end, body=body, size=size)

    def _parse_tile(self, declaration: str, value: dict) -> TileDecl:
        """Parse a tile declaration like 'axis#size'."""
        parts = declaration.split("#")
        if len(parts) != 2:
            raise ScheduleParseError(
                f"`{declaration}`: invalid tile syntax, expected 'axis#size'"
            )

        axis_name, size_str = parts

        size = toliteral(size_str)

        annotations = self._parse_annotations(value, declaration)
        return TileDecl(axis=axis_name, size=size, annotations=annotations)

    def _parse_axis_ref(self, declaration: str, value: dict) -> AxisDecl:
        """Parse a direct axis reference."""

        annotations = self._parse_annotations(value, declaration)
        return AxisDecl(axis=declaration, annotations=annotations)

    def _parse_annotations(self, value: dict[str, Any], context: str) -> Annotations:
        """Parse annotation dict into Annotations object."""

        unroll_factor: literal | None = None
        unroll_specified = False
        vectorize: bool | str = False
        parallelize: bool | str = False
        buffer: str | None = None
        buffer_specified = False
        pack: PackDecl | None = None
        pack_specified = False
        layout: Layout | None = None
        fuse_producer: int | None = None
        fuse_consumer: bool = False
        partial = False
        full = False
        gpu_lane: str | int | None = None
        gpu_warp: str | int | None = None
        gpu_block: str | int | None = None
        gpu_thread: str | int | None = None

        for key, param in value.items():
            match key:
                case "unroll":
                    if param is True or param is None:
                        unroll_factor = None
                        unroll_specified = True
                    elif param is False:
                        pass
                    elif isinstance(param, int | str):
                        unroll_factor = param
                        unroll_specified = True
                    else:
                        raise ScheduleParseError(
                            f'`{{"unroll" = {param}}}`: unroll parameter should be True, False, or a string or integer.'
                        )
                case "vectorize":
                    if param is None:
                        param = True
                    if not isinstance(param, bool | str):
                        raise ScheduleParseError(
                            f'`{{"vectorize" = {param}}}`: vectorization parameter should be True, False or a string.'
                        )
                    vectorize = param
                case "parallelize":
                    if param is None:
                        param = True
                    if not isinstance(param, bool | str):
                        raise ScheduleParseError(
                            f'`{{"parallelize" = {param}}}`: parallelization parameter should be True, False or a string.'
                        )
                    parallelize = param
                case "buffer":
                    if not isinstance(param, str):
                        raise ScheduleParseError(
                            f'`{{"buffer" = {param}}}`: buffer parameter should be a string (mtype).'
                        )
                    buffer = None if param == "default" else param
                    buffer_specified = True
                case "pack":
                    pack = self._parse_pack_param(param, context)
                    pack_specified = pack is not None
                case "layout":
                    layout = self._parse_layout_param(param, context)
                case "fuse_producer":
                    if param is None:
                        fuse_producer = None
                    elif not isinstance(param, int):
                        raise ScheduleParseError(
                            f'`{{"fuse_producer" = {param}}}`: input_idx should be a integer.'
                        )
                    fuse_producer = param
                case "fuse_consumer":
                    if param is None:
                        param = True
                    elif not isinstance(param, bool):
                        raise ScheduleParseError(
                            f'`{{"fuse_consumer" = {param}}}`: fuse_consumer parameter should be a bool.'
                        )
                    fuse_consumer = param
                case "partial":
                    partial = True
                case "full":
                    full = True
                case "gpu_lane":
                    if isinstance(param, str):
                        gpu_lane = _GPU_DIM.get(param, None)
                        if gpu_lane is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_lane" = {param}}}`: gpu_lane parameter should be a string or int'
                            )
                    elif isinstance(param, int):
                        gpu_lane = param
                        if gpu_lane is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_lane" = {param}}}`: gpu_lane string parameter should x, y or z'
                            )
                    else:
                        raise ScheduleParseError(
                            f'`{{"gpu_lane" = {param}}}`: gpu_block parameter should be a string or int'
                        )
                case "gpu_warp":
                    if isinstance(param, str):
                        gpu_warp = _GPU_DIM.get(param, None)
                        if gpu_warp is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_warp" = {param}}}`: gpu_warp parameter should be a string or int'
                            )
                    elif isinstance(param, int):
                        gpu_warp = param
                        if gpu_warp is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_warp" = {param}}}`: gpu_warp string parameter should x, y or z'
                            )
                    else:
                        raise ScheduleParseError(
                            f'`{{"gpu_warp" = {param}}}`: gpu_warp parameter should be a string or int'
                        )
                case "gpu_block":
                    if isinstance(param, str):
                        gpu_block = _GPU_DIM.get(param, None)
                        if gpu_block is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_block" = {param}}}`: gpu_block parameter should be a string or int'
                            )
                    elif isinstance(param, int):
                        gpu_block = param
                        if gpu_block is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_block" = {param}}}`: gpu_block string parameter should x, y or z'
                            )
                    else:
                        raise ScheduleParseError(
                            f'`{{"gpu_block" = {param}}}`: gpu_block parameter should be a string or int'
                        )
                case "gpu_thread":
                    if isinstance(param, str):
                        gpu_thread = _GPU_DIM.get(param, None)
                        if gpu_thread is None:
                            raise ScheduleParseError(
                                f'`{{"gpu_thread" = {param}}}`: gpu_thread string parameter should x, y or z'
                            )
                    elif isinstance(param, int):
                        gpu_thread = param
                        if param < 0 or param >= 3:
                            raise ScheduleParseError(
                                f'`{{"gpu_thread" = {param}}}`: gpu_thread int parameter should 0, 1 or 2'
                            )
                    else:
                        raise ScheduleParseError(
                            f'`{{"gpu_thread" = {param}}}`: gpu_thread parameter should be a string or int'
                        )
                case _:
                    raise ScheduleParseError(f"Unknown annotation on {context}: {key}")

        if partial and full:
            raise ScheduleParseError(f"{context} has both annotations full and partial")

        if layout is not None:
            if pack is None:
                raise ScheduleParseError(
                    f'`{{"layout" = {layout}}}` on {context}: layout requires pack.'
                )
            pack = replace(pack, layout=layout)

        assert isinstance(gpu_lane, int) or gpu_lane is None
        assert isinstance(gpu_warp, int) or gpu_warp is None
        assert isinstance(gpu_block, int) or gpu_block is None
        assert isinstance(gpu_thread, int) or gpu_thread is None

        return Annotations(
            unroll_factor=unroll_factor,
            unroll_specified=unroll_specified,
            vectorize=vectorize,
            parallelize=parallelize,
            buffer=buffer,
            buffer_specified=buffer_specified,
            pack=pack,
            pack_specified=pack_specified,
            fuse_producer=fuse_producer,
            fuse_consumer=fuse_consumer,
            partial=partial,
            full=full,
            gpu_block=gpu_block,
            gpu_thread=gpu_thread,
            gpu_lane=gpu_lane,
            gpu_warp=gpu_warp,
        )

    def _parse_layout_param(self, param: Any, context: str) -> Layout:
        """Parse layout parameter, such as "(k,j)->(j,k,j#16)"."""
        if not isinstance(param, str):
            raise ScheduleParseError(
                f'`{{"layout" = {param}}}` on {context}: layout should be a string.'
            )
        try:
            return parse_layout(param)
        except ScheduleParseError as e:
            raise ScheduleParseError(f"on {context}: {e}") from e

    def _parse_pack_param(self, param: Any, context: str) -> PackDecl | None:
        """Parse pack parameter (input_idx, mtype, pad[, alignment]).

        On a matrix, None or True packs the matrix with the default
        parameters, and False does not pack it.
        """

        if param is None or param is True:
            return PackDecl(matrix=context)
        if param is False:
            return None

        if not isinstance(param, (list, tuple)) or len(param) not in (3, 4):
            raise ScheduleParseError(
                f'`{{"pack" = {param}}}` on {context}: pack parameter should be True, False, None or a tuple (input_idx, mtype, pad[, alignment]).'
            )

        input_idx, mtype, pad = param[:3]
        alignment = param[3] if len(param) == 4 else None

        if not isinstance(input_idx, literal):
            raise ScheduleParseError(
                f'`{{"pack" = {param}}}` on {context}: input_idx should be an integer.'
            )

        if not isinstance(mtype, str | None):
            raise ScheduleParseError(
                f'`{{"pack" = {param}}}` on {context}: mtype should be a string or None.'
            )

        if not isinstance(pad, bool | str):
            raise ScheduleParseError(
                f'`{{"pack" = {param}}}` on {context}: pad should be a boolean.'
            )

        if not isinstance(alignment, int | None):
            raise ScheduleParseError(
                f'`{{"pack" = {param}}}` on {context}: alignment should be an integer.'
            )

        # Convert "default" to None for mtype
        if mtype == "default":
            mtype = None

        return PackDecl(matrix=input_idx, mtype=mtype, pad=pad, alignment=alignment)

    def _parse_split_syntax(
        self, declaration: str
    ) -> tuple[str, literal | None, literal | None, literal | None]:
        """Parse the syntax of a split declaration."""
        match = self._SPLIT_PATTERN.match(declaration)
        if not match:
            match = self._SPLIT_MIDDLE_PATTERN.match(declaration)
            if not match:
                raise ScheduleParseError(f"Wrong format {declaration}")
            prefix, z = match.groups()
            z = toliteral(z)
            return prefix, None, None, z

        prefix, x_str, y_str = match.groups()
        x: literal | None = toliteral(x_str)
        y: literal | None = toliteral(y_str)
        if not x:
            x = None
        if not y:
            y = None
        return prefix, x, y, None


class YAMLParser:
    """Parses a YAML specification into a dict-based schedule specification."""

    def parse(self, spec: str):
        """Parses a YAML specification into a dict-based schedule specification."""
        descript_spec = strictyaml.load(spec).data
        if not isinstance(descript_spec, dict):
            raise ScheduleParseError(
                f"Wrong format: YAML input parses to {type(descript_spec)}."
            )
        return self._parse(descript_spec)

    def _parse(self, spec: dict[str, Any]) -> dict[str, dict]:
        """Parses a dict YAML specification into a schedule specification."""
        constraints = spec.pop("constraints", [])
        descript_spec: dict[str, dict] = {}
        for a, v in spec.items():
            if isinstance(v, str):
                d = self._split(v)
            elif isinstance(v, dict):
                d = v
            else:
                raise ScheduleParseError(
                    f"Value {v} of key {a} is neither a string nor a dict."
                )
            size = d.get("size", None)
            if size:
                d.pop("size")
                a = f"{a}#{size}"
            if ":" in a:
                descript_spec[a] = self._parse(d)
            else:
                descript_spec[a] = d
        if constraints:
            descript_spec["constraints"] = constraints
        return descript_spec

    def _split(self, s: str) -> dict[str, Any]:
        """Splits a string of 'keyword's and 'keyword=value's separated by spaces into a dict."""
        d: dict[str, Any] = {}
        for s in s.split():
            if "=" not in s:
                d[s] = None
            else:
                x, y = s.split("=")
                try:
                    tmp = eval(y)
                except (NameError, SyntaxError):
                    tmp = y
                d[x] = tmp
        return d
