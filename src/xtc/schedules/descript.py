#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing import Any, cast
from dataclasses import dataclass, field, replace
from copy import deepcopy

from xtc.itf.schd.scheduler import Scheduler

from xtc.schedules.loop_nest import LoopNest, LoopNestNode
from xtc.schedules.parameter_loop_nest import (
    ParameterLoopNest,
    ParameterLoopNestNode,
    ParameterSplitOrigin,
)

from .exceptions import ScheduleInterpretError
from .pack_spec import ParameterPackSpec
from .parsing import (
    ScheduleParser,
    ScheduleSpec,
    SplitDecl,
    TileDecl,
    AxisDecl,
    Annotations,
    YAMLParser,
    literal,
)


_NODE_SEP = "/"
_SPLIT_LEFT = "["
_SPLIT_RIGHT = "]"


def descript_scheduler(
    scheduler: Scheduler,
    node_name: str,
    abstract_dims: list[str],
    spec: dict[str, dict[str, Any]] | str,
    abstract_dim_sizes: dict[str, int] = {},
    abstract_matrix: list[str] = [],
    sample: dict[str, int] = {},
) -> None:
    """Apply a schedule specification to a scheduler.

    This is the main entry point for using the descript scheduling DSL.

    Args:
        scheduler: The scheduler to apply the schedule to.
        node_name: The name of the root node to schedule.
        abstract_dims: The list of abstract axis names (e.g., ["m", "n", "k"]).
        spec: The schedule specification as a nested dict.
    """
    descript = Descript(
        abstract_dims=abstract_dims,
        abstract_dim_sizes=abstract_dim_sizes,
        abstract_matrix=abstract_matrix,
    )
    descript.apply(node_name=node_name, spec=spec, scheduler=scheduler, sample=sample)


@dataclass
class ScheduleInterpreter:
    """Interprets a parsed ScheduleSpec AST into a LoopNest."""

    abstract_dims: list[str]
    abstract_dim_sizes: dict[str, int] = field(default_factory=dict)
    abstract_matrix: list[str] = field(default_factory=list)
    partial_tiles: bool = False
    partial_unrolls: bool = False

    def interpret(self, spec: ScheduleSpec, root: str) -> ParameterLoopNest:
        """Interpret a schedule specification into a LoopNest."""
        loop_nest = ParameterLoopNest(abstract_dims=self.abstract_dims)
        root_node = loop_nest.build_root_node(root)
        self._interpret_spec_into_node(spec, root_node, root, head=[])
        return loop_nest

    def _interpret_spec_into_node(
        self,
        spec: ScheduleSpec,
        node: ParameterLoopNestNode,
        root: str,
        head: list[str],
        axes: dict[str, list[literal]] | None = None,
    ) -> None:
        """Interpret a schedule spec into an existing node (mutates node)."""
        # Track state during interpretation
        previous_cut: dict[str, literal | None] = {a: 0 for a in self.abstract_dims}
        interchange: list[str] = list(head)
        last_split: list[tuple[literal, literal | None]] = []
        sizes: dict[str, literal] = {}
        loop_name: str = ""
        if not axes:
            axes = dict()
        if self.abstract_dim_sizes:
            for a, v in self.abstract_dim_sizes.items():
                sizes[a] = v
                if a not in axes:
                    axes[a] = [v]
        if not axes:
            axes = {a: [] for a in self.abstract_dims}

        for item in spec.items:
            if isinstance(item, SplitDecl):
                self._interpret_split(
                    item=item,
                    node=node,
                    root=root,
                    interchange=interchange,
                    previous_cut=previous_cut,
                    axes=axes,
                    last_split=last_split,
                )
            elif isinstance(item, TileDecl):
                loop_name = self._interpret_tile(
                    item=item,
                    node=node,
                    interchange=interchange,
                    sizes=sizes,
                    axes=axes,
                )
                self._apply_annotations(item.annotations, loop_name, sizes, node)
            elif isinstance(item, AxisDecl):
                _loop_name = self._interpret_axis(item, interchange)
                if _loop_name:
                    loop_name = _loop_name
                annotations = self._matrix_annotations(item)
                self._apply_annotations(annotations, loop_name, sizes, node)

        # Reaplace the placeholder of the last split with its size
        if len(last_split) > 0:
            a0, b0 = last_split[0]
            if isinstance(a0, int) and not isinstance(b0, int):
                a, b = str(b0), str(a0)
            else:
                a, b = str(a0), str(b0)
            node.constraints = [c.replace(a, b) for c in node.constraints]

        # Check that all splits are complete
        for axis, cut in previous_cut.items():
            if (
                cut is not None
                and isinstance(cut, int)
                and cut not in [0, sizes.get(axis, 0)]
            ):
                raise ScheduleInterpretError(
                    f"Splitting of {axis} unachieved (stops at {cut})."
                )

        node.interchange = interchange

    def _interpret_split(
        self,
        item: SplitDecl,
        node: ParameterLoopNestNode,
        root: str,
        interchange: list[str],
        previous_cut: dict[str, literal | None],
        axes: dict[str, list[literal]],
        last_split: list[tuple[literal, literal | None]],
    ) -> None:
        """Interpret a split declaration."""
        axis_name = item.axis
        self._check_axis_existence(axis_name)
        x = item.start
        y = item.end
        z = item.size

        # The only declaration where y (the cut) is None is the
        # last one, so it cannot be the previous one.
        cut = previous_cut[axis_name]

        current_size = axes[axis_name][-1] if axes[axis_name] else None

        # When x (the starting point of the split) is not specified,
        # it is the previous cut
        if x is None:
            x = cut
        assert x is not None

        self._check_splitting_intervals(item, cut, x)

        if axis_name not in node.splits:
            node.splits[axis_name] = {}
        new_dim_index = len(node.splits[axis_name])
        new_dim_name = f"{axis_name}{_SPLIT_LEFT}{new_dim_index}{_SPLIT_RIGHT}"
        new_root_name = f"{root}{_NODE_SEP}{new_dim_name}"

        if z is None:
            # Update the previous cut
            previous_cut[axis_name] = y

            # Save the cutting points of the new dimensions
            node.splits[axis_name][new_dim_name] = x
            interchange.append(new_dim_name)

            inner_size = None
            if y is None:
                y = current_size
            if isinstance(x, int):
                if x == 0:
                    inner_size = y
                elif isinstance(y, int):
                    inner_size = y - x
            if inner_size is None:
                inner_size = root[1:] + new_dim_name
                inner_size = (
                    inner_size.replace(_SPLIT_LEFT, "_")
                    .replace(_SPLIT_RIGHT, "_")
                    .replace(_NODE_SEP, "")
                )
                node.constraints.append(f"{inner_size} <= {y}")
                if isinstance(x, str):
                    node.constraints.append(f"{x} <= {y}")
                node.constraints.append(f"{inner_size} + {x} == {y}")
        else:
            inner_size = z
            x = cut
            y = current_size
            assert x is not None
            # Save the cutting points of the new dimensions
            node.splits[axis_name][new_dim_name] = x
            interchange.append(new_dim_name)
            if isinstance(z, int) and isinstance(x, int):
                previous_cut[axis_name] = x + z
                if not isinstance(y, int):
                    node.constraints.append(f"{z + x} <= {y}")
            elif isinstance(x, int) and x == 0:
                previous_cut[axis_name] = z
                if not isinstance(y, int):
                    node.constraints.append(f"{z} <= {y}")
            else:
                new_cut = root[1:] + new_dim_name
                new_cut = (
                    new_cut.replace(_SPLIT_LEFT, "_")
                    .replace(_SPLIT_RIGHT, "_")
                    .replace(_NODE_SEP, "")
                )
                previous_cut[axis_name] = new_cut
                if len(last_split) > 0:
                    a, b = last_split[0]
                    node.constraints.append(f"{a} <= {b}")
                last_split.append((new_cut, y))
                node.constraints.append(f"{z} + {x} == {new_cut}")

        # Create a child node for the nested schedule
        child_node = ParameterLoopNestNode(
            root=new_root_name,
            tiles={a: {} for a in self.abstract_dims},
            split_origin=ParameterSplitOrigin(axis=axis_name, start=x, end=y),
        )
        node.add_child(child_node)

        # Recursively interpret the nested schedule into the child node
        self._interpret_spec_into_node(
            spec=item.body,
            node=child_node,
            root=new_root_name,
            head=[axis_name],
            axes=deepcopy(axes),
        )

    def _interpret_tile(
        self,
        item: TileDecl,
        node: ParameterLoopNestNode,
        interchange: list[str],
        sizes: dict[str, literal],
        axes: dict[str, list[literal]],
    ) -> str:
        """Interpret a tile declaration. Returns the loop name."""
        self._check_axis_existence(item.axis)
        tile_num = len(node.tiles[item.axis])
        loop_name = f"{item.axis}{tile_num}"
        if isinstance(item.size, int) and item.size <= 0:
            raise ScheduleInterpretError(
                f"`{item}`: tile sizes should be strictly positive."
            )
        node.tiles[item.axis][loop_name] = item.size
        sizes[loop_name] = item.size
        interchange.append(loop_name)
        if item.axis in axes:
            list_axis = axes[item.axis]
        else:
            list_axis = []
            axes[item.axis] = list_axis
        if isinstance(item.size, str):
            partial = item.annotations.partial
            full = item.annotations.full
            if partial or (not full and self.partial_tiles):
                if not list_axis:
                    raise ScheduleInterpretError(
                        f"`{item}`: {item.size} is a partial tile, but its range cannot be computed."
                    )
                old_size = list_axis[-1]
                node.constraints.append(f"{item.size} <= {old_size}")
            else:
                if not self.abstract_dim_sizes:
                    raise ScheduleInterpretError(
                        f"`{item}` is a full tile, but the axis sizes are unknown."
                    )
                s = (
                    ", ".join(map(str, list_axis))
                    if len(list_axis) > 1
                    else str(list_axis[0])
                )
                s = f"{item.size} || {{{s}}}"
                node.constraints.append(s)
        list_axis.append(item.size)

        return loop_name

    def _interpret_axis(
        self,
        item: AxisDecl,
        interchange: list[str],
    ) -> str:
        """Interpret a direct axis reference. Returns the loop name."""
        axis_name = item.axis
        if axis_name in self.abstract_matrix:
            return ""
        self._check_axis_existence(axis_name)

        # Unreachable when built from a Python dict (because keys
        # can't be duplicated).
        if axis_name in interchange:
            raise ScheduleInterpretError(
                f"Axis {axis_name} is scheduled twice (or more)."
            )

        interchange.append(axis_name)
        return axis_name

    def _matrix_annotations(self, item: AxisDecl) -> Annotations:
        """Makes a pack tuple on a matrix name the matrix, like pack=True.

        The tuple's input index must be the matrix's index. Naming the matrix
        lets the output pack become a buffer_at.
        """
        annotations = item.annotations
        pack = annotations.pack
        if item.axis not in self.abstract_matrix or pack is None:
            return annotations
        if not isinstance(pack.matrix, str):
            matrix_idx = self.abstract_matrix.index(item.axis)
            if pack.matrix != matrix_idx:
                raise ScheduleInterpretError(
                    f"{item.axis}: the pack input index should be {matrix_idx}, "
                    f"the index of {item.axis}, not {pack.matrix}."
                )
        return replace(annotations, pack=replace(pack, matrix=item.axis))

    def _check_axis_existence(self, axis: str) -> None:
        """Check that an axis is defined."""
        if axis not in self.abstract_dims:
            raise ScheduleInterpretError(
                f"Axis {axis} is not a defined axis (defined axis: {self.abstract_dims})."
            )

    def _apply_annotations(
        self,
        annotations: Annotations,
        loop_name: str,
        sizes: dict[str, literal],
        node: ParameterLoopNestNode,
    ) -> None:
        """Apply annotations to a loop in the node."""
        if annotations.unroll_specified:
            unroll_factor = annotations.unroll_factor
            if unroll_factor is None:
                # None means "unroll fully" - use the loop size
                if loop_name not in sizes:
                    raise ScheduleInterpretError(
                        f"{loop_name}'s size being unknown, an unroll factor is needed."
                    )
                unroll_factor = sizes[loop_name]
            elif isinstance(unroll_factor, int) and unroll_factor <= 0:
                raise ScheduleInterpretError(
                    f'`{{"unroll" = {unroll_factor}}}`: unroll parameter should be strictly positive.'
                )
            elif isinstance(unroll_factor, str):
                if self.partial_unrolls:
                    node.constraints.append(f"{unroll_factor} <= {sizes[loop_name]}")
                else:
                    node.constraints.append(f"{unroll_factor} || {sizes[loop_name]}")
            node.unroll[loop_name] = unroll_factor

        if annotations.vectorize:
            if isinstance(annotations.vectorize, str):
                node.vectorize_parameters[loop_name] = annotations.vectorize
                node.constraints.append(f"{annotations.vectorize} in {{0, 1}}")
            else:
                node.vectorize.append(loop_name)

        if annotations.parallelize:
            if isinstance(annotations.parallelize, str):
                node.parallelize_parameters[loop_name] = annotations.parallelize
                node.constraints.append(f"{annotations.parallelize} in {{0, 1}}")
            else:
                node.parallelize.append(loop_name)

        if annotations.buffer_specified:
            node.buffer_at[loop_name] = annotations.buffer

        if annotations.pack_specified and annotations.pack is not None:
            pack = annotations.pack
            is_output = False
            if isinstance(pack.matrix, str):
                if pack.matrix not in self.abstract_matrix:
                    raise ScheduleInterpretError(
                        f"{pack.matrix}: a pack on a loop should be a tuple "
                        "(input_idx, mtype, pad[, alignment])."
                    )
                input_idx = self.abstract_matrix.index(pack.matrix)
                is_output = input_idx == len(self.abstract_matrix) - 1
            else:
                input_idx = pack.matrix
            if is_output:
                if pack.layout is not None:
                    raise ScheduleInterpretError(
                        f"{pack.matrix}: the output buffer cannot have a layout."
                    )
                node.buffer_at[loop_name] = pack.mtype
            else:
                node.pack_at.setdefault(loop_name, []).append(
                    ParameterPackSpec(
                        input_idx=input_idx,
                        mtype=pack.mtype,
                        pad=pack.pad,
                        alignment=pack.alignment,
                        layout=pack.layout,
                    )
                )

        if annotations.fuse_producer is not None:
            node.fuse_producer_at[loop_name] = annotations.fuse_producer

        if annotations.fuse_consumer:
            node.fuse_consumer_at.append(loop_name)

        if annotations.gpu_lane is not None:
            node.gpu_lane[loop_name] = annotations.gpu_lane

        if annotations.gpu_warp is not None:
            node.gpu_warp[loop_name] = annotations.gpu_warp

        if annotations.gpu_block is not None:
            node.gpu_block[loop_name] = annotations.gpu_block

        if annotations.gpu_thread is not None:
            node.gpu_thread[loop_name] = annotations.gpu_thread

    def _check_splitting_intervals(
        self,
        item: SplitDecl,
        cut: literal | None,
        x: literal,
    ) -> None:
        """Check that split intervals are valid and contiguous."""
        y = item.end

        if cut is None:
            raise ScheduleInterpretError(f"{item}: {item.axis} already covered.")

        if isinstance(x, int) and isinstance(cut, int):
            if x > cut:
                raise ScheduleInterpretError(
                    f"{item}: splitting doesn't fully cover {item.axis} (jumps from {cut} to {x})."
                )
            elif x < cut:
                raise ScheduleInterpretError(
                    f"{item}: the segment begins at {x} but the previous one ends at {cut}."
                )
        else:
            if x != cut:
                raise ScheduleInterpretError(
                    f"{item}: Splitting ends at {cut} and begins at {x}. These need to be the same."
                )

        if isinstance(x, int) and isinstance(y, int) and x >= y:
            raise ScheduleInterpretError(
                f"{item}: the ending point should be greater than the starting point."
            )


@dataclass(frozen=True)
class Descript:
    """Applies a parsed and interpreted schedule to a Scheduler.

    This class coordinates the parsing, interpretation, and application
    of schedule specifications. The flow is:
    1. Parse: dict -> ScheduleSpec (AST)
    2. Interpret: ScheduleSpec -> ParameterLoopNest
    2.5. Instantiate: ParameterLoopNest -> LoopNest
    3. Validate: LoopNest.check()
    4. Apply: LoopNest -> Scheduler
    """

    abstract_dims: list[str]
    abstract_dim_sizes: dict[str, int] = field(default_factory=dict)
    abstract_matrix: list[str] = field(default_factory=list)
    partial_tiles: bool = False
    partial_unrolls: bool = False

    def loop_nest(self, node_name: str, spec: dict[str, dict[str, Any]] | str):
        if isinstance(spec, str):
            yaml_parser = YAMLParser()
            spec = yaml_parser.parse(spec)

        spec_dict = cast(dict[str, dict[str, Any]], spec)
        constraints = cast(list[str], spec_dict.pop("constraints", []))
        # Parse the specification into an AST
        parser = ScheduleParser()
        ast = parser.parse(spec_dict)

        # Interpret the AST into a LoopNest
        interpreter = ScheduleInterpreter(
            abstract_dims=self.abstract_dims,
            abstract_dim_sizes=self.abstract_dim_sizes,
            abstract_matrix=self.abstract_matrix,
            partial_tiles=self.partial_tiles,
            partial_unrolls=self.partial_unrolls,
        )
        loop_nest = interpreter.interpret(ast, root=node_name)
        root = loop_nest.root_node
        if constraints and root:
            root.constraints += constraints
        return loop_nest

    def apply_sample(
        self,
        loop_nest: ParameterLoopNest | LoopNest,
        sample: dict[str, int],
        scheduler: Scheduler,
    ):
        if isinstance(loop_nest, ParameterLoopNest):
            # Apply the sample
            loop_nest = loop_nest.apply_sample(sample)

        # Validate the loop nest
        loop_nest.check()
        # Apply the schedule to the scheduler
        self._apply_loop_nest(loop_nest, scheduler)

    def apply(
        self,
        node_name: str,
        spec: dict[str, dict[str, Any]] | str,
        scheduler: Scheduler,
        sample: dict[str, int] = {},
    ) -> None:
        """Parse, interpret, validate, and apply a schedule specification.

        Args:
            node_name: The name of the root node to schedule.
            spec: The schedule specification as a nested dict.
            scheduler: The scheduler on which the schedule is applied.

        Raises:
            ScheduleParseError: If the spec cannot be parsed.
            ScheduleInterpretError: If the spec cannot be interpreted.
            ScheduleValidationError: If the resulting schedule is invalid.
        """
        loop_nest = self.loop_nest(node_name, spec)
        self.apply_sample(loop_nest, sample, scheduler)

    def _apply_loop_nest(self, loop_nest: LoopNest, scheduler: Scheduler) -> None:
        """Apply a LoopNest to the scheduler."""
        scheduler.set_dims(self.abstract_dims)

        if loop_nest.root_node is not None:
            self._apply_node(loop_nest.root_node, scheduler)

    def _apply_node(self, node: LoopNestNode, scheduler: Scheduler) -> None:
        """Recursively apply a LoopNestNode and its children to the scheduler."""
        root = node.root
        for d, s in node.splits.items():
            scheduler.split(d, s, root=root)

        for d, s in node.tiles.items():
            scheduler.tile(d, s, root=root)

        scheduler.interchange(node.interchange, root=root)
        scheduler.vectorize(node.vectorize, root=root)
        scheduler.parallelize(node.parallelize, root=root)
        scheduler.unroll(node.unroll, root=root)

        for axis, mtype in node.buffer_at.items():
            scheduler.buffer_at(axis, mtype=mtype, root=root)

        for axis, packs in node.pack_at.items():
            for pack in packs:
                scheduler.pack_at(
                    axis,
                    pack.input_idx,
                    mtype=pack.mtype,
                    pad=pack.pad,
                    alignment=pack.alignment,
                    root=root,
                    layout=str(pack.layout) if pack.layout is not None else None,
                )

        for axis, input_idx in node.fuse_producer_at.items():
            scheduler.fuse_producer_at(axis, input_idx, root=root)

        for axis in node.fuse_consumer_at:
            scheduler.fuse_consumer_at(axis, root=root)

        if node.gpu_lane:
            sorted_keys = sorted(
                (k for k, v in node.gpu_lane.items() if v is not None),
                key=lambda k: node.gpu_lane[k],
            )
            scheduler.gpu_lane(sorted_keys, root=root)

        if node.gpu_warp:
            sorted_keys = sorted(
                (k for k, v in node.gpu_warp.items() if v is not None),
                key=lambda k: node.gpu_warp[k],
            )
            scheduler.gpu_warp(sorted_keys, root=root)

        if node.gpu_block:
            sorted_keys = sorted(
                (k for k, v in node.gpu_block.items() if v is not None),
                key=lambda k: node.gpu_block[k],
            )
            scheduler.gpu_block(sorted_keys, root=root)

        if node.gpu_thread:
            sorted_keys = sorted(
                (k for k, v in node.gpu_thread.items() if v is not None),
                key=lambda k: node.gpu_thread[k],
            )
            scheduler.gpu_thread(sorted_keys, root=root)

        # Recursively apply children
        for child in node.children:
            self._apply_node(child, scheduler)
