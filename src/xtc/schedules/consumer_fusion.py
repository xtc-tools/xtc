#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
"""Backend independent detection of the consumer chain of a fused producer.

A view adapts a backend representation (xtc graph, MLIR IR, ...) to the
ConsumerGraphView protocol, consumer_chain then walks it with common rules.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from xtc.itf.graph import Graph
from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.loop_names import basename, make_loop_name, parent_name
from xtc.schedules.plain_schedule import PlainNodeSchedule

__all__ = [
    "OpAccess",
    "FusedConsumer",
    "ConsumerGraphView",
    "XTCGraphConsumerView",
    "consumer_chain",
    "consumer_schedule",
]


@dataclass(frozen=True)
class OpAccess:
    """Access description of an op, dims are referred to by index.

    Attributes:
        all_parallel: True if all the op dims are parallel.
        operand_maps: for each operand, for each tensor axis, the dim index
            accessing it, or None if the access is not a plain dim.
        output_map: same as operand_maps for the (single) output.
    """

    all_parallel: bool
    operand_maps: tuple[tuple[int | None, ...], ...]
    output_map: tuple[int | None, ...]


@dataclass(frozen=True)
class FusedConsumer:
    """A consumer fused in the loops of a producer.

    Attributes:
        name: the consumer identifier in the view.
        aligned: True if the consumer is elementwise with accesses aligned on
            the producer, i.e. eligible for the replication of the producer
            schedule.
        dim_map: producer dim index to consumer dim index, empty if not
            aligned.
    """

    name: str
    aligned: bool
    dim_map: dict[int, int] = field(default_factory=dict[int, int])


class ConsumerGraphView(Protocol):
    def access(self, name: str) -> OpAccess:
        """Returns the accesses of the op."""
        ...

    def uses(self, name: str) -> Sequence[tuple[str | None, int]]:
        """Returns the uses of the single output of the op.

        Each use is the consumer name and operand index. The name is None if
        the use is not a fusable op (graph output, non linalg op, ...).
        """
        ...

    def defined_before(self, consumer: str, operand_idx: int, root: str) -> bool:
        """Returns True if the operand of the consumer is available before root."""
        ...


def _is_aligned(
    view: ConsumerGraphView, consumer: str, operand_idx: int, root: str
) -> bool:
    # elementwise with identity accesses, other operands available before root
    access = view.access(consumer)
    if not access.all_parallel or operand_idx >= len(access.operand_maps):
        return False
    identity = tuple(range(len(view.access(root).output_map)))
    return (
        access.output_map == identity
        and access.operand_maps[operand_idx] == identity
        and all(
            view.defined_before(consumer, idx, root)
            for idx in range(len(access.operand_maps))
            if idx != operand_idx
        )
    )


def consumer_chain(view: ConsumerGraphView, root: str) -> list[FusedConsumer]:
    """Returns the consumers of root that can be fused in its loops.

    The first consumer is always returned, if it is not aligned on root the
    chain stops there. The chain then extends while the op has a single use,
    and its consumer is aligned on it.

    Args:
        view: the graph view
        root: the producer name in the view

    Returns:
        The chain of fused consumers, starting at the first consumer.
    """
    first = next(((name, idx) for name, idx in view.uses(root) if name), None)
    if first is None:
        return []
    name, operand_idx = first
    if not _is_aligned(view, name, operand_idx, root):
        return [FusedConsumer(name, aligned=False)]
    # Accesses are identities, consumer dims are the root output axes
    root_output = view.access(root).output_map
    dim_map = {dim: axis for axis, dim in enumerate(root_output) if dim is not None}
    chain: list[FusedConsumer] = []
    while True:
        chain.append(FusedConsumer(name, aligned=True, dim_map=dict(dim_map)))
        uses = view.uses(name)
        if len(uses) != 1:
            break
        next_name, operand_idx = uses[0]
        if next_name is None or not _is_aligned(view, next_name, operand_idx, root):
            break
        name = next_name
    return chain


def consumer_schedule(
    producer: PlainNodeSchedule,
    consumer: FusedConsumer,
    fuse_axis: str,
    node_name: str,
    node_ident: str,
) -> PlainNodeSchedule | None:
    """Returns the schedule of a consumer fused at fuse_axis in the producer loops.

    The consumer replicates the producer loops below fuse_axis, restricted to
    the dims mapped to the consumer. Each consumer loop is named after the
    producer loop it replicates, prefixed by the consumer name. For each dim,
    the first loop below fuse_axis is the consumer base loop, the next ones
    are its tiles. The replicated loops inherit vectorization, parallelization,
    and unroll factors.

    Args:
        producer: the producer schedule
        consumer: the fused consumer
        fuse_axis: the producer loop the consumer is fused into
        node_name: the consumer node name
        node_ident: the consumer node identifier

    Returns:
        The consumer schedule, or None if the consumer is not aligned or there
        is no loop to replicate.
    """
    if not consumer.aligned:
        return None
    prefix = re.sub(r"\W", "_", node_name) + "_"
    permutation = producer.permutation[parent_name(fuse_axis)]
    renamed: dict[str, str] = {}
    tiles: dict[str, dict[str, int]] = {}
    base_of: dict[str, str] = {}
    for loop in permutation[permutation.index(fuse_axis) + 1 :]:
        if not (producer.is_base(loop) or producer.is_tile(loop)):
            continue
        dim = producer.dim_of_tile(loop)
        if producer.index_of_dim(dim) not in consumer.dim_map:
            continue
        renamed[loop] = make_loop_name(DEFAULT_ROOT, prefix + basename(loop))
        if dim not in base_of:
            base_of[dim] = renamed[loop]
            tiles[renamed[loop]] = {}
        else:
            size = producer.size_of_tile(loop)
            assert size is not None
            tiles[base_of[dim]][renamed[loop]] = size
    if not renamed:
        return None
    # consumer dims are named after their base loop, or the producer dim
    dims = [""] * len(consumer.dim_map)
    for prod_idx, cons_idx in consumer.dim_map.items():
        dim = producer.dims[prod_idx]
        dims[cons_idx] = basename(base_of[dim]) if dim in base_of else prefix + dim

    def copy_loops(loops: list[str]) -> list[str]:
        return [renamed[loop] for loop in loops if loop in renamed]

    return PlainNodeSchedule(
        node_name=node_name,
        node_ident=node_ident,
        dims=dims,
        loop_stamps=[],
        splits={},
        tiles=tiles,
        permutation={DEFAULT_ROOT: list(renamed.values())},
        vectorization=copy_loops(producer.vectorization),
        parallelization=copy_loops(producer.parallelization),
        unrolling={
            renamed[loop]: factor
            for loop, factor in producer.unrolling.items()
            if loop in renamed
        },
        packed_buffers={},
        write_buffers={},
        memory_mesh={},
        processor_mesh={},
        distribution={},
        distributed_buffers={},
        fused_producers=[],
        fused_consumers=[],
        externals={},
        gpu_blocks=[],
        gpu_threads=[],
        gpu_lanes=[],
        gpu_warps=[],
    )


class XTCGraphConsumerView:
    """ConsumerGraphView of a graph, ops are referred to by node name."""

    def __init__(self, graph: Graph) -> None:
        self._graph = graph
        self._nodes = list(graph.nodes.values())
        self._by_name = {node.name: node for node in self._nodes}

    def access(self, name: str) -> OpAccess:
        operation = self._by_name[name].operation
        dims, inps_maps, outs_maps = operation.accesses_maps
        dims_idx = {dim: idx for idx, dim in enumerate(dims)}

        def to_idx(access_map: Sequence[str]) -> tuple[int | None, ...]:
            return tuple(dims_idx.get(axis) for axis in access_map)

        return OpAccess(
            all_parallel=len(operation.dims_kind("P")) == len(dims),
            operand_maps=tuple(to_idx(inp_map) for inp_map in inps_maps),
            output_map=to_idx(outs_maps[0]),
        )

    def uses(self, name: str) -> Sequence[tuple[str | None, int]]:
        value = self._by_name[name].outputs[0]
        uses: list[tuple[str | None, int]] = [
            (node.name, idx)
            for node in self._nodes
            for idx, inp in enumerate(node.inputs)
            if inp == value
        ]
        if value in self._graph.outputs:
            uses.append((None, 0))
        return uses

    def defined_before(self, consumer: str, operand_idx: int, root: str) -> bool:
        value = self._by_name[consumer].inputs[operand_idx]
        if value in self._graph.inputs:
            return True
        for node in self._nodes:
            if node.name == root:
                return False
            if value in node.outputs:
                return True
        return False
