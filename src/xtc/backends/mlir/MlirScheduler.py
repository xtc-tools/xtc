#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from typing import cast

from typing_extensions import override

from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.loop_nest import LoopNest
from xtc.schedules.loop_nest_builder import LoopNestBuilder

import xtc.itf as itf
import xtc.backends.mlir as backend

from .MlirNodeScheduler import MlirNodeScheduler, MlirNodeSchedule

__all__ = [
    "MlirScheduler",
    "MlirSchedule",
]


class MlirScheduler(itf.schd.Scheduler):
    def __init__(
        self,
        backend: "backend.MlirBackend",
        nodes_schedulers: list["MlirScheduler"] | None = None,
        nodes: list[str] | None = None,
        default_node: str | None = None,
    ) -> None:
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        self._backend = backend
        # MLIR extensions
        self.mlir_extensions: dict[str, bool] = {}
        if isinstance(backend, MlirGraphBackend):
            if nodes_schedulers is None:
                if nodes is None:
                    self._nodes_schedulers = [
                        MlirScheduler(node_impl) for node_impl in backend.nodes.values()
                    ]
                else:
                    self._nodes_schedulers = [
                        MlirScheduler(backend.nodes[name]) for name in nodes
                    ]
            else:
                self._nodes_schedulers = nodes_schedulers

            if default_node is None:
                candidate_nodes = [
                    scheduler
                    for scheduler in self._nodes_schedulers
                    if cast(MlirNodeBackend, scheduler.backend).is_root
                ] or self._nodes_schedulers
            else:
                candidate_nodes = [
                    scheduler
                    for scheduler in self._nodes_schedulers
                    if scheduler._current_scheduler.node_name == default_node
                ]

            self._node_scheduler: MlirNodeScheduler | None = (
                candidate_nodes[-1]._current_scheduler
                if len(candidate_nodes) > 0
                else None
            )
        else:
            assert isinstance(backend, MlirNodeBackend)
            assert nodes_schedulers is None
            assert nodes is None
            assert default_node is None
            self._nodes_schedulers = [self]
            self._node_scheduler = MlirNodeScheduler(
                node_name=backend.payload_name,
                node_ident=backend.op_id_attribute,
                dims=list(backend.dims),
                np_inputs_spec=backend.np_inputs_spec,
                loop_stamps=backend.loop_stamps,
            )

    @property
    def _default_node_name(self) -> str:
        return self._current_scheduler.node_name

    @property
    def _current_scheduler(self) -> MlirNodeScheduler:
        assert self._node_scheduler is not None
        return self._node_scheduler

    @property
    @override
    def backend(self) -> itf.back.Backend:
        return self._backend

    def _require_extension(self, extension: str, weak: bool = False):
        if (
            extension in self.mlir_extensions
            and self.mlir_extensions[extension] == True
        ):
            return
        self.mlir_extensions[extension] = weak

    @override
    def schedule(self) -> itf.schd.Schedule:
        from .MlirGraphBackend import MlirGraphBackend
        from .MlirNodeBackend import MlirNodeBackend

        if isinstance(self._backend, MlirGraphBackend):
            nodes_schedules = [
                scheduler._current_scheduler.get_node_schedule()
                for scheduler in self._nodes_schedulers
            ]
        else:
            assert isinstance(self._backend, MlirNodeBackend)
            nodes_schedules = [self._current_scheduler.get_node_schedule()]
        # verify the schedule
        if self._node_scheduler:
            self.get_loop_nest().check()
        return MlirSchedule(
            scheduler=self,
            nodes_schedules=nodes_schedules,
            mlir_extensions=self.mlir_extensions,
        )

    @override
    def set_dims(self, dims: list[str]) -> None:
        self._current_scheduler.set_dims(dims)

    @override
    def split(
        self, dim: str, segments: dict[str, int], root: str = DEFAULT_ROOT
    ) -> None:
        self._current_scheduler.split(dim, segments, root=root)

    @override
    def tile(self, dim: str, tiles: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.tile(dim, tiles, root=root)

    @override
    def interchange(self, permutation: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.interchange(permutation, root=root)

    @override
    def buffer_at(
        self, axis: str, mtype: str | None = None, root: str = DEFAULT_ROOT
    ) -> None:
        assert mtype is None or mtype == "global"
        # TODO: not implemented for now
        pass

    @override
    def pack_at(
        self,
        axis: str,
        input_idx: int,
        mtype: str | None = None,
        pad: bool = False,
        alignment: int | None = None,
        root: str = DEFAULT_ROOT,
        layout: str | None = None,
    ) -> None:
        assert mtype is None or mtype in ("global", "local", "shared")
        if mtype in ("shared", "local"):
            # Shared memory is packed for GPUs by promote_shared_memory.
            # TODO: mtype local does nothing
            if layout is not None:
                raise NotImplementedError(
                    f"MLIR: pack_at layout in {mtype} memory is not supported"
                )
        else:
            # Global memory is packed by the xtc transform dialect, on memrefs
            # and tensors, with the identity layout by default
            # SDist, when available, packs memrefs without a layout, padding or
            # async copies
            if layout is None and not pad and alignment is None:
                self._require_extension("sdist", weak=True)
        self._current_scheduler.pack_at(
            axis, input_idx, mtype, pad, alignment, root=root, layout=layout
        )

    @override
    def vectorize(
        self,
        axes: list[str] | dict[str, int | None],
        root: str = DEFAULT_ROOT,
    ) -> None:
        self._current_scheduler.vectorize(axes, root=root)

    @override
    def parallelize(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.parallelize(axes, root=root)

    @override
    def unroll(self, unrolls: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.unroll(unrolls, root=root)

    @override
    def fuse_producer_at(
        self, axis: str, input_idx: int, root: str = DEFAULT_ROOT
    ) -> None:
        self._current_scheduler.fuse_producer_at(axis, input_idx, root=root)

    @override
    def fuse_consumer_at(self, axis: str, root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.fuse_consumer_at(axis, root=root)

    @override
    def define_memory_mesh(self, axes: dict[str, int]) -> None:
        self._require_extension("sdist")
        self._current_scheduler.define_memory_mesh(axes)

    @override
    def define_processor_mesh(self, axes: dict[str, int]) -> None:
        self._require_extension("sdist")
        self._current_scheduler.define_processor_mesh(axes)

    @override
    def distribute(
        self, axis: str, processor_axis: str, root: str = DEFAULT_ROOT
    ) -> None:
        self._require_extension("sdist")
        self._current_scheduler.distribute(axis, processor_axis, root=root)

    @override
    def distributed_buffer_at(
        self,
        axis: str,
        input_idx: int,
        memory_axes: list[str],
        root: str = DEFAULT_ROOT,
    ) -> None:
        self._require_extension("sdist")
        self._current_scheduler.distributed_buffer_at(
            axis, input_idx, memory_axes, root=root
        )

    @override
    def gpu_lane(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.map_gpu_lanes(axes, root=root)

    @override
    def gpu_warp(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.map_gpu_warps(axes, root=root)

    @override
    def gpu_thread(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.map_gpu_threads(axes, root=root)

    @override
    def gpu_block(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        self._current_scheduler.map_gpu_blocks(axes, root=root)

    @override
    def get_loop_nest(self) -> LoopNest:
        node_schedule = self._current_scheduler.get_node_schedule()
        return LoopNestBuilder.from_plain_node_schedule(node_schedule)


class MlirSchedule(itf.schd.Schedule):
    def __init__(
        self,
        scheduler: MlirScheduler,
        nodes_schedules: list[MlirNodeSchedule],
        mlir_extensions: dict[str, bool],
    ) -> None:
        self._scheduler = scheduler
        self._nodes_schedules = nodes_schedules
        self._mlir_extensions = mlir_extensions

    @property
    def schedule_impl(self) -> list[MlirNodeSchedule]:
        return self._nodes_schedules

    @property
    @override
    def scheduler(self) -> itf.schd.Scheduler:
        return self._scheduler

    @property
    def mlir_extensions(self) -> dict[str, bool]:
        return self._mlir_extensions

    @override
    def __str__(self) -> str:
        return str(self._nodes_schedules)
