#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from dataclasses import dataclass

from mlir import ir
from mlir.dialects import linalg, transform
from mlir.dialects.transform import (
    NamedSequenceOp,
    structured,
    vector,
    memref,
    get_parent_op,
)
from mlir.dialects.transform.structured import (
    TileUsingForallOp,
    TileUsingForOp,
    VectorizeOp,
)
from mlir.dialects.transform.structured import (
    structured_match,
    ApplyFoldUnitExtentDimsViaSlicesPatternsOp,
    MatchInterfaceEnum,
    FuseIntoContainingOp,
)
from mlir.dialects.transform.gpu import (
    MapForallToBlocks,
    MapNestedForallToThreads,
)
from mlir.dialects.transform.loop import loop_unroll
from mlir.dialects.transform import SplitHandleOp
from mlir.ir import (
    Location,
    InsertionPoint,
    OpView,
    UnitAttr,
    OpResult,
    Attribute,
    ArrayAttr,
)
from mlir.passmanager import PassManager
from mlir.ir import Module

import xtc.backends.mlir.MlirBindingsExtensions as binding_extensions

# Import SDist if available
try:
    from mlir_sdist.dialects.transform import sdist as sdist_transform
except ImportError:
    sdist_transform = None
    pass

from xtc.itf.schd.scheduler import DEFAULT_ROOT
from xtc.schedules.loop_names import make_loop_name, parent_name, basename
from xtc.schedules.consumer_fusion import OpAccess, consumer_chain, consumer_schedule
from xtc.utils.ext_tools import transform_opts

from .MlirProgram import RawMlirProgram
from .MlirScheduler import MlirSchedule, MlirNodeSchedule
from .MlirTarget import MlirTarget


_VECTO_SEQ_NAME = "_vecto"
_SUPER_VECTORIZE_SEQ_NAME = "_super_vectorize"
_POST_BUFFERIZE_SEQ_NAME = "_post_bufferize"
_GPU_DIM = ["x", "y", "z"]


@dataclass
class SchedulingState:
    all_loops: dict[str, OpResult]
    handle: OpResult
    prev_container: None | OpResult


@dataclass
class SplitState:
    # Explicit, flattened split maps
    all_splits_by_loop: dict[str, int]
    # loop -> dim
    loop_dim_by_split: dict[str, str]
    # For each loop to split, store the next (todo) cutting point
    prev_split_size: dict[str, int]
    # For each loop to split, store the previous (done) cutting point
    next_split_size: dict[str, int]
    #
    root: str

    def __init__(self, splits: dict[str, dict[str, int]], root: str):
        self.all_splits_by_loop: dict[str, int] = {
            loop: cut
            for sub_splits in splits.values()
            for loop, cut in sub_splits.items()
            if parent_name(loop) == root
        }
        self.loop_dim_by_split: dict[str, str] = {
            loop: dim
            for dim, splits in splits.items()
            for loop in splits
            if parent_name(loop) == root
        }
        self.prev_split_size = {loop: 0 for loop in self.all_splits_by_loop}
        loops_to_split: list[str] = list(self.all_splits_by_loop)
        self.next_split_size: dict[str, int] = {
            loops_to_split[i]: self.all_splits_by_loop[loops_to_split[i + 1]]
            for i in range(len(loops_to_split) - 1)
        }
        self.root = root

    def chunk_size(self, loop_name: str) -> int:
        return self.next_split_size[loop_name] - self.prev_split_size[loop_name]

    def must_be_splitted(self, loop_name: str) -> bool:
        return loop_name in self.next_split_size

    def if_last_chunk(self, loop_name: str) -> bool:
        return loop_name in self.loop_dim_by_split and loop_name != self.root

    def move_forward(self, loop_name: str):
        offset = self.chunk_size(loop_name)
        self.prev_split_size[loop_name] += offset
        self.next_split_size[loop_name] += offset


class MlirProgramInsertTransformPass:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
        target: MlirTarget,
        mlir_schedule: MlirSchedule | None = None,
        concluding_passes: list[str] = [],
        always_vectorize: bool = True,
        vectors_size: int | None = None,
        using_tensors: bool = False,
    ) -> None:
        self._mlir_program = mlir_program
        self._target = target
        self._mlir_schedule = mlir_schedule
        self._loc = Location.unknown(self._mlir_program.mlir_context)
        self._concluding_passes = concluding_passes
        self._always_vectorize = always_vectorize
        self._vectors_size = vectors_size
        self._using_tensors = using_tensors
        self._super_vectorize = self._vectors_size is not None
        self._vecto_sequence: NamedSequenceOp | None = None
        self._super_vectorize_sequence: NamedSequenceOp | None = None
        self._post_bufferize_sequence: NamedSequenceOp | None = None
        self._named_sequence: NamedSequenceOp | None = None
        self._gpu_block_order: ArrayAttr | None = None
        self._nodes_schedules = (
            self._mlir_schedule.schedule_impl if self._mlir_schedule is not None else []
        )

    def run(self) -> None:
        if self._mlir_schedule is None:
            return
        with (
            InsertionPoint(self._mlir_program.mlir_module.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            self._mlir_program.mlir_module.operation.attributes[
                "transform.with_named_sequence"
            ] = UnitAttr.get()

            self._vecto_sequence = NamedSequenceOp(
                _VECTO_SEQ_NAME,
                [transform.AnyOpType.get()],
                [],
                arg_attrs=[{"transform.consumed": UnitAttr.get()}],
            )
            if self._using_tensors:
                self._post_bufferize_sequence = NamedSequenceOp(
                    _POST_BUFFERIZE_SEQ_NAME,
                    [transform.AnyOpType.get()],
                    [],
                    arg_attrs=[{"transform.readonly": UnitAttr.get()}],
                )
                assert self._post_bufferize_sequence is not None
                with InsertionPoint(self._post_bufferize_sequence.body):
                    transform.YieldOp([])
            if self._super_vectorize:
                self._super_vectorize_sequence = NamedSequenceOp(
                    _SUPER_VECTORIZE_SEQ_NAME,
                    [transform.AnyOpType.get()],
                    [transform.AnyOpType.get()],
                    arg_attrs=[{"transform.consumed": UnitAttr.get()}],
                )
            self._named_sequence = NamedSequenceOp(
                "__transform_main",
                [transform.AnyOpType.get()],
                [],
                arg_attrs=[{"transform.readonly": UnitAttr.get()}],
            )
        assert self._vecto_sequence is not None
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._vecto_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            VectorizeOp(self._vecto_sequence.bodyTarget)
            transform.YieldOp([])
        if self._super_vectorize:
            assert self._super_vectorize_sequence is not None
            assert self._vectors_size is not None
            with (
                InsertionPoint.at_block_begin(self._super_vectorize_sequence.body),
                self._mlir_program.mlir_context,
                self._loc,
            ):
                op_result = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    self._super_vectorize_sequence.bodyTarget,
                    pass_name="affine-super-vectorize",
                    options={"virtual-vector-size": self._vectors_size},
                )
                transform.YieldOp([op_result.result])
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            if len(self._nodes_schedules) > 0:
                self._implement()
            else:
                transform.YieldOp([])

    def _generate_scheduling(self) -> OpResult:
        assert self._named_sequence is not None
        handle = None

        unscheduled_handles: set[str | None] = set()
        fused_producers = self._collect_fused_producers(unscheduled_handles)
        schedules_by_ident = {s.node_ident: s for s in self._nodes_schedules}
        cast_string: set[str] = set()
        for schedule in self._nodes_schedules:
            cast_sched = schedules_by_ident.get(f"{schedule.node_ident}cast_")
            cast_sched_check = (
                cast_sched is not None
                and self._using_tensors
                and not schedule.gpu_blocks
                and not schedule.gpu_threads
                and not schedule.gpu_lanes
                and not schedule.gpu_warps
            )

            if cast_sched_check:
                unscheduled_handles.add(f"{schedule.node_ident}cast_")
                cast_string.add(f"{schedule.node_ident}cast_")

        for schedule in self._nodes_schedules:
            if schedule.node_ident in unscheduled_handles:
                continue
            cast_sched_check = f"{schedule.node_ident}cast_" in cast_string
            self._create_sdist_meshes(schedule)
            handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=self._named_sequence.bodyTarget,
                op_attrs={schedule.node_ident: UnitAttr.get()},
            )

            if schedule.permutation:
                scheduling_state = self._generate_node_scheduling(
                    schedule=schedule,
                    root=list(schedule.permutation)[0],
                    handle=handle,
                    producer_fuse_axes=fused_producers.get(schedule.node_ident),
                )
                if schedule.vectorization or self._always_vectorize:
                    self._post_vectorize(scheduling_state, schedule)

                # GPU mapping
                if schedule.gpu_blocks:
                    self._gpu_mapping(
                        schedule,
                        scheduling_state,
                    )
                handle = scheduling_state.handle

                if schedule.fused_consumers:
                    self._fuse_consumers_into_loops(
                        schedule,
                        scheduling_state,
                        unscheduled_handles,
                        schedules_by_ident,
                    )

        assert handle, "At least 1 operation should have been processed"
        return handle

    def _create_sdist_meshes(self, schedule: MlirNodeSchedule) -> None:
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            if len(schedule.memory_mesh) > 0:
                mesh = [
                    {axis_name: axis_size}
                    for axis_name, axis_size in schedule.memory_mesh.items()
                ]
                assert sdist_transform is not None
                sdist_transform.SDistCreateMemoryMeshOp(
                    self._named_sequence.bodyTarget,
                    name="memory_mesh",
                    mesh=mesh,
                )
            if len(schedule.processor_mesh) > 0:
                mesh = [
                    {axis_name: axis_size}
                    for axis_name, axis_size in schedule.processor_mesh.items()
                ]
                assert sdist_transform is not None
                sdist_transform.SDistCreateProcessorMeshOp(
                    self._named_sequence.bodyTarget,
                    name="processor_mesh",
                    memory_mesh="memory_mesh",
                    mesh=mesh,
                )

    def _implement(self) -> None:
        assert self._named_sequence is not None
        with (
            InsertionPoint.at_block_begin(self._named_sequence.body),
            self._mlir_program.mlir_context,
            self._loc,
        ):
            handle = self._generate_scheduling()
            if self._super_vectorize:
                handle = get_parent_op(
                    transform.AnyOpType.get(),
                    handle,
                    isolated_from_above=True,
                )
                handle = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(),
                    handle,
                    pass_name="convert-linalg-to-affine-loops",
                )
                handle = transform.IncludeOp(
                    results_=[transform.AnyOpType.get()],
                    target=_SUPER_VECTORIZE_SEQ_NAME,
                    failure_propagation_mode=2,
                    operands_=[handle],
                )

            for p in self._concluding_passes:
                handle = transform.ApplyRegisteredPassOp(
                    transform.AnyOpType.get(), handle, pass_name=p
                )
            transform.YieldOp([])

    def _generate_node_scheduling(
        self,
        schedule: MlirNodeSchedule,
        root: str,
        handle: OpResult,
        producer_fuse_axes: dict[str, list[str]] | None,
    ) -> SchedulingState:
        sched_state = SchedulingState({}, handle, None)
        split_state = SplitState(schedule.splits, root)
        tiles_sizes_by_loops = self._generate_tiling_insns(schedule)
        permutation = schedule.permutation[root]
        if not permutation:
            return sched_state
        gpu_material = True
        gpu_mat_thread = True
        gpu_warp_thread = True
        # Materialize the loops
        for loop_name in permutation:
            # Manage the splits
            if split_state.must_be_splitted(loop_name):
                self._split_section(loop_name, split_state, sched_state, schedule)
                continue
            elif split_state.if_last_chunk(loop_name):
                self._recursive_scheduling(
                    schedule=schedule, root=loop_name, sched_state=sched_state
                )
                continue
            axis_split = split_state.loop_dim_by_split.get(root)
            if axis_split is not None and not (
                schedule.is_base(loop_name) or schedule.is_tile(loop_name)
            ):
                loop_name = make_loop_name(root, axis_split)
            # Bufferization
            if loop_name in schedule.distributed_buffers.keys():
                self._distribute_buffer(
                    loop_name=loop_name,
                    schedule=schedule,
                    sched_state=sched_state,
                )
            if loop_name in schedule.packed_buffers.keys():
                self._pack_buffer(
                    loop_name=loop_name,
                    schedule=schedule,
                    sched_state=sched_state,
                )

            # Manage the strip-mining
            if loop_name in schedule.vectorization:
                self._vectorize(sched_state, self._vector_sizes_for(schedule))
                break
            elif loop_name in tiles_sizes_by_loops:
                if loop_name in schedule.gpu_blocks:
                    if gpu_material:
                        self._gpu_strip_mine(
                            loop_name=loop_name,
                            schedule=schedule,
                            sched_state=sched_state,
                            gpu_list=schedule.gpu_blocks,
                            permutation=permutation,
                            tiles_sizes_by_loops=tiles_sizes_by_loops,
                        )
                        gpu_material = False
                elif loop_name in schedule.gpu_warps:
                    if gpu_warp_thread:
                        self._gpu_strip_mine(
                            loop_name=loop_name,
                            schedule=schedule,
                            sched_state=sched_state,
                            gpu_list=schedule.gpu_warps,
                            permutation=permutation,
                            tiles_sizes_by_loops=tiles_sizes_by_loops,
                        )
                        gpu_warp_thread = False
                elif loop_name in schedule.gpu_threads:
                    if gpu_mat_thread:
                        self._gpu_strip_mine(
                            loop_name=loop_name,
                            schedule=schedule,
                            sched_state=sched_state,
                            gpu_list=schedule.gpu_threads,
                            permutation=permutation,
                            tiles_sizes_by_loops=tiles_sizes_by_loops,
                        )
                        gpu_mat_thread = False
                elif loop_name in schedule.gpu_lanes:
                    if gpu_mat_thread:
                        self._gpu_strip_mine(
                            loop_name=loop_name,
                            schedule=schedule,
                            sched_state=sched_state,
                            gpu_list=schedule.gpu_lanes,
                            permutation=permutation,
                            tiles_sizes_by_loops=tiles_sizes_by_loops,
                        )
                        gpu_mat_thread = False
                else:
                    self._strip_mine(
                        loop_name=loop_name,
                        tiling_vector=tiles_sizes_by_loops[loop_name],
                        mapping_order=[],
                        schedule=schedule,
                        sched_state=sched_state,
                    )
                if loop_name in schedule.distribution:
                    self._distribute_loop(loop_name, schedule, sched_state)
            # Fuse the producers
            if producer_fuse_axes and loop_name in producer_fuse_axes:
                self._fuse_producers_into_loop(
                    loop_name, producer_fuse_axes, schedule, sched_state
                )

        # For now on, the focus is on the outermost loop
        if sched_state.all_loops:
            sched_state.handle = next(iter(sched_state.all_loops.values()))

        # Unrolling
        if schedule.unrolling:
            self._unroll(permutation, schedule, sched_state)

        return sched_state

    def _fuse_consumers_into_loops(
        self,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        unscheduled_handles: set[str | None],
        schedules_by_ident: dict[str, MlirNodeSchedule],
    ):
        xtc_transform = binding_extensions.module("mlir.xtc_transform")
        if xtc_transform is None:
            raise ImportError(
                "mlir.xtc_transform module not installed, required for FuseConsumerOp"
            )
        assert self._named_sequence is not None
        assert len(schedule.fused_consumers) == 1

        fuse_axis, chain = schedule.fused_consumers[0]
        fuse_root = parent_name(fuse_axis)
        view = MlirIRConsumerView(self._mlir_program.mlir_module)
        if not view.has_op(schedule.node_ident):
            return
        chain_consumers = consumer_chain(view, schedule.node_ident)
        if not chain_consumers:
            return
        # when only fusing one consumer, still include the cast if present
        if not chain:
            is_cast = chain_consumers[0].name == f"{schedule.node_ident}cast_"
            chain_consumers = chain_consumers[: 2 if is_cast else 1]
        fuse_loop_dims: list[str] = []
        # fuse consumer into all loops until the fuse axis
        for loop_dim in schedule.permutation[fuse_root]:
            # gpu_blocks turn into one combined forall annotated with the innermost dim
            if loop_dim in schedule.gpu_blocks and loop_dim != schedule.gpu_blocks[-1]:
                continue
            fuse_loop_dims.append(loop_dim)
            if loop_dim == fuse_axis:
                break
        # the loops the consumers are fused into, by name
        fuse_loops = {dim: sched_state.all_loops[dim] for dim in fuse_loop_dims}

        def fuse(name: str) -> OpResult:
            assert self._named_sequence is not None
            unscheduled_handles.add(name)
            handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=self._named_sequence.bodyTarget,
                op_attrs={name: UnitAttr.get()},
            )
            op = xtc_transform.FuseConsumerOp(
                handle, list(fuse_loops.values()), in_place=True
            )
            for loop_dim, new_loop in zip(list(fuse_loops), op.new_loops):
                fuse_loops[loop_dim] = new_loop
            return op.tiled_consumer

        first, *rest = chain_consumers
        tiled_first = fuse(first.name)
        # the first consumer replicates the producer loops below the fusion
        derived = None
        if fuse_loop_dims:
            first_sched = schedules_by_ident.get(first.name)
            derived = consumer_schedule(
                schedule,
                first,
                fuse_loop_dims[-1],
                first_sched.node_name if first_sched else first.name,
                first.name,
            )
        if derived is not None:
            # Defer vectorization and unrolling until the whole chain is fused.
            loop_schedule = MlirNodeSchedule(
                **{
                    **vars(derived),
                    "permutation": {
                        DEFAULT_ROOT: [
                            loop
                            for loop in derived.permutation[DEFAULT_ROOT]
                            if loop not in derived.vectorization
                        ]
                    },
                    "vectorization": [],
                    "unrolling": {},
                }
            )
            cons_state = self._generate_node_scheduling(
                loop_schedule, DEFAULT_ROOT, tiled_first, None
            )
            fuse_loops.update(cons_state.all_loops)
        # the next consumers are fused in the first consumer loops
        for consumer in rest:
            fuse(consumer.name)
        # vectorize all the consumers at once, they share the innermost loop
        if derived is not None and derived.vectorization:
            last_consumer = structured_match(
                results_=transform.AnyOpType.get(),
                target=list(fuse_loops.values())[-1],
                op_attrs={chain_consumers[-1].name: UnitAttr.get()},
            )
            self._vectorize(SchedulingState({}, last_consumer, None), per_op=True)
        # re-annotate the loops that were touched by the fusion
        for loop_dim, loop in fuse_loops.items():
            transform.AnnotateOp(loop, loop_dim)
        for loop_dim in fuse_loop_dims:
            sched_state.all_loops[loop_dim] = fuse_loops[loop_dim]
        if derived is not None and derived.unrolling:
            self._unroll(
                derived.permutation[DEFAULT_ROOT],
                MlirNodeSchedule(**vars(derived)),
                SchedulingState(fuse_loops, tiled_first, None),
            )

    def _fuse_producers_into_loop(
        self,
        loop_name: str,
        fuse_axes: dict[str, list[str]],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        assert self._named_sequence is not None
        target_container = sched_state.prev_container

        # gpu_blocks turn into one combined forall annotated with the innermost dim
        if loop_name in schedule.gpu_blocks and loop_name != schedule.gpu_blocks[-1]:
            return

        fuse_op_names = fuse_axes[loop_name]
        for fuse_op_name in fuse_op_names:
            if not target_container:
                target_container = self._named_sequence.bodyTarget
            # search for the producer in the parent or in the previous loop
            prod_handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=target_container,
                op_attrs={fuse_op_name: UnitAttr.get()},
            )
            handle, new_loop = FuseIntoContainingOp(
                prod_handle,
                sched_state.all_loops[loop_name],
            ).results
            # rematch the scheduled op
            new_handle = structured_match(
                results_=transform.AnyOpType.get(),
                target=target_container,
                op_attrs={schedule.node_ident: UnitAttr.get()},
            )
            sched_state.handle = new_handle
            sched_state.all_loops[loop_name] = new_loop
            sched_state.prev_container = new_loop

    def _generate_tiling_insns(
        self, schedule: MlirNodeSchedule
    ) -> dict[str, list[int]]:
        tiles_sizes_by_loops: dict[str, list[int]] = {}
        split_state = SplitState(schedule.splits, "")
        candidate_state_of_tiling: dict[str, int] = {dim: 1 for dim in schedule.dims}
        previous_root = ""
        for loc_root, permutation in reversed(schedule.permutation.items()):
            # Carry tiling state up to an ancestor root, but reset it when jumping
            # to an unrelated subtree so sibling roots don't leak tile steps.
            if not previous_root.startswith(make_loop_name(loc_root, "")):
                candidate_state_of_tiling = {dim: 1 for dim in schedule.dims}
            for loop in reversed(permutation):
                # The loop needs to be base or tile
                if not (schedule.is_tile(loop) or schedule.is_base(loop)):
                    axis_split = split_state.loop_dim_by_split.get(loc_root)
                    if axis_split is not None:
                        loop = make_loop_name(loc_root, axis_split)
                    else:
                        continue

                # Fetch the dimension knowledge
                dim_of_loop = schedule.dim_of_tile(loop)
                index_of_dim = schedule.index_of_dim(dim_of_loop)

                # Build the strip size
                size_of_tile = schedule.size_of_tile(loop)
                strip_size = candidate_state_of_tiling[dim_of_loop]
                if schedule.is_tile(loop):
                    assert size_of_tile
                    candidate_state_of_tiling[dim_of_loop] = size_of_tile

                # Build the tiling instruction vector
                tiling_vector = [0] * len(schedule.dims)
                tiling_vector[index_of_dim] = strip_size
                tiles_sizes_by_loops[loop] = tiling_vector

            previous_root = loc_root

        return tiles_sizes_by_loops

    def _split_section(
        self,
        loop_name: str,
        split_state: SplitState,
        sched_state: SchedulingState,
        schedule: MlirNodeSchedule,
    ):
        dim_to_split = split_state.loop_dim_by_split[loop_name]
        split_handle = structured.SplitOp(
            target=sched_state.handle,
            dimension=schedule.dims.index(basename(dim_to_split)),
            chunk_sizes=split_state.chunk_size(loop_name),
        )
        split_command = SplitHandleOp(
            results_=[transform.AnyOpType.get(), transform.AnyOpType.get()],
            handle=split_handle,
            fail_on_payload_too_small=False,
        )
        sched_state.handle = split_command.results[0]
        self._recursive_scheduling(
            schedule=schedule, root=loop_name, sched_state=sched_state
        )
        sched_state.handle = split_command.results[1]
        split_state.move_forward(loop_name)

    def _recursive_scheduling(
        self, schedule: MlirNodeSchedule, root: str, sched_state: SchedulingState
    ):
        inner_sched_state = self._generate_node_scheduling(
            schedule=schedule,
            root=root,
            handle=sched_state.handle,
            producer_fuse_axes=None,
        )
        sched_state.all_loops.update(inner_sched_state.all_loops)
        sched_state.handle = inner_sched_state.handle

    def _strip_mine(
        self,
        loop_name: str,
        tiling_vector: list[int],
        mapping_order: list[int],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ) -> OpResult:
        attr_array = {}
        attr_array["tile_sizes"] = tiling_vector
        if loop_name in schedule.gpu_blocks:
            attr_array["mapping"] = ArrayAttr.get(
                [self._get_block_id(index) for index in mapping_order]
            )
            self._gpu_block_order = attr_array["mapping"]
            tiling_command = TileUsingForallOp(sched_state.handle, **attr_array)
        elif loop_name in schedule.gpu_threads:
            attr_array["mapping"] = ArrayAttr.get(
                [self._get_thread_id(index) for index in mapping_order]
            )
            tiling_command = TileUsingForallOp(sched_state.handle, **attr_array)
        elif loop_name in schedule.gpu_warps:
            attr_array["mapping"] = ArrayAttr.get(
                [self._get_warp_id(index) for index in mapping_order]
            )
            tiling_command = TileUsingForallOp(sched_state.handle, **attr_array)
        elif loop_name in schedule.gpu_lanes:
            attr_array["mapping"] = ArrayAttr.get(
                [self._get_lane_id(index) for index in mapping_order]
            )
            tiling_command = TileUsingForallOp(sched_state.handle, **attr_array)
        elif loop_name in schedule.parallelization:
            tiling_command = TileUsingForallOp(sched_state.handle, **attr_array)
        else:
            tiling_command = TileUsingForOp(sched_state.handle, sizes=tiling_vector)
        # Extract the results
        sched_state.handle = tiling_command.results[0]
        assert len(tiling_command.results) == 2
        new_loop = tiling_command.results[-1]
        if loop_name in schedule.gpu_blocks:
            loop_name = schedule.gpu_blocks[-1]
        sched_state.all_loops[loop_name] = new_loop
        # Annotate the resulting loop if successfully generated
        transform.AnnotateOp(new_loop, loop_name)

        return new_loop

    def _vector_sizes_for(self, schedule: MlirNodeSchedule) -> list[int] | None:
        # Translate the per-axis vector widths into the per-iteration-dim list
        # expected by `transform.structured.vectorize`. When no axis carries an
        # explicit width every vectorized axis is "full", which maps to a
        # size-less vectorize (None) that lets MLIR pick the tile shape.
        if not schedule.vectorization_sizes:
            return None
        # Otherwise the list must be full rank with strictly positive sizes:
        # non-vectorized dims stay scalar (width 1), an axis with an explicit
        # width gets it (masked when its extent is not a multiple), and a "full"
        # axis in the same call falls back to its tile size.
        sizes = [1] * len(schedule.dims)
        for axis in schedule.vectorization:
            width = schedule.vectorization_sizes.get(axis)
            if width is None:
                width = schedule.size_of_tile(axis)
                assert width is not None, (
                    f"cannot infer a full vector width for '{axis}'"
                )
            sizes[schedule.index_of_dim(schedule.dim_of_tile(axis))] = width
        return sizes

    def _vectorize(
        self,
        sched_state: SchedulingState,
        vector_sizes: list[int] | None = None,
        per_op: bool = False,
    ):
        if self._vectors_size is not None:
            return
        assert self._named_sequence is not None

        xtc_transform = binding_extensions.module(
            "mlir.xtc_transform", warning="falling back to normal unit folding"
        )
        parent_op = get_parent_op(
            transform.AnyOpType.get(),
            sched_state.handle,
        )
        if xtc_transform is None:
            with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
                ApplyFoldUnitExtentDimsViaSlicesPatternsOp()
        else:
            with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
                xtc_transform.ApplyFoldUnitExtentDimsViaSlicesForVectorizationPatternsOp()
        sched_state.handle = structured_match(
            results_=transform.AnyOpType.get(),
            target=parent_op,
            interface=MatchInterfaceEnum.LinalgOp,
        )

        if self._target.has_custom_vectorize():
            self._target.apply_custom_vectorize(sched_state.handle)
        elif vector_sizes is not None:
            # Caller-provided sizes -> vectorize with masking for non-divisible
            # dims.
            VectorizeOp(sched_state.handle, vector_sizes=vector_sizes)
        elif per_op:
            # vectorize each op separately so that an op which can't be
            # vectorized doesn't prevent the vectorization of the others
            foreach = transform.ForeachOp([], [sched_state.handle])
            with InsertionPoint(foreach.body):
                transform.IncludeOp(
                    results_=[],
                    target=_VECTO_SEQ_NAME,
                    failure_propagation_mode=2,
                    operands_=[foreach.bodyTargets[0]],
                )
                transform.YieldOp([])
        else:
            transform.IncludeOp(
                results_=[],
                target=_VECTO_SEQ_NAME,
                failure_propagation_mode=2,
                operands_=[sched_state.handle],
            )

    def _post_vectorize(self, sched_state: SchedulingState, schedule: MlirNodeSchedule):
        if self._vectors_size is not None:
            return
        parent_op = get_parent_op(
            transform.AnyOpType.get(),
            sched_state.handle,
            isolated_from_above=True,
        )
        with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
            vector.ApplyVectorReductionToContractPatternsOp()
            vector.ApplyFoldArithExtensionPatternsOp()
            vector.ApplyTransferPermutationPatternsOp()

        # the remaining patterns must be applied post-bufferization to work properly
        if not self._post_bufferize_sequence and not schedule.gpu_blocks:
            with InsertionPoint(transform.ApplyPatternsOp(parent_op).patterns):
                vector.ApplyLowerOuterProductPatternsOp()
                vector.ApplyLowerContractionPatternsOp()
        # Do not lower vector contract as it can be useful for gpu optimisation
        elif self._post_bufferize_sequence and not schedule.gpu_blocks:
            func_name = self._mlir_program.mlir_module.body.operations[0].attributes[
                "sym_name"
            ]
            with (
                InsertionPoint.at_block_begin(self._post_bufferize_sequence.body),
                self._mlir_program.mlir_context,
                self._loc,
            ):
                handle = structured_match(
                    results_=transform.AnyOpType.get(),
                    target=self._post_bufferize_sequence.bodyTarget,
                    op_attrs={"sym_name": func_name},
                )
                with InsertionPoint(transform.ApplyPatternsOp(handle).patterns):
                    vector.ApplyLowerOuterProductPatternsOp()
                    vector.ApplyLowerContractionPatternsOp()

    def _unroll(
        self,
        permutation: list[str],
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        # TODO: LLVM metadata instead of transform unroll may
        # ultimately put less pressure on opt/llc front-end
        # https://llvm.org/docs/LangRef.html#llvm-loop
        for dim_name in reversed(permutation):
            factor = schedule.unrolling.get(dim_name, 0)
            if factor > 0 and dim_name not in schedule.vectorization:
                # if the tensor dialect is being used, unroll after bufferization
                if not self._post_bufferize_sequence:
                    assert self._named_sequence is not None
                    loop_unroll(sched_state.all_loops[dim_name], factor)
                else:
                    with (
                        InsertionPoint.at_block_begin(
                            self._post_bufferize_sequence.body
                        ),
                        self._mlir_program.mlir_context,
                        self._loc,
                    ):
                        handle = structured_match(
                            results_=transform.AnyOpType.get(),
                            target=self._post_bufferize_sequence.bodyTarget,
                            op_attrs={dim_name: UnitAttr.get()},
                        )
                        loop_unroll(handle, factor)

    def _distribute_loop(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        assert sdist_transform is not None
        distribute_command = sdist_transform.SDistDistributeLoopOp(
            target=sched_state.all_loops[loop_name],
            mesh="processor_mesh",
            axis=schedule.distribution[loop_name],
        )
        assert len(distribute_command.results) == 2
        new_loop = distribute_command.results[0]
        sched_state.all_loops[loop_name] = new_loop
        sched_state.handle = distribute_command.results[1]
        # Annotate the resulting loop if successfully generated
        transform.AnnotateOp(new_loop, loop_name)

    def _distribute_buffer(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        # TODO multiple buffers
        assert sdist_transform is not None
        sdist_transform.SDistDistributeBufferAtOp(
            target=sched_state.handle,
            mesh="memory_mesh",
            input_idx=schedule.distributed_buffers[loop_name]["input_idx"],
            axes=schedule.distributed_buffers[loop_name]["memory_axes"],
        )

    def _pack_buffer(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        with InsertionPoint(transform.ApplyPatternsOp(sched_state.handle).patterns):
            memref.ApplyFoldMemrefAliasOpsPatternsOp()
        for input_idx, pack_type, _, _ in schedule.packed_buffers[loop_name]:
            if "sdist" in self._mlir_program.mlir_extensions and pack_type is None:
                assert sdist_transform is not None
                sdist_transform.SDistLocalBufferAtOp(
                    target=sched_state.handle,
                    input_idx=input_idx,
                )

    def _collect_fused_producers(self, unscheduled_handles: set[str | None]):
        # maps each fused containing op to the producer handles that must be
        # fused through each loop dimension to reach their target fusion depth.
        fused_producer_handles = {}

        for schedule in self._nodes_schedules:
            if schedule.fused_producers:
                prods = find_producer_handles(
                    self._mlir_program.mlir_module, schedule.node_ident
                )
                fuse_root = parent_name(schedule.fused_producers[0][0])
                unscheduled_handles.update(set(prods))
                op_axes = {idx: ax for ax, idx in schedule.fused_producers}

                fuse_destinations = {}
                for idx, prod_handle in enumerate(prods):
                    if not prod_handle:
                        continue
                    if idx in op_axes:
                        fuse_destinations[prod_handle] = op_axes[idx]
                # get outer dims to fuse, assumes fuse no splitting above loop dim
                dim_fuse_handles: dict[str, list[str]] = {}
                for fuse_handle, fuse_dest in fuse_destinations.items():
                    for dim in schedule.permutation[fuse_root]:
                        dim_fuse_handles.setdefault(dim, []).append(fuse_handle)
                        if dim == fuse_dest:
                            break
                fused_producer_handles[schedule.node_ident] = dim_fuse_handles

        return fused_producer_handles

    def _get_lane_id(self, index: int) -> Attribute:
        ctx = self._mlir_program.mlir_context
        return Attribute.parse(f"#gpu.lane<linear_dim_{index}>", context=ctx)

    def _get_warp_id(self, index: int) -> Attribute:
        ctx = self._mlir_program.mlir_context
        return Attribute.parse(f"#gpu.warp<{_GPU_DIM[index]}>", context=ctx)

    def _get_thread_id(self, index: int) -> Attribute:
        ctx = self._mlir_program.mlir_context
        return Attribute.parse(f"#gpu.thread<{_GPU_DIM[index]}>", context=ctx)

    def _get_block_id(self, index: int) -> Attribute:
        ctx = self._mlir_program.mlir_context
        return Attribute.parse(f"#gpu.block<{_GPU_DIM[index]}>", context=ctx)

    def _gpu_mapping(
        self,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
    ):
        if schedule.gpu_blocks and not self._using_tensors:
            new_loop = next(
                (
                    sched_state.all_loops[loop_name]
                    for loop_name in schedule.gpu_blocks
                    if loop_name in sched_state.all_loops
                ),
                None,
            )
            self._gpu_mapping_helper(schedule, sched_state, new_loop)
        elif (
            schedule.gpu_blocks
            and self._using_tensors
            and self._post_bufferize_sequence
            and self._gpu_block_order is not None
        ):
            with (
                InsertionPoint.at_block_begin(self._post_bufferize_sequence.body),
                self._mlir_program.mlir_context,
                self._loc,
            ):
                gpu_block_handle = structured_match(
                    results_=transform.AnyOpType.get(),
                    target=self._post_bufferize_sequence.bodyTarget,
                    op_attrs={
                        schedule.gpu_blocks[-1]: UnitAttr.get(),
                        "mapping": self._gpu_block_order,
                    },
                )
                self._gpu_mapping_helper(schedule, sched_state, gpu_block_handle)

    def _gpu_mapping_helper(
        self, schedule: MlirNodeSchedule, sched_state: SchedulingState, handle: OpResult
    ):
        tiles_sizes_by_loops = self._generate_tiling_insns(schedule)
        new_loop = MapForallToBlocks(
            handle,
            generate_gpu_launch=True,
        ).result
        block_dims: list[int] = []
        for curType, gpu_list in enumerate(
            [schedule.gpu_threads, schedule.gpu_lanes, schedule.gpu_warps]
        ):
            if not gpu_list:
                continue
            # If there is a something in gpu warp multiply it by 32
            thread_size = 1
            if curType == 2:
                thread_size = 32
                block_dims = []
            for loop_name in gpu_list:
                tile_size = schedule.size_of_tile(loop_name)

                if tile_size is None:
                    block_dims.append(1)
                else:
                    block_dims.append(
                        thread_size
                        * (tile_size // max(tiles_sizes_by_loops[loop_name]))
                    )
        if block_dims:
            block_dims = block_dims + [1] * (3 - len(block_dims))
            new_loop = MapNestedForallToThreads(
                new_loop,
                block_dims=block_dims,
            )
        if any(
            pack_type == "shared"
            for loop_name, packs in schedule.packed_buffers.items()
            for input, pack_type, pad, align in packs
        ):
            self._pack_buffer_shared(schedule, sched_state, new_loop)

    def _gpu_strip_mine(
        self,
        loop_name: str,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        gpu_list: list[str],
        permutation: list[str],
        tiles_sizes_by_loops: dict[str, list[int]],
    ):
        tile_vect = [
            sum(values)
            for values in zip(*[tiles_sizes_by_loops[loop] for loop in gpu_list])
        ]
        tile_vect = tile_vect + [0] * (3 - len(tile_vect))
        # TODO: Make it work with splitting
        gpu_loops_by_dim = sorted(
            gpu_list,
            key=lambda loop: schedule.index_of_dim(schedule.dim_of_tile(loop)),
        )
        mapping_order = [gpu_list.index(loop) for loop in gpu_loops_by_dim]
        self._strip_mine(
            loop_name=loop_name,
            tiling_vector=tile_vect,
            mapping_order=mapping_order,
            schedule=schedule,
            sched_state=sched_state,
        )

    def _pack_buffer_shared(
        self,
        schedule: MlirNodeSchedule,
        sched_state: SchedulingState,
        gpu_launch: OpResult,
    ):
        assert self._named_sequence is not None
        xtc_transform = binding_extensions.module("mlir.xtc_transform")
        if xtc_transform is None:
            raise ImportError(
                "mlir.xtc_transform module not installed, required for PromoteSharedMemory",
                "packing with shared memory is not available without that custom operator",
            )
        if self._post_bufferize_sequence is not None:
            target = self._post_bufferize_sequence.bodyTarget
        else:
            target = self._named_sequence.bodyTarget

        launch = (
            gpu_launch.results[0] if isinstance(gpu_launch, ir.OpView) else gpu_launch
        )
        for loop_name, packs in schedule.packed_buffers.items():
            loop = structured_match(
                results_=transform.AnyOpType.get(),
                target=target,
                op_attrs={loop_name: UnitAttr.get()},
            )
            for input, pack_type, pad, align in packs:
                if pack_type == "shared":
                    xtc_transform.PromoteSharedMemoryOp(
                        launch,
                        loop,
                        input,
                        alignment=align,
                        target=self._target.name(),
                    )


class MlirIRConsumerView:
    """ConsumerGraphView of the IR, ops are referred to by xtc handle."""

    def __init__(self, module: Module) -> None:
        # handles are unit attributes, __xtc_id_*_ or __id*__ for mlir-loop
        self._ops: dict[str, OpView] = {
            attr: op
            for func_op in module.body.operations
            for op in func_op.regions[0].blocks[0].operations
            for attr in op.attributes
            if attr.startswith("__")
        }

    def has_op(self, handle: str) -> bool:
        return handle in self._ops

    def access(self, name: str) -> OpAccess:
        op = self._ops[name]
        maps_attr: ir.ArrayAttr | None = linalg.get_indexing_maps(op)  # type: ignore
        if maps_attr is None:
            return OpAccess(all_parallel=False, operand_maps=(), output_map=())
        maps = [ir.AffineMapAttr(attr).value for attr in maps_attr]

        def to_idx(access_map: ir.AffineMap) -> tuple[int | None, ...]:
            return tuple(
                expr.position if isinstance(expr, ir.AffineDimExpr) else None
                for expr in access_map.results
            )

        output_map = to_idx(maps[-1])
        return OpAccess(
            all_parallel=all(dim in output_map for dim in range(maps[-1].n_dims)),
            operand_maps=tuple(to_idx(access_map) for access_map in maps),
            output_map=output_map,
        )

    def uses(self, name: str) -> list[tuple[str | None, int]]:
        op = self._ops[name]
        if len(op.results) == 0:
            return []
        uses: list[tuple[str | None, int]] = []
        for use in op.results[0].uses:
            owner = use.owner
            handle = _xtc_handle(owner)
            if not owner.name.startswith("linalg.") or len(owner.results) != 1:
                handle = None
            uses.append((handle, use.operand_number))
        return uses

    def defined_before(self, consumer: str, operand_idx: int, root: str) -> bool:
        value = self._ops[consumer].operands[operand_idx]
        return _defined_before(value, self._ops[root])


def _xtc_handle(op: OpView) -> str | None:
    handle = None
    for attr in op.attributes:
        if attr.startswith("__xtc_id_"):
            handle = attr
    return handle


def _defined_before(value: ir.Value, op: OpView) -> bool:
    owner = value.owner
    if isinstance(owner, ir.Block):
        return True
    def_op = owner.operation
    if len(def_op.operands) == 0:
        return True
    return def_op.block == op.operation.block and def_op.is_before_in_block(
        op.operation
    )


def find_producer_handles(module: Module, root_handle: str) -> list[str | None]:
    # returns the handles for each operand of the operation specified by root_handle
    producer_handles: list[str | None] = []
    root_op = None
    for func_op in module.body.operations:
        for op in func_op.regions[0].blocks[0].operations:
            if root_handle in op.attributes:
                root_op = op
                break
        if root_op:
            break

    if not root_op:
        return producer_handles
    for operand in root_op.operands:
        producer_op = operand.owner
        if isinstance(producer_op, ir.Block):
            producer_handles.append(None)
        else:
            producer_handles.append(_xtc_handle(producer_op))
    return producer_handles


class MlirProgramApplyTransformPass:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
        clean_all: bool = False,
        custom_sequence: None | str = None,
    ) -> None:
        self._mlir_program = mlir_program
        self._clean_all = clean_all
        self._custom_sequence = custom_sequence

    def run(self) -> None:
        transform_op = [op for op in self._mlir_program.mlir_module.body.operations][-1]
        transform = isinstance(transform_op, NamedSequenceOp)
        assert transform
        pm = PassManager(context=self._mlir_program.mlir_context)
        if self._custom_sequence:
            for opt in transform_opts:
                pm.add(f"{opt}{{entry-point={self._custom_sequence}}}")  # type: ignore
        else:
            for opt in transform_opts:
                pm.add(opt)  # type: ignore
        pm.run(self._mlir_program.mlir_module.operation)

        while True:
            transform_op = [
                op for op in self._mlir_program.mlir_module.body.operations
            ][-1]
            if isinstance(transform_op, NamedSequenceOp):
                transform_op.erase()
                if self._clean_all:
                    continue
            break


class MlirProgramApplyPasses:
    def __init__(
        self,
        mlir_program: RawMlirProgram,
    ) -> None:
        self._mlir_program = mlir_program

    def run(self, pass_names: list[str]) -> None:
        ctx = self._mlir_program.mlir_context
        pm = PassManager(context=ctx)
        for name in pass_names:
            pm.add(name)  # type: ignore # no attribute add
        pm.run(self._mlir_program.mlir_module.operation)


def apply_bufferization_passes(mlir_program: RawMlirProgram, mlir_install_dir: str):
    bufferize_options = [
        "bufferize-function-boundaries",
        "function-boundary-type-conversion=identity-layout-map",
        "buffer-alignment=256",
    ]

    MlirProgramApplyPasses(mlir_program).run(
        binding_extensions.passes(["func.func(reduce-extract-slices)"])
        + [
            "canonicalize",
            "cse",
            "eliminate-empty-tensors",  # causes ops to write directly to out buffer
            f"one-shot-bufferize{{{' '.join(bufferize_options)}}}",
            "drop-equivalent-buffer-results",
            "func.func(buffer-loop-hoisting)",
            "func.func(promote-buffers-to-stack{max-alloc-size-in-bytes=4194304})",
        ]
    )
