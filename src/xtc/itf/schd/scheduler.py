#
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2024-2026 The XTC Project Authors
#
from abc import ABC, abstractmethod
from .schedule import Schedule
import xtc.itf
from xtc.schedules.loop_nest import LoopNest

DEFAULT_ROOT = "."


class Scheduler(ABC):
    """An abstract implementation of the backend scheduler.

    A Scheduler is constructed from a given Backend and is responsible for
    applying primitive scheduling operations and transformations to the implementation.
    It generates a Schedule that captures these transformations, which can then be
    used by a Compiler to generate optimized executable code.

    Schedulers are backend-specific and work with their associated Backend
    to provide optimization capabilities appropriate for the target platform
    and runtime.
    """

    @abstractmethod
    def schedule(self) -> Schedule:
        """Creates a Schedule from the applied transformations.

        Returns a Schedule object that captures all the transformations and
        optimizations that have been applied to the implementation. This
        Schedule can then be used by a Compiler to generate executable code.

        Returns:
            Schedule: The resulting schedule containing all applied transformations
        """
        ...

    @property
    @abstractmethod
    def backend(self) -> "xtc.itf.back.Backend":
        """Returns the backend associated with this scheduler.

        Returns:
            Backend: The backend-specific implementation this scheduler
                     applies transformations to
        """
        ...

    @abstractmethod
    def set_dims(self, dims: list[str]) -> None:
        """Redefines dimensions names.

        Use provided abstract dimensions names for the scheduler
        transformantions instead of the default operation dimensions names.

        This should be set before applying the transformations

        Args:
            dims: list of dimensions names
        """
        ...

    @abstractmethod
    def split(
        self, dim: str, segments: dict[str, int], root: str = DEFAULT_ROOT
    ) -> None:
        """Split a dimension into `len(segments)` segments.

        Each segment is characterized by a starting/cutting point,
        which is also the endpoint of the previous segment, and by
        the name of the new axis created by the cut. The segments
        items must be provided in ascending order of the cut points
        on the axis.

        Args:
            dim: name of the dimension to split
            segments: ordered dict of new root name and segment
                      starting point
        """
        ...

    def strip_mine(
        self, dim: str, tiles: dict[str, int], root: str = DEFAULT_ROOT
    ) -> None:
        """Apply a multi level strip mining transformation on the given dimension.

        The strip mining can be seen as a multi level 1D tiling where the
        given tile sizes are interpreter outer to inner.
        After this transformation, the number of axis for the given initial
        dimension is `1 + len(tiles)` where the first axis inherits
        the name of the dimension, and the remaining axis names are
        given by the given tiles keys.
        Each 1D tile size must be greater or equal to the inner tile sizes.
        Some backend may not support non-divisible tile sizes, in which
        case an assertion is raised.

        Args:
            dim: name of the dimension to strip mine
            tiles: dict outer to inner of axis name and tile size
            root: the parent split (or the operator's absolute root)
        """
        self.tile(dim=dim, tiles=tiles, root=root)

    @abstractmethod
    def tile(self, dim: str, tiles: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        """Apply a multi level tiling operation.

        As of now the interface is limited to a single dimension tiling,
        hence it is equivalent to strip mining the given dimension.

        In order to create multi dimensional tiles, strip mine each dimension
        with tile or stip_mine and use interchange to reorder generated axes
        accordingly.

        Args:
            dim: name of the dimension to tile
            tiles: dict outer to inner of axis name and tile size
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def interchange(self, permutation: list[str], root: str = DEFAULT_ROOT) -> None:
        """Apply interchange over all axes.

        The given permutation of axes names is interpreted
        outer to inner and must have the same size as the
        number of axes after tiling.

        Args:
            permutation: outer to inner axes names permutation
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def vectorize(
        self,
        axes: list[str] | dict[str, int | None],
        root: str = DEFAULT_ROOT,
    ) -> None:
        """Apply vectorizations on the given axes names.

        The named loops must form a contiguous innermost group on a leaf
        and must not also have unroll or parallel annotations.

        Axes can be passed two ways:

        - as a list of names, e.g. ``["j1"]``: each axis is vectorized to its
          tile shape, letting the backend choose the vector width;
        - as a mapping name -> width, e.g. ``{"j1": 16}``: each axis is
          vectorized at the given width, and if the axis extent is not a
          multiple of that width the leftover elements are masked.

        A width of ``None`` means "no fixed width", so the list ``["j1"]`` is
        exactly the mapping ``{"j1": None}``. Backends that do not support
        masked vectorization ignore the widths.

        Args:
            axes: axes to vectorize, as names or a name->width mapping
            root: the parent split (or the operator's absolute root)
        """
        ...

    def external_at(self, axis: str, symbol: str, root: str = DEFAULT_ROOT) -> None:
        """Replace the loop subtree below an axis with an external function call.

        The named axis itself is preserved. The external function is called once
        per iteration of that axis and implements all loops nested below it.

        Args:
            axis: axis whose nested loop subtree is externally implemented
            symbol: C-ABI symbol implementing the nested computation
            root: the parent split (or the operator's absolute root)
        """
        raise NotImplementedError

    @abstractmethod
    def parallelize(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        """Apply parallelization on the given axes names.

        The named loops must permit parallel execution and cannot also be
        unrolled or vectorized. Backends may limit which parallel loops they
        lower (for example, to avoid nested parallelism).

        Args:
            axes: axes names to parallelize
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def unroll(self, unrolls: dict[str, int], root: str = DEFAULT_ROOT) -> None:
        """Apply unrolling on the given axes names.

        Factor zero is recorded but not lowered. Factor one requests explicit
        unroll by one. Vectorization supersedes unrolling on the same loop.
        A positive unroll factor cannot be combined with parallelization.

        Args:
            unrolls: dict of axes names and unroll factor
            root: the parent split (or the operator's absolute root)
        """

    @abstractmethod
    def buffer_at(
        self, axis: str, mtype: str | None = None, root: str = DEFAULT_ROOT
    ) -> None:
        """Create a write buffer at a given level.

        A write buffer is created for the output under the given
        axis, The buffer memory type can be specified or defaults
        to the local memory at this level.

        Args:
            axis: localisation of the write buffer
            mtype: buffer memory type for the allocation
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def pack_at(
        self,
        axis: str,
        input_idx: int,
        mtype: str | None = None,
        pad: bool = False,
        alignment: int | None = None,
        root: str = DEFAULT_ROOT,
    ) -> None:
        """Create a packed read buffer at a given level.

        A packed read buffer is created for the given input buffer index.
        The buffer memory type can be specified or defaults
        to the local memory at this level.
        When pad is true, a padding strategy is applied in order to reduce
        sets/banks conflicts.
        When alignment is set on a gpu pack, the global-to-shared copy is
        distributed across the gpu threads and vectorized to that many
        elements per chunk, lowered to cp.async (the chunk must copy 4, 8
        or 16 bytes). Without an alignment there is no async copy.

        Args:
            axis: localisation of the write buffer
            input_idx: input buffer index for the scheduled computation
            mtype: buffer memory type for the allocation
            pad: whether to add padding or not
            alignment: number of elements per async copy chunk
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def fuse_producer_at(
        self, axis: str, input_idx: int, root: str = DEFAULT_ROOT
    ) -> None:
        """Fuse producer computation at the given consumer location.

        Given the input index identifying the producer of the input buffer,
        fuse the computation at the given scheduled consumer axis.
        The necessary input slices reads and computations will be inserted
        for computing the output tile at the given axis location.

        Args:
            axis: localisation of the fusion in the consumer
            input_idx: input index of the consumer
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def fuse_consumer_at(
        self, axis: str, root: str = DEFAULT_ROOT, chain: bool = False
    ) -> None:
        """Fuse the consumer computation at the given producer location.

        The consumer of output zero is fused at the given scheduled producer
        axis. Other outputs are not currently supported.

        Args:
            axis: localisation of the fusion in the producer
            root: the parent split (or the operator's absolute root)
            chain: also fuse the chain of single-use elementwise ops following
                the consumer, supported by the mlir and tvm backends.
        """
        ...

    @abstractmethod
    def define_memory_mesh(self, axes: dict[str, int]) -> None:
        """Define a memory mesh.

        Args:
            axes: dictionary where keys are axes names and values are the number of memories along each axis
        """
        ...

    @abstractmethod
    def define_processor_mesh(self, axes: dict[str, int]) -> None:
        """Define a processor mesh. It must be a superset of the memory mesh.

        Args:
            axes: dictionary where keys are axes names and values are the number of processors along each axis
        """
        ...

    @abstractmethod
    def distribute(
        self, axis: str, processor_axis: str, root: str = DEFAULT_ROOT
    ) -> None:
        """Distribute computation across processors along a given axis.

        This method distributes the computation of the specified axis across
        multiple processors or cores. The processor_axis parameter defines
        the axis that represents the processor dimension for this distribution.

        Args:
            axis: the axis to distribute across processors
            processor_axis: the axis representing the processor dimension
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def distributed_buffer_at(
        self,
        axis: str,
        input_idx: int,
        memory_axes: list[str],
        root: str = DEFAULT_ROOT,
    ) -> None:
        """Create a distributed buffer at a given level across multiple memory axes.

        This method creates a distributed buffer for the given input buffer index
        at the specified axis level. The buffer is distributed across the provided
        memory axes, enabling distributed memory management and access patterns
        for improved performance in distributed computing environments.

        Args:
            axis: the axis level where the distributed buffer should be created
            input_idx: input buffer index for the scheduled computation
            memory_axes: list of memory axes across which to distribute the buffer
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def gpu_lane(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        """Maps iteration axes to GPU lane dimensions.

        The mapping is positional:
            - axes[0] -> linear_dim_0
            - axes[1] -> linear_dim_1
            - axes[2] -> linear_dim_2
        At most 3 axes may be provided. If there are less than 3 axes,
        only the corresponding lane dimensions are assigned.
        By default lane are mapped on 32 id.

        Args:
            axes: list of maximum 3 element that are maps to the dimension x, y, z respectively
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def gpu_warp(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        """Maps iteration axes to GPU warp dimensions.

        The mapping is positional:
            - axes[0] -> warp for threadIdx.x
            - axes[1] -> warp for threadIdx.y
            - axes[2] -> warp for threadIdx.z
        At most 3 axes may be provided. If there are less than 3 axes,
        only the corresponding warp dimensions are assigned.
        It is preferable to map warp only on the x axis.
        The thread size of the warp should be a multiple of 32.

        Args:
            axes: list of maximum 3 element that are maps to the dimension x, y, z respectively
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def gpu_thread(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        """Maps iteration axes to GPU thread dimensions.

        The mapping is positional:
            - axes[0] -> threadIdx.x
            - axes[1] -> threadIdx.y
            - axes[2] -> threadIdx.z
        At most 3 axes may be provided. If there are less than 3 axes,
        only the corresponding thread dimensions are assigned.

        Args:
            axes: list of maximum 3 element that are maps to the dimension x, y, z respectively
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def gpu_block(self, axes: list[str], root: str = DEFAULT_ROOT) -> None:
        """
        Maps iteration axes to GPU block dimensions.
        The mapping is positional:
            - axes[0] -> blockIdx.x
            - axes[1] -> blockIdx.y
            - axes[2] -> blockIdx.z
        At most 3 axes may be provided. If there are less than 3 axes,
        only the corresponding block dimensions are assigned.

        Args:
            axes: list of maximum 3 element that are maps to the dimension x, y, z respectively
            root: the parent split (or the operator's absolute root)
        """
        ...

    @abstractmethod
    def get_loop_nest(self) -> LoopNest:
        """Return a LoopNest representation of the current schedule.

        This method constructs a LoopNest object that describes the loop
        structure resulting from the scheduling transformations applied
        so far. The LoopNest can be used for visualization (via pretty_print)
        or further analysis.

        Returns:
            LoopNest: A tree structure representing the scheduled loop nest,
                including tiles, splits, interchange order, and annotations
                (vectorization, parallelization, unrolling).
        """
        ...
