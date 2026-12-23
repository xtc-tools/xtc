# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm

import xtc.graphs.xtc.op as O
from xtc.backends.tvm import Backend

I, J, K, dtype = 64, 192, 256, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler()
sch.tile("i", {"i1": 8, "i2": 4})
sch.tile("j", {"j1": 96, "j2": 48})
sch.tile("k", {"k1": 16})
sch.interchange(["i", "j", "k", "i1", "j1", "k1", "i2", "j2"])
sch.buffer_at("j")
sch.pack_at("k", 1, pad=True)
sch.vectorize(["j2"])
sch.unroll({"i2": 2})
sch.parallelize(["i", "j"])
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_pack_parallel_tvm",
    print_source_ir=True,
    print_transformed_ir=True,
    bare_ptr=True,
)

module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")

# CHECK:       graph:
# CHECK-NEXT:    name: matmul
# CHECK-NEXT:    inputs:
# CHECK-NEXT:    - %0 : 64x256xfloat32
# CHECK-NEXT:    - %1 : 256x192xfloat32
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %2 : 64x192xfloat32
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %2: matmul(%0, %1) {name = 'C'} : [64x256xfloat32, 256x192xfloat32] -> [64x192xfloat32]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((64, 256), "float32"), _1: T.Buffer((256, 192), "float32"), C: T.Buffer((64, 192), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          for i, j, k in T.grid(64, 192, 256):
# CHECK-NEXT:              with T.sblock("C"):
# CHECK-NEXT:                  v_i, v_j, v_k = T.axis.remap("SSR", [i, j, k])
# CHECK-NEXT:                  T.reads(_0[v_i, v_k], _1[v_k, v_j])
# CHECK-NEXT:                  T.writes(C[v_i, v_j])
# CHECK-NEXT:                  with T.init():
# CHECK-NEXT:                      C[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:                  C[v_i, v_j] = C[v_i, v_j] + _0[v_i, v_k] * _1[v_k, v_j]
# CHECK-NEXT:  O = sch.get_sblock("C")
# CHECK-NEXT:  i, j, k, = sch.get_loops(O)
# CHECK-NEXT:  I_R1 = sch.cache_read(O, 1, "global")
# CHECK-NEXT:  O_W0 = sch.cache_write(O, 0, "global")
# CHECK-NEXT:  i, i1, i2, __u_i2, = sch.split(i, factors=[None, 2, 2, 2])
# CHECK-NEXT:  j, j1, j2, __v_j2, = sch.split(j, factors=[None, 2, 3, 16])
# CHECK-NEXT:  k, k1, = sch.split(k, factors=[None, 16])
# CHECK-NEXT:  sch.reorder(i, j, k, i1, j1, k1, i2, __u_i2, j2, __v_j2)
# CHECK-NEXT:  sch.reverse_compute_at(O_W0, j, preserve_unit_loops=True)
# CHECK-NEXT:  *_, write_back_i1, write_back_j1, = sch.get_loops(O_W0)
# CHECK-NEXT:  write_back_i1, write_back_i2, __u_write_back_i2, = sch.split(write_back_i1, factors=[None, 2, 2])
# CHECK-NEXT:  write_back_j1, write_back_j2, __v_write_back_j2, = sch.split(write_back_j1, factors=[None, 3, 16])
# CHECK-NEXT:  sch.reorder(write_back_i1, write_back_j1, write_back_i2, __u_write_back_i2, write_back_j2, __v_write_back_j2)
# CHECK-NEXT:  sch.unroll(__u_write_back_i2)
# CHECK-NEXT:  sch.unroll(write_back_j2)
# CHECK-NEXT:  sch.vectorize(__v_write_back_j2)
# CHECK-NEXT:  sch.compute_at(I_R1, k)
# CHECK-NEXT:  sch.storage_align(I_R1, 0, axis=-2, factor=1024, offset=16)
# CHECK-NEXT:  sch.unroll(__u_i2)
# CHECK-NEXT:  sch.unroll(j2)
# CHECK-NEXT:  sch.vectorize(__v_j2)
# CHECK-NEXT:  j = sch.fuse(i, j)
# CHECK-NEXT:  sch.parallel(j)
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((64, 256), "float32"), _1: T.Buffer((256, 192), "float32"), C: T.Buffer((64, 192), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          _1_global = T.sblock_alloc_buffer((256, 192))
# CHECK-NEXT:          C_global = T.sblock_alloc_buffer((64, 192))
# CHECK-NEXT:          for i_0_j_0_fused in T.parallel(16):
# CHECK-NEXT:              for i_1_init, j_1_init, i_2_init in T.grid(2, 2, 2):
# CHECK-NEXT:                  for i_3_init in T.unroll(2):
# CHECK-NEXT:                      for j_2_init in T.unroll(3):
# CHECK-NEXT:                          for j_3_init in T.vectorized(16):
# CHECK-NEXT:                              with T.sblock("C_init"):
# CHECK-NEXT:                                  v_i = T.axis.spatial(64, i_0_j_0_fused // 2 * 8 + i_1_init * 4 + i_2_init * 2 + i_3_init)
# CHECK-NEXT:                                  v_j = T.axis.spatial(192, i_0_j_0_fused % 2 * 96 + j_1_init * 48 + j_2_init * 16 + j_3_init)
# CHECK-NEXT:                                  T.reads()
# CHECK-NEXT:                                  T.writes(C_global[v_i, v_j])
# CHECK-NEXT:                                  C_global[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:              for k_0 in range(16):
# CHECK-NEXT:                  for ax0, ax1 in T.grid(16, 96):
# CHECK-NEXT:                      with T.sblock("_1_global"):
# CHECK-NEXT:                          v0 = T.axis.spatial(256, k_0 * 16 + ax0)
# CHECK-NEXT:                          v1 = T.axis.spatial(192, i_0_j_0_fused % 2 * 96 + ax1)
# CHECK-NEXT:                          T.reads(_1[v0, v1])
# CHECK-NEXT:                          T.writes(_1_global[v0, v1])
# CHECK-NEXT:                          T.sblock_attr({"buffer_dim_align": [[0, 0, 1024, 16]]})
# CHECK-NEXT:                          _1_global[v0, v1] = _1[v0, v1]
# CHECK-NEXT:                  for i_1, j_1, k_1, i_2 in T.grid(2, 2, 16, 2):
# CHECK-NEXT:                      for i_3 in T.unroll(2):
# CHECK-NEXT:                          for j_2 in T.unroll(3):
# CHECK-NEXT:                              for j_3 in T.vectorized(16):
# CHECK-NEXT:                                  with T.sblock("C_update"):
# CHECK-NEXT:                                      v_i = T.axis.spatial(64, i_0_j_0_fused // 2 * 8 + i_1 * 4 + i_2 * 2 + i_3)
# CHECK-NEXT:                                      v_j = T.axis.spatial(192, i_0_j_0_fused % 2 * 96 + j_1 * 48 + j_2 * 16 + j_3)
# CHECK-NEXT:                                      v_k = T.axis.reduce(256, k_0 * 16 + k_1)
# CHECK-NEXT:                                      T.reads(C_global[v_i, v_j], _0[v_i, v_k], _1_global[v_k, v_j])
# CHECK-NEXT:                                      T.writes(C_global[v_i, v_j])
# CHECK-NEXT:                                      C_global[v_i, v_j] = C_global[v_i, v_j] + _0[v_i, v_k] * _1_global[v_k, v_j]
# CHECK-NEXT:              for ax0_0, ax1_0, ax0_1 in T.grid(2, 2, 2):
# CHECK-NEXT:                  for ax0_2 in T.unroll(2):
# CHECK-NEXT:                      for ax1_1 in T.unroll(3):
# CHECK-NEXT:                          for ax1_2 in T.vectorized(16):
# CHECK-NEXT:                              with T.sblock("C_global"):
# CHECK-NEXT:                                  v0 = T.axis.spatial(64, i_0_j_0_fused // 2 * 8 + ax0_0 * 4 + ax0_1 * 2 + ax0_2)
# CHECK-NEXT:                                  v1 = T.axis.spatial(192, i_0_j_0_fused % 2 * 96 + ax1_0 * 48 + ax1_1 * 16 + ax1_2)
# CHECK-NEXT:                                  T.reads(C_global[v0, v1])
# CHECK-NEXT:                                  T.writes(C[v0, v1])
# CHECK-NEXT:                                  C[v0, v1] = C_global[v0, v1]
# CHECK-NEXT:  CODE: 0
