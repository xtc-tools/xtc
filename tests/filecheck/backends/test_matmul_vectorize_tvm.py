# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm

import xtc.graphs.xtc.op as O
from xtc.backends.tvm import Backend

I, J, K, dtype = 4, 32, 256, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler()
sch.strip_mine("j", {"j0": 24})
sch.interchange(["i", "j", "k", "j0"])
sch.vectorize(["j0"])
sch.unroll({"i": 1, "k": 0, "j0": 1})
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_vectorize_tvm",
    print_source_ir=True,
    print_transformed_ir=True,
)

module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")

# CHECK:       graph:
# CHECK-NEXT:    name: matmul
# CHECK-NEXT:    inputs:
# CHECK-NEXT:    - %0 : 4x256xfloat32
# CHECK-NEXT:    - %1 : 256x32xfloat32
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %2 : 4x32xfloat32
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %2: matmul(%0, %1) {name = 'C'} : [4x256xfloat32, 256x32xfloat32] -> [4x32xfloat32]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((4, 256), "float32"), _1: T.Buffer((256, 32), "float32"), C: T.Buffer((4, 32), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          for i, j, k in T.grid(4, 32, 256):
# CHECK-NEXT:              with T.sblock("C"):
# CHECK-NEXT:                  v_i, v_j, v_k = T.axis.remap("SSR", [i, j, k])
# CHECK-NEXT:                  T.reads(_0[v_i, v_k], _1[v_k, v_j])
# CHECK-NEXT:                  T.writes(C[v_i, v_j])
# CHECK-NEXT:                  with T.init():
# CHECK-NEXT:                      C[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:                  C[v_i, v_j] = C[v_i, v_j] + _0[v_i, v_k] * _1[v_k, v_j]
# CHECK-NEXT:  O = sch.get_sblock("C")
# CHECK-NEXT:  i, j, k, = sch.get_loops(O)
# CHECK-NEXT:  i, __u_i, = sch.split(i, factors=[None, 1])
# CHECK-NEXT:  j, j0, __v_j0, = sch.split(j, factors=[None, 3, 8])
# CHECK-NEXT:  sch.reorder(i, __u_i, j, k, j0, __v_j0)
# CHECK-NEXT:  sch.unroll(__u_i)
# CHECK-NEXT:  sch.unroll(j0)
# CHECK-NEXT:  sch.vectorize(__v_j0)
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((4, 256), "float32"), _1: T.Buffer((256, 32), "float32"), C: T.Buffer((4, 32), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          for i_0 in range(4):
# CHECK-NEXT:              for i_1 in T.unroll(1):
# CHECK-NEXT:                  for j_0 in range(2):
# CHECK-NEXT:                      for j_1_init in T.unroll(3):
# CHECK-NEXT:                          for j_2_init in T.vectorized(8):
# CHECK-NEXT:                              with T.sblock("C_init"):
# CHECK-NEXT:                                  v_i = T.axis.spatial(4, i_0 + i_1)
# CHECK-NEXT:                                  v_j = T.axis.spatial(32, j_0 * 24 + j_1_init * 8 + j_2_init)
# CHECK-NEXT:                                  T.where((j_0 * 3 + j_1_init) * 8 + j_2_init < 32)
# CHECK-NEXT:                                  T.reads()
# CHECK-NEXT:                                  T.writes(C[v_i, v_j])
# CHECK-NEXT:                                  C[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:                      for k in range(256):
# CHECK-NEXT:                          for j_1 in T.unroll(3):
# CHECK-NEXT:                              for j_2 in T.vectorized(8):
# CHECK-NEXT:                                  with T.sblock("C_update"):
# CHECK-NEXT:                                      v_i = T.axis.spatial(4, i_0 + i_1)
# CHECK-NEXT:                                      v_j = T.axis.spatial(32, j_0 * 24 + j_1 * 8 + j_2)
# CHECK-NEXT:                                      v_k = T.axis.reduce(256, k)
# CHECK-NEXT:                                      T.where((j_0 * 3 + j_1) * 8 + j_2 < 32)
# CHECK-NEXT:                                      T.reads(C[v_i, v_j], _0[v_i, v_k], _1[v_k, v_j])
# CHECK-NEXT:                                      T.writes(C[v_i, v_j])
# CHECK-NEXT:                                      C[v_i, v_j] = C[v_i, v_j] + _0[v_i, v_k] * _1[v_k, v_j]
# CHECK-NEXT:  CODE: 0
