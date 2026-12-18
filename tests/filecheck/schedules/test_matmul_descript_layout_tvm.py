# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm

import xtc.graphs.xtc.op as O
from xtc.backends.tvm import Backend
from xtc.schedules.descript import descript_scheduler

I, J, K, dtype = 2, 32, 2, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler()
descript_scheduler(
    scheduler = sch,
    node_name = "C",
    abstract_dims = ["i","j","k"],
    abstract_matrix = ["A","B","C"],
    spec = {
        "k": {},
        "B": {"pack": True, "layout": "(k,j)->(j,k,j#jR)"},
        "i": {},
        "j": {},
    },
    sample = {"jR": 16},
)

sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_descript_layout_tvm",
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
# CHECK-NEXT:    - %0 : 2x2xfloat32
# CHECK-NEXT:    - %1 : 2x32xfloat32
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %2 : 2x32xfloat32
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %2: matmul(%0, %1) {name = 'C'} : [2x2xfloat32, 2x32xfloat32] -> [2x32xfloat32]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((2, 2), "float32"), _1: T.Buffer((2, 32), "float32"), C: T.Buffer((2, 32), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          for i, j, k in T.grid(2, 32, 2):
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
# CHECK-NEXT:  sch.reorder(k, i, j)
# CHECK-NEXT:  sch.compute_at(I_R1, k)
# CHECK-NEXT:  sch.transform_layout(I_R1, ("write", 0), lambda d0, d1: (d1 // 16, d0, d1 % 16,))
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul(_0: T.Buffer((2, 2), "float32"), _1: T.Buffer((2, 32), "float32"), C: T.Buffer((2, 32), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          _1_global = T.sblock_alloc_buffer((2, 2, 16))
# CHECK-NEXT:          for i_init, j_init in T.grid(2, 32):
# CHECK-NEXT:              with T.sblock("C_init"):
# CHECK-NEXT:                  v_i, v_j = T.axis.remap("SS", [i_init, j_init])
# CHECK-NEXT:                  T.reads()
# CHECK-NEXT:                  T.writes(C[v_i, v_j])
# CHECK-NEXT:                  C[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:          for k in range(2):
# CHECK-NEXT:              for ax0 in range(32):
# CHECK-NEXT:                  with T.sblock("_1_global"):
# CHECK-NEXT:                      v0, v1 = T.axis.remap("SS", [k, ax0])
# CHECK-NEXT:                      T.reads(_1[v0, v1])
# CHECK-NEXT:                      T.writes(_1_global[v1 // 16, v0, v1 % 16])
# CHECK-NEXT:                      _1_global[v1 // 16, v0, v1 % 16] = _1[v0, v1]
# CHECK-NEXT:              for i, j in T.grid(2, 32):
# CHECK-NEXT:                  with T.sblock("C_update"):
# CHECK-NEXT:                      v_i, v_j, v_k = T.axis.remap("SSR", [i, j, k])
# CHECK-NEXT:                      T.reads(C[v_i, v_j], _0[v_i, v_k], _1_global[v_j // 16, v_k, v_j % 16])
# CHECK-NEXT:                      T.writes(C[v_i, v_j])
# CHECK-NEXT:                      C[v_i, v_j] = C[v_i, v_j] + _0[v_i, v_k] * _1_global[v_j // 16, v_k, v_j % 16]
# CHECK-NEXT:  CODE: 0
