# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm, tvm_cuda

import xtc.graphs.xtc.op as O
from xtc.backends.tvm.TVMBackend import TVMBackend as Backend

from xtc.runtimes.accelerator.gpu import GPUDevice

# Create device
gpu = GPUDevice()
I, J, K, dtype = 256, 256, 256, "bfloat16"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul_relu") as gb:
    m = O.matmul(a, b, name="matmul", acc_dtype="float32")
    O.relu(m, name="relu")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler(default_node="matmul")
sch.tile("i", {"i1": 8})
sch.tile("j", {"j1": 8})
sch.tile("k", {"k1": 16})
sch.interchange(["i", "j", "i1", "j1", "k", "k1"])
sch.gpu_block(["i", "j"])
sch.gpu_thread(["i1", "j1"])
sch.fuse_consumer_at("j1")
sched = sch.schedule()

comp = impl.get_compiler(
    target=gpu,
    shared_lib=True,
    dump_file="gpu_matmul_tvm_relu_fused_bf16",
    print_source_ir=True,
    print_transformed_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")

# CHECK:       graph:
# CHECK-NEXT:    name: matmul_relu
# CHECK-NEXT:    inputs:
# CHECK-NEXT:    - %0 : 256x256xbfloat16
# CHECK-NEXT:    - %1 : 256x256xbfloat16
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %3 : 256x256xbfloat16
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %2: matmul(%0, %1, acc_dtype=float32) {name = 'matmul'} : [256x256xbfloat16, 256x256xbfloat16] -> [256x256xbfloat16]
# CHECK-NEXT:    - %3: relu(%2) {name = 'relu'} : [256x256xbfloat16] -> [256x256xbfloat16]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul_relu(_0: T.Buffer((256, 256), "bfloat16"), _1: T.Buffer((256, 256), "bfloat16"), relu: T.Buffer((256, 256), "bfloat16")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          matmul = T.sblock_alloc_buffer((256, 256))
# CHECK-NEXT:          matmul_cast = T.sblock_alloc_buffer((256, 256), "bfloat16")
# CHECK-NEXT:          for i, j, k in T.grid(256, 256, 256):
# CHECK-NEXT:              with T.sblock("matmul"):
# CHECK-NEXT:                  v_i, v_j, v_k = T.axis.remap("SSR", [i, j, k])
# CHECK-NEXT:                  T.reads(_0[v_i, v_k], _1[v_k, v_j])
# CHECK-NEXT:                  T.writes(matmul[v_i, v_j])
# CHECK-NEXT:                  with T.init():
# CHECK-NEXT:                      matmul[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:                  matmul[v_i, v_j] = matmul[v_i, v_j] + T.Cast("float32", _0[v_i, v_k]) * T.Cast("float32", _1[v_k, v_j])
# CHECK-NEXT:          for i, j in T.grid(256, 256):
# CHECK-NEXT:              with T.sblock("matmul_cast"):
# CHECK-NEXT:                  v_i, v_j = T.axis.remap("SS", [i, j])
# CHECK-NEXT:                  T.reads(matmul[v_i, v_j])
# CHECK-NEXT:                  T.writes(matmul_cast[v_i, v_j])
# CHECK-NEXT:                  matmul_cast[v_i, v_j] = T.Cast("bfloat16", matmul[v_i, v_j])
# CHECK-NEXT:          for i, j in T.grid(256, 256):
# CHECK-NEXT:              with T.sblock("relu"):
# CHECK-NEXT:                  v_i, v_j = T.axis.remap("SS", [i, j])
# CHECK-NEXT:                  T.reads(matmul_cast[v_i, v_j])
# CHECK-NEXT:                  T.writes(relu[v_i, v_j])
# CHECK-NEXT:                  relu[v_i, v_j] = T.max(T.bfloat16(0.0), matmul_cast[v_i, v_j])
# CHECK-NEXT:  O = sch.get_sblock("matmul")
# CHECK-NEXT:  i, j, k, = sch.get_loops(O)
# CHECK-NEXT:  O_F0 = sch.get_consumers(O)[0]
# CHECK-NEXT:  O_F1 = sch.get_consumers(O_F0)[0]
# CHECK-NEXT:  O_W0 = sch.cache_write(O, 0, "local")
# CHECK-NEXT:  i, i1, = sch.split(i, factors=[None, 8])
# CHECK-NEXT:  j, j1, = sch.split(j, factors=[None, 8])
# CHECK-NEXT:  k, k1, = sch.split(k, factors=[None, 16])
# CHECK-NEXT:  sch.reorder(i, j, i1, j1, k, k1)
# CHECK-NEXT:  sch.bind(i, 'blockIdx.x')
# CHECK-NEXT:  sch.bind(j, 'blockIdx.y')
# CHECK-NEXT:  sch.bind(i1, 'threadIdx.x')
# CHECK-NEXT:  sch.bind(j1, 'threadIdx.y')
# CHECK-NEXT:  sch.reverse_compute_at(O_W0, j1)
# CHECK-NEXT:  sch.reverse_compute_inline(O_F0)
# CHECK-NEXT:  sch.reverse_compute_inline(O_F1)
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def matmul_relu(_0: T.Buffer((256, 256), "bfloat16"), _1: T.Buffer((256, 256), "bfloat16"), relu: T.Buffer((256, 256), "bfloat16")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          matmul_local = T.sblock_alloc_buffer((256, 256), scope="local")
# CHECK-NEXT:          for i_0 in T.thread_binding(32, thread="blockIdx.x"):
# CHECK-NEXT:              for j_0 in T.thread_binding(32, thread="blockIdx.y"):
# CHECK-NEXT:                  for i_1 in T.thread_binding(8, thread="threadIdx.x"):
# CHECK-NEXT:                      for j_1 in T.thread_binding(8, thread="threadIdx.y"):
# CHECK-NEXT:                          with T.sblock("matmul_init"):
# CHECK-NEXT:                              v_i = T.axis.spatial(256, i_0 * 8 + i_1)
# CHECK-NEXT:                              v_j = T.axis.spatial(256, j_0 * 8 + j_1)
# CHECK-NEXT:                              T.reads()
# CHECK-NEXT:                              T.writes(matmul_local[v_i, v_j])
# CHECK-NEXT:                              matmul_local[v_i, v_j] = T.float32(0.0)
# CHECK-NEXT:                          for k_0, k_1 in T.grid(16, 16):
# CHECK-NEXT:                              with T.sblock("matmul_update"):
# CHECK-NEXT:                                  v_i = T.axis.spatial(256, i_0 * 8 + i_1)
# CHECK-NEXT:                                  v_j = T.axis.spatial(256, j_0 * 8 + j_1)
# CHECK-NEXT:                                  v_k = T.axis.reduce(256, k_0 * 16 + k_1)
# CHECK-NEXT:                                  T.reads(matmul_local[v_i, v_j], _0[v_i, v_k], _1[v_k, v_j])
# CHECK-NEXT:                                  T.writes(matmul_local[v_i, v_j])
# CHECK-NEXT:                                  matmul_local[v_i, v_j] = matmul_local[v_i, v_j] + T.Cast("float32", _0[v_i, v_k]) * T.Cast("float32", _1[v_k, v_j])
# CHECK-NEXT:                          with T.sblock("matmul_local"):
# CHECK-NEXT:                              v0 = T.axis.spatial(256, i_0 * 8 + i_1)
# CHECK-NEXT:                              v1 = T.axis.spatial(256, j_0 * 8 + j_1)
# CHECK-NEXT:                              T.reads(matmul_local[v0, v1])
# CHECK-NEXT:                              T.writes(relu[v0, v1])
# CHECK-NEXT:                              relu[v0, v1] = T.max(T.bfloat16(0.0), T.Cast("bfloat16", matmul_local[v0, v1]))
# CHECK-NEXT:  CODE: 0
