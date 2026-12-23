# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm

import xtc.graphs.xtc.op as O
from xtc.backends.tvm import Backend

N, H, W, F, R, S, C, SH, SW, dtype = 1, 8, 8, 16, 3, 3, 3, 1, 1, "float32"
a = O.tensor((N, H + R - 1, W + S - 1, C), dtype, name="I")
b = O.tensor((R, S, C, F), dtype, name="W")
scale = O.tensor((F,), dtype, name="scale")
bias = O.tensor((F,), dtype, name="bias")

with O.graph(name="conv2d_mul_add_relu") as gb:
    c = O.conv2d(a, b, stride=(SH, SW), name="conv")
    d = O.mul(c, scale, name="mul")
    e = O.add(d, bias, name="add")
    f = O.relu(e, name="relu")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler(default_node="conv")
sch.tile("h", {"h1": 2})
sch.interchange(["b", "h", "w", "r", "s", "c", "h1", "f"])
sch.unroll({"h1": 2})
sch.vectorize(["f"])
sch.buffer_at("w")
sch.fuse_consumer_at("w", chain=True)
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="conv2d_mul_add_relu_fused_tvm",
    print_source_ir=True,
    print_transformed_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       graph:
# CHECK-NEXT:    name: conv2d_mul_add_relu
# CHECK-NEXT:    inputs:
# CHECK-NEXT:    - %0 : 1x10x10x3xfloat32
# CHECK-NEXT:    - %1 : 3x3x3x16xfloat32
# CHECK-NEXT:    - %2 : 16xfloat32
# CHECK-NEXT:    - %3 : 16xfloat32
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %7 : 1x8x8x16xfloat32
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %4: conv2d(%0, %1, stride=(1, 1)) {name = 'conv'} : [1x10x10x3xfloat32, 3x3x3x16xfloat32] -> [1x8x8x16xfloat32]
# CHECK-NEXT:    - %5: mul(%4, %2) {name = 'mul'} : [1x8x8x16xfloat32, 16xfloat32] -> [1x8x8x16xfloat32]
# CHECK-NEXT:    - %6: add(%5, %3) {name = 'add'} : [1x8x8x16xfloat32, 16xfloat32] -> [1x8x8x16xfloat32]
# CHECK-NEXT:    - %7: relu(%6) {name = 'relu'} : [1x8x8x16xfloat32] -> [1x8x8x16xfloat32]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def conv2d_mul_add_relu(_0: T.Buffer((1, 10, 10, 3), "float32"), _1: T.Buffer((3, 3, 3, 16), "float32"), _2: T.Buffer((16,), "float32"), _3: T.Buffer((16,), "float32"), relu: T.Buffer((1, 8, 8, 16), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          conv = T.sblock_alloc_buffer((1, 8, 8, 16))
# CHECK-NEXT:          mul = T.sblock_alloc_buffer((1, 8, 8, 16))
# CHECK-NEXT:          add = T.sblock_alloc_buffer((1, 8, 8, 16))
# CHECK-NEXT:          for b, h, w, f, r, s, c in T.grid(1, 8, 8, 16, 3, 3, 3):
# CHECK-NEXT:              with T.sblock("conv"):
# CHECK-NEXT:                  v_b, v_h, v_w, v_f, v_r, v_s, v_c = T.axis.remap("SSSSRRR", [b, h, w, f, r, s, c])
# CHECK-NEXT:                  T.reads(_0[v_b, v_h + v_r, v_w + v_s, v_c], _1[v_r, v_s, v_c, v_f])
# CHECK-NEXT:                  T.writes(conv[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                  with T.init():
# CHECK-NEXT:                      conv[v_b, v_h, v_w, v_f] = T.float32(0.0)
# CHECK-NEXT:                  conv[v_b, v_h, v_w, v_f] = conv[v_b, v_h, v_w, v_f] + _0[v_b, v_h + v_r, v_w + v_s, v_c] * _1[v_r, v_s, v_c, v_f]
# CHECK-NEXT:          for i, j, k, l in T.grid(1, 8, 8, 16):
# CHECK-NEXT:              with T.sblock("mul"):
# CHECK-NEXT:                  v_i, v_j, v_k, v_l = T.axis.remap("SSSS", [i, j, k, l])
# CHECK-NEXT:                  T.reads(conv[v_i, v_j, v_k, v_l], _2[v_l])
# CHECK-NEXT:                  T.writes(mul[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  mul[v_i, v_j, v_k, v_l] = conv[v_i, v_j, v_k, v_l] * _2[v_l]
# CHECK-NEXT:          for i, j, k, l in T.grid(1, 8, 8, 16):
# CHECK-NEXT:              with T.sblock("add"):
# CHECK-NEXT:                  v_i, v_j, v_k, v_l = T.axis.remap("SSSS", [i, j, k, l])
# CHECK-NEXT:                  T.reads(mul[v_i, v_j, v_k, v_l], _3[v_l])
# CHECK-NEXT:                  T.writes(add[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  add[v_i, v_j, v_k, v_l] = mul[v_i, v_j, v_k, v_l] + _3[v_l]
# CHECK-NEXT:          for i, j, k, l in T.grid(1, 8, 8, 16):
# CHECK-NEXT:              with T.sblock("relu"):
# CHECK-NEXT:                  v_i, v_j, v_k, v_l = T.axis.remap("SSSS", [i, j, k, l])
# CHECK-NEXT:                  T.reads(add[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  T.writes(relu[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  relu[v_i, v_j, v_k, v_l] = T.max(T.float32(0.0), add[v_i, v_j, v_k, v_l])
# CHECK-NEXT:  O = sch.get_sblock("conv")
# CHECK-NEXT:  b, h, w, f, r, s, c, = sch.get_loops(O)
# CHECK-NEXT:  O_F0 = sch.get_sblock("mul")
# CHECK-NEXT:  O_W0 = sch.cache_write(O, 0, "global")
# CHECK-NEXT:  h, h1, = sch.split(h, factors=[None, 2])
# CHECK-NEXT:  sch.reorder(b, h, w, r, s, c, h1, f)
# CHECK-NEXT:  sch.reverse_compute_at(O_W0, w, preserve_unit_loops=True)
# CHECK-NEXT:  *_, _, write_back_h1, __write_back_unit_2, write_back_f, = sch.get_loops(O_W0)
# CHECK-NEXT:  write_back_h1, __u_write_back_h1, = sch.split(write_back_h1, factors=[None, 2])
# CHECK-NEXT:  sch.reorder(__write_back_unit_2, write_back_h1, __u_write_back_h1, write_back_f)
# CHECK-NEXT:  sch.unroll(__u_write_back_h1)
# CHECK-NEXT:  sch.vectorize(write_back_f)
# CHECK-NEXT:  sch.reverse_compute_at(O_F0, w, preserve_unit_loops=True)
# CHECK-NEXT:  sch.unroll(h1)
# CHECK-NEXT:  sch.vectorize(f)
# CHECK-NEXT:  O_F0 = sch.get_sblock("mul")
# CHECK-NEXT:  O_F1 = sch.get_sblock("add")
# CHECK-NEXT:  O_F2 = sch.get_sblock("relu")
# CHECK-NEXT:  *_, _, mul_h1, __consumer_unit_2, mul_f, = sch.get_loops(O_F0)
# CHECK-NEXT:  mul_h1, __u_mul_h1, = sch.split(mul_h1, factors=[None, 2])
# CHECK-NEXT:  sch.reorder(__consumer_unit_2, mul_h1, __u_mul_h1, mul_f)
# CHECK-NEXT:  sch.unroll(__u_mul_h1)
# CHECK-NEXT:  sch.vectorize(mul_f)
# CHECK-NEXT:  sch.reverse_compute_inline(O_F1)
# CHECK-NEXT:  sch.reverse_compute_inline(O_F2)
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def conv2d_mul_add_relu(_0: T.Buffer((1, 10, 10, 3), "float32"), _1: T.Buffer((3, 3, 3, 16), "float32"), _2: T.Buffer((16,), "float32"), _3: T.Buffer((16,), "float32"), relu: T.Buffer((1, 8, 8, 16), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          conv = T.sblock_alloc_buffer((1, 8, 8, 16))
# CHECK-NEXT:          conv_global = T.sblock_alloc_buffer((1, 8, 8, 16))
# CHECK-NEXT:          for b, h_0, w in T.grid(1, 4, 8):
# CHECK-NEXT:              for h_1_init in T.unroll(2):
# CHECK-NEXT:                  for f_init in T.vectorized(16):
# CHECK-NEXT:                      with T.sblock("conv_init"):
# CHECK-NEXT:                          v_b = T.axis.spatial(1, b)
# CHECK-NEXT:                          v_h = T.axis.spatial(8, h_0 * 2 + h_1_init)
# CHECK-NEXT:                          v_w, v_f = T.axis.remap("SS", [w, f_init])
# CHECK-NEXT:                          T.reads()
# CHECK-NEXT:                          T.writes(conv_global[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                          conv_global[v_b, v_h, v_w, v_f] = T.float32(0.0)
# CHECK-NEXT:              for r, s, c in T.grid(3, 3, 3):
# CHECK-NEXT:                  for h_1 in T.unroll(2):
# CHECK-NEXT:                      for f in T.vectorized(16):
# CHECK-NEXT:                          with T.sblock("conv_update"):
# CHECK-NEXT:                              v_b = T.axis.spatial(1, b)
# CHECK-NEXT:                              v_h = T.axis.spatial(8, h_0 * 2 + h_1)
# CHECK-NEXT:                              v_w, v_f, v_r, v_s, v_c = T.axis.remap("SSRRR", [w, f, r, s, c])
# CHECK-NEXT:                              T.reads(conv_global[v_b, v_h, v_w, v_f], _0[v_b, v_h + v_r, v_w + v_s, v_c], _1[v_r, v_s, v_c, v_f])
# CHECK-NEXT:                              T.writes(conv_global[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                              conv_global[v_b, v_h, v_w, v_f] = conv_global[v_b, v_h, v_w, v_f] + _0[v_b, v_h + v_r, v_w + v_s, v_c] * _1[v_r, v_s, v_c, v_f]
# CHECK-NEXT:              for ax0, ax2, ax1_0 in T.grid(1, 1, 1):
# CHECK-NEXT:                  for ax1_1 in T.unroll(2):
# CHECK-NEXT:                      for ax3 in T.vectorized(16):
# CHECK-NEXT:                          with T.sblock("conv_global"):
# CHECK-NEXT:                              v0 = T.axis.spatial(1, ax0)
# CHECK-NEXT:                              v1 = T.axis.spatial(8, h_0 * 2 + ax1_0 * 2 + ax1_1)
# CHECK-NEXT:                              v2 = T.axis.spatial(8, w + ax2)
# CHECK-NEXT:                              v3 = T.axis.spatial(16, ax3)
# CHECK-NEXT:                              T.reads(conv_global[v0, v1, v2, v3])
# CHECK-NEXT:                              T.writes(conv[v0, v1, v2, v3])
# CHECK-NEXT:                              conv[v0, v1, v2, v3] = conv_global[v0, v1, v2, v3]
# CHECK-NEXT:              for ax0, ax2, ax1_0 in T.grid(1, 1, 1):
# CHECK-NEXT:                  for ax1_1 in T.unroll(2):
# CHECK-NEXT:                      for ax3 in T.vectorized(16):
# CHECK-NEXT:                          with T.sblock("mul"):
# CHECK-NEXT:                              v_i = T.axis.spatial(1, ax0)
# CHECK-NEXT:                              v_j = T.axis.spatial(8, h_0 * 2 + ax1_0 * 2 + ax1_1)
# CHECK-NEXT:                              v_k = T.axis.spatial(8, w + ax2)
# CHECK-NEXT:                              v_l = T.axis.spatial(16, ax3)
# CHECK-NEXT:                              T.reads(conv[v_i, v_j, v_k, v_l], _2[v_l], _3[v_l])
# CHECK-NEXT:                              T.writes(relu[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                              relu[v_i, v_j, v_k, v_l] = T.max(T.float32(0.0), conv[v_i, v_j, v_k, v_l] * _2[v_l] + _3[v_l])
# CHECK-NEXT:  CODE: 0
