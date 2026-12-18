# RUN: python %s 2>&1 | filecheck %s
# REQUIRES: module_tvm

import xtc.graphs.xtc.op as O
from xtc.backends.tvm import TVMBackend as Backend

# Small conv2d
N, H, W, F, R, S, C, SH, SW, dtype = 1, 8, 8, 16, 5, 5, 3, 2, 2, "float32"
a = O.tensor((N, H, W, C), dtype, name="I")
b = O.tensor((R, S, C, F), dtype, name="W")

with O.graph(name="pad_conv2d_nhwc_mini") as gb:
    p = O.pad2d(a, padding=2, name="pad")
    c = O.conv2d(p, b, stride=(SH, SW), name="conv")
    O.relu(c, name="relu")

graph = gb.graph
print(graph)

impl = Backend(graph)

sch = impl.get_scheduler(default_node="conv")
sch.interchange(["b", "h", "w", "r", "s", "c", "f"])
sch.fuse_producer_at("r", 0)
sch.fuse_consumer_at("w")
sch.vectorize(["f"])
sched = sch.schedule()
comp = impl.get_compiler(
    shared_lib=True,
    dump_file="pad_conv2d_relu_fused_tvm",
    print_source_ir=True,
    print_transformed_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")

# CHECK:       graph:
# CHECK-NEXT:    name: pad_conv2d_nhwc_mini
# CHECK-NEXT:    inputs:
# CHECK-NEXT:    - %0 : 1x8x8x3xfloat32
# CHECK-NEXT:    - %1 : 5x5x3x16xfloat32
# CHECK-NEXT:    outputs:
# CHECK-NEXT:    - %4 : 1x4x4x16xfloat32
# CHECK-NEXT:    nodes:
# CHECK-NEXT:    - %2: pad2d(%0, padding={-3: (2, 2), -2: (2, 2)}, constant_value=0) {name = 'pad'} : [1x8x8x3xfloat32] -> [1x12x12x3xfloat32]
# CHECK-NEXT:    - %3: conv2d(%2, %1, stride=(2, 2)) {name = 'conv'} : [1x12x12x3xfloat32, 5x5x3x16xfloat32] -> [1x4x4x16xfloat32]
# CHECK-NEXT:    - %4: relu(%3) {name = 'relu'} : [1x4x4x16xfloat32] -> [1x4x4x16xfloat32]
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def pad_conv2d_nhwc_mini(_0: T.Buffer((1, 8, 8, 3), "float32"), _1: T.Buffer((5, 5, 3, 16), "float32"), relu: T.Buffer((1, 4, 4, 16), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          pad = T.sblock_alloc_buffer((1, 12, 12, 3))
# CHECK-NEXT:          conv = T.sblock_alloc_buffer((1, 4, 4, 16))
# CHECK-NEXT:          for b, h, w, c in T.grid(1, 12, 12, 3):
# CHECK-NEXT:              with T.sblock("pad"):
# CHECK-NEXT:                  v_b, v_h, v_w, v_c = T.axis.remap("SSSS", [b, h, w, c])
# CHECK-NEXT:                  T.reads(_0[v_b, v_h - 2, v_w - 2, v_c])
# CHECK-NEXT:                  T.writes(pad[v_b, v_h, v_w, v_c])
# CHECK-NEXT:                  pad[v_b, v_h, v_w, v_c] = T.if_then_else(2 <= v_h and v_h < 10 and 2 <= v_w and v_w < 10, _0[v_b, v_h - 2, v_w - 2, v_c], T.float32(0.0))
# CHECK-NEXT:          for b, h, w, f, r, s, c in T.grid(1, 4, 4, 16, 5, 5, 3):
# CHECK-NEXT:              with T.sblock("conv"):
# CHECK-NEXT:                  v_b, v_h, v_w, v_f, v_r, v_s, v_c = T.axis.remap("SSSSRRR", [b, h, w, f, r, s, c])
# CHECK-NEXT:                  T.reads(pad[v_b, v_h * 2 + v_r, v_w * 2 + v_s, v_c], _1[v_r, v_s, v_c, v_f])
# CHECK-NEXT:                  T.writes(conv[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                  with T.init():
# CHECK-NEXT:                      conv[v_b, v_h, v_w, v_f] = T.float32(0.0)
# CHECK-NEXT:                  conv[v_b, v_h, v_w, v_f] = conv[v_b, v_h, v_w, v_f] + pad[v_b, v_h * 2 + v_r, v_w * 2 + v_s, v_c] * _1[v_r, v_s, v_c, v_f]
# CHECK-NEXT:          for i, j, k, l in T.grid(1, 4, 4, 16):
# CHECK-NEXT:              with T.sblock("relu"):
# CHECK-NEXT:                  v_i, v_j, v_k, v_l = T.axis.remap("SSSS", [i, j, k, l])
# CHECK-NEXT:                  T.reads(conv[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  T.writes(relu[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                  relu[v_i, v_j, v_k, v_l] = T.max(T.float32(0.0), conv[v_i, v_j, v_k, v_l])
# CHECK-NEXT:  O = sch.get_sblock("conv")
# CHECK-NEXT:  b, h, w, f, r, s, c, = sch.get_loops(O)
# CHECK-NEXT:  O_F0 = sch.get_sblock("relu")
# CHECK-NEXT:  I_F0 = sch.get_producers(O)[0]
# CHECK-NEXT:  sch.reorder(b, h, w, r, s, c, f)
# CHECK-NEXT:  sch.compute_at(I_F0, r)
# CHECK-NEXT:  sch.reverse_compute_at(O_F0, w, preserve_unit_loops=True)
# CHECK-NEXT:  sch.vectorize(f)
# CHECK-NEXT:  O_F0 = sch.get_sblock("relu")
# CHECK-NEXT:  *_, _, _, _, relu_f, = sch.get_loops(O_F0)
# CHECK-NEXT:  sch.reorder(relu_f)
# CHECK-NEXT:  sch.vectorize(relu_f)
# CHECK-NEXT:  sch = decompose_reduction_initializers(sch)
# CHECK-NEXT:  
# CHECK-NEXT:  # from tvm.script import ir as I
# CHECK-NEXT:  # from tvm.script import tirx as T
# CHECK-NEXT:  # from tvm.tirx.layout import Axis
# CHECK-NEXT:  
# CHECK-NEXT:  @I.ir_module
# CHECK-NEXT:  class Module:
# CHECK-NEXT:      @T.prim_func(s_tir=True)
# CHECK-NEXT:      def pad_conv2d_nhwc_mini(_0: T.Buffer((1, 8, 8, 3), "float32"), _1: T.Buffer((5, 5, 3, 16), "float32"), relu: T.Buffer((1, 4, 4, 16), "float32")):
# CHECK-NEXT:          T.func_attr({"tirx.noalias": True})
# CHECK-NEXT:          # with T.sblock("root"):
# CHECK-NEXT:          pad = T.sblock_alloc_buffer((1, 12, 12, 3))
# CHECK-NEXT:          conv = T.sblock_alloc_buffer((1, 4, 4, 16))
# CHECK-NEXT:          for b, h, w in T.grid(1, 4, 4):
# CHECK-NEXT:              for f_init in T.vectorized(16):
# CHECK-NEXT:                  with T.sblock("conv_init"):
# CHECK-NEXT:                      v_b, v_h, v_w, v_f = T.axis.remap("SSSS", [b, h, w, f_init])
# CHECK-NEXT:                      T.reads()
# CHECK-NEXT:                      T.writes(conv[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                      conv[v_b, v_h, v_w, v_f] = T.float32(0.0)
# CHECK-NEXT:              for r in range(5):
# CHECK-NEXT:                  for ax0, ax1 in T.grid(5, 3):
# CHECK-NEXT:                      with T.sblock("pad"):
# CHECK-NEXT:                          v_b = T.axis.spatial(1, 0)
# CHECK-NEXT:                          v_h = T.axis.spatial(12, h * 2 + r)
# CHECK-NEXT:                          v_w = T.axis.spatial(12, w * 2 + ax0)
# CHECK-NEXT:                          v_c = T.axis.spatial(3, ax1)
# CHECK-NEXT:                          T.reads(_0[v_b, v_h - 2, v_w - 2, v_c])
# CHECK-NEXT:                          T.writes(pad[v_b, v_h, v_w, v_c])
# CHECK-NEXT:                          pad[v_b, v_h, v_w, v_c] = T.if_then_else(2 <= v_h and v_h < 10 and 2 <= v_w and v_w < 10, _0[v_b, v_h - 2, v_w - 2, v_c], T.float32(0.0))
# CHECK-NEXT:                  for s, c in T.grid(5, 3):
# CHECK-NEXT:                      for f in T.vectorized(16):
# CHECK-NEXT:                          with T.sblock("conv_update"):
# CHECK-NEXT:                              v_b, v_h, v_w, v_f, v_r, v_s, v_c = T.axis.remap("SSSSRRR", [b, h, w, f, r, s, c])
# CHECK-NEXT:                              T.reads(conv[v_b, v_h, v_w, v_f], pad[v_b, v_h * 2 + v_r, v_w * 2 + v_s, v_c], _1[v_r, v_s, v_c, v_f])
# CHECK-NEXT:                              T.writes(conv[v_b, v_h, v_w, v_f])
# CHECK-NEXT:                              conv[v_b, v_h, v_w, v_f] = conv[v_b, v_h, v_w, v_f] + pad[v_b, v_h * 2 + v_r, v_w * 2 + v_s, v_c] * _1[v_r, v_s, v_c, v_f]
# CHECK-NEXT:              for ax0, ax1, ax2 in T.grid(1, 1, 1):
# CHECK-NEXT:                  for ax3 in T.vectorized(16):
# CHECK-NEXT:                      with T.sblock("relu"):
# CHECK-NEXT:                          v_i = T.axis.spatial(1, ax0)
# CHECK-NEXT:                          v_j = T.axis.spatial(4, h + ax1)
# CHECK-NEXT:                          v_k = T.axis.spatial(4, w + ax2)
# CHECK-NEXT:                          v_l = T.axis.spatial(16, ax3)
# CHECK-NEXT:                          T.reads(conv[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                          T.writes(relu[v_i, v_j, v_k, v_l])
# CHECK-NEXT:                          relu[v_i, v_j, v_k, v_l] = T.max(T.float32(0.0), conv[v_i, v_j, v_k, v_l])
# CHECK-NEXT:  CODE: 0
