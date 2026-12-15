# RUN: python %s 2>&1 | filecheck %s
# UNSUPPORTED: mlir-target=nvgpu

import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend

I, J, K, dtype = 4, 32, 4, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

impl = Backend(gb.graph, use_tensor_dialect=True)

# Pack the row of B read at each k as j/4 panels of 4 elements, with one unused
# row of 4 elements at the end of each panel
sch = impl.get_scheduler()
sch.interchange(["k", "i", "j"])
sch.pack_at("k", 1, layout="(k,j)->(j,k+1,j#4)")
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_pack_layout_mlir_tensor",
    print_bufferization_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       // -----// IR Dump After Tensor Lowering //----- //
# CHECK-NEXT:  #map = affine_map<(d0, d1, d2) -> (d1, d0, d2)>
# CHECK-NEXT:  #map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
# CHECK-NEXT:  #map2 = affine_map<()[s0] -> (s0 floordiv 4)>
# CHECK-NEXT:  #map3 = affine_map<()[s0] -> (s0 mod 4)>
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @matmul(%arg0: memref<4x4xf32> {llvm.noalias}, %arg1: memref<4x32xf32> {llvm.noalias}, %arg2: memref<4x32xf32> {llvm.noalias}) {
# CHECK-NEXT:      %c32 = arith.constant 32 : index
# CHECK-NEXT:      %c1 = arith.constant 1 : index
# CHECK-NEXT:      %c4 = arith.constant 4 : index
# CHECK-NEXT:      %c0 = arith.constant 0 : index
# CHECK-NEXT:      %cst = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %0 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %arg2) -> (memref<4x32xf32>) {
# CHECK-NEXT:        %subview = memref.subview %arg4[%arg3, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        %2 = scf.for %arg5 = %c0 to %c32 step %c1 iter_args(%arg6 = %subview) -> (memref<1x32xf32, strided<[32, 1], offset: ?>>) {
# CHECK-NEXT:          %subview_1 = memref.subview %arg6[0, %arg5] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          linalg.fill {__xtc_id_C_0_} ins(%cst : f32) outs(%subview_1 : memref<1x1xf32, strided<[32, 1], offset: ?>>)
# CHECK-NEXT:          %subview_2 = memref.subview %arg6[0, %arg5] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          memref.copy %subview_1, %subview_2 : memref<1x1xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          scf.yield %arg6 : memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        } {"./j"}
# CHECK-NEXT:        %subview_0 = memref.subview %arg4[%arg3, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        memref.copy %2, %subview_0 : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        scf.yield %arg4 : memref<4x32xf32>
# CHECK-NEXT:      } {"./i"}
# CHECK-NEXT:      %alloca = memref.alloca() {alignment = 256 : i64} : memref<8x2x4xf32>
# CHECK-NEXT:      %1 = scf.for %arg3 = %c0 to %c4 step %c1 iter_args(%arg4 = %0) -> (memref<4x32xf32>) {
# CHECK-NEXT:        %subview = memref.subview %arg0[0, %arg3] [4, 1] [1, 1] : memref<4x4xf32> to memref<4x1xf32, strided<[4, 1], offset: ?>>
# CHECK-NEXT:        %subview_0 = memref.subview %arg1[%arg3, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        %subview_1 = memref.subview %alloca[0, 0, 0] [8, 1, 4] [1, 1, 1] : memref<8x2x4xf32> to memref<8x1x4xf32, strided<[8, 4, 1]>>
# CHECK-NEXT:        %expand_shape = memref.expand_shape %subview_0 [[0], [1, 2]] output_shape [1, 8, 4] : memref<1x32xf32, strided<[32, 1], offset: ?>> into memref<1x8x4xf32, strided<[32, 4, 1], offset: ?>>
# CHECK-NEXT:        linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape : memref<1x8x4xf32, strided<[32, 4, 1], offset: ?>>) outs(%subview_1 : memref<8x1x4xf32, strided<[8, 4, 1]>>) {
# CHECK-NEXT:        ^bb0(%in: f32, %out: f32):
# CHECK-NEXT:          linalg.yield %in : f32
# CHECK-NEXT:        }
# CHECK-NEXT:        %2 = scf.for %arg5 = %c0 to %c4 step %c1 iter_args(%arg6 = %arg4) -> (memref<4x32xf32>) {
# CHECK-NEXT:          %subview_2 = memref.subview %subview[%arg5, 0] [1, 1] [1, 1] : memref<4x1xf32, strided<[4, 1], offset: ?>> to memref<1x1xf32, strided<[4, 1], offset: ?>>
# CHECK-NEXT:          %subview_3 = memref.subview %arg6[%arg5, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          %3 = scf.for %arg7 = %c0 to %c32 step %c1 iter_args(%arg8 = %subview_3) -> (memref<1x32xf32, strided<[32, 1], offset: ?>>) {
# CHECK-NEXT:            %subview_5 = memref.subview %arg8[0, %arg7] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:            %4 = affine.apply #map2()[%arg7]
# CHECK-NEXT:            %5 = affine.apply #map3()[%arg7]
# CHECK-NEXT:            %subview_6 = memref.subview %subview_1[%4, 0, %5] [1, 1, 1] [1, 1, 1] : memref<8x1x4xf32, strided<[8, 4, 1]>> to memref<f32, strided<[], offset: ?>>
# CHECK-NEXT:            %expand_shape_7 = memref.expand_shape %subview_6 [] output_shape [1, 1] : memref<f32, strided<[], offset: ?>> into memref<1x1xf32, strided<[1, 1], offset: ?>>
# CHECK-NEXT:            linalg.matmul {__xtc_id_C_} ins(%subview_2, %expand_shape_7 : memref<1x1xf32, strided<[4, 1], offset: ?>>, memref<1x1xf32, strided<[1, 1], offset: ?>>) outs(%subview_5 : memref<1x1xf32, strided<[32, 1], offset: ?>>)
# CHECK-NEXT:            %subview_8 = memref.subview %arg8[0, %arg7] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:            memref.copy %subview_5, %subview_8 : memref<1x1xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:            scf.yield %arg8 : memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          } {"./j"}
# CHECK-NEXT:          %subview_4 = memref.subview %arg6[%arg5, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          memref.copy %3, %subview_4 : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          scf.yield %arg6 : memref<4x32xf32>
# CHECK-NEXT:        } {"./i"}
# CHECK-NEXT:        scf.yield %2 : memref<4x32xf32>
# CHECK-NEXT:      } {"./k"}
# CHECK-NEXT:      memref.copy %1, %arg2 : memref<4x32xf32> to memref<4x32xf32>
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  CODE: 0
