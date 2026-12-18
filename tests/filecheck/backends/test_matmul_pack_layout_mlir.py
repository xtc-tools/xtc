# RUN: python %s 2>&1 | filecheck %s
# UNSUPPORTED: mlir-target=nvgpu

import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend

I, J, K, dtype = 4, 32, 4, "float32"
a = O.tensor((I, K), dtype, name="A")
b = O.tensor((K, J), dtype, name="B")

with O.graph(name="matmul") as gb:
    O.matmul(a, b, name="C")

impl = Backend(gb.graph)

# Pack the row of B read at each k as j/4 panels of 4 elements, with one unused
# row of 4 elements at the end of each panel
sch = impl.get_scheduler()
sch.interchange(["k", "i", "j"])
sch.pack_at("k", 1, layout="(k,j)->(j,k+1,j#4)")
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="matmul_pack_layout_mlir",
    print_source_ir=True,
    print_transformed_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       // -----// IR Dump Before transform //----- //
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @matmul(%arg0: memref<4x4xf32> {llvm.noalias}, %arg1: memref<4x32xf32> {llvm.noalias}, %arg2: memref<4x32xf32> {llvm.noalias}) {
# CHECK-NEXT:      %cst = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      linalg.fill {__xtc_id_C_0_} ins(%cst : f32) outs(%arg2 : memref<4x32xf32>)
# CHECK-NEXT:      linalg.matmul {__xtc_id_C_} ins(%arg0, %arg1 : memref<4x4xf32>, memref<4x32xf32>) outs(%arg2 : memref<4x32xf32>)
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @_vecto(%arg0: !transform.any_op {transform.consumed}) {
# CHECK-NEXT:      transform.structured.vectorize %arg0 : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
# CHECK-NEXT:      %0 = transform.structured.match attributes {__xtc_id_C_0_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op, %loops = transform.structured.tile_using_for %0 tile_sizes [1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops "./i" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_0, %loops_1 = transform.structured.tile_using_for %tiled_linalg_op tile_sizes [0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_1 "./j" : !transform.any_op
# CHECK-NEXT:      %1 = transform.structured.match attributes {__xtc_id_C_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %1 {
# CHECK-NEXT:        transform.apply_patterns.memref.fold_memref_alias_ops
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_2, %loops_3 = transform.structured.tile_using_for %1 tile_sizes [0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_3 "./k" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_4, %loops_5 = transform.structured.tile_using_for %tiled_linalg_op_2 tile_sizes [1, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_5 "./i" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_6, %loops_7 = transform.structured.tile_using_for %tiled_linalg_op_4 tile_sizes [0, 1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_7 "./j" : !transform.any_op
# CHECK-NEXT:      %packing_op, %transformed = transform.xtc.promote_with_layout %tiled_linalg_op_6 at %loops_3 input(1) layout_dims = [1, 0, 1] layout_cuts = [0, 0, 4] layout_pads = [0, 1, 0] : (!transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  // -----// IR Dump After transform //----- //
# CHECK-NEXT:  #map = affine_map<(d0, d1, d2) -> (d1, d0, d2)>
# CHECK-NEXT:  #map1 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
# CHECK-NEXT:  #map2 = affine_map<()[s0] -> (s0 floordiv 4)>
# CHECK-NEXT:  #map3 = affine_map<()[s0] -> (s0 mod 4)>
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @matmul(%arg0: memref<4x4xf32> {llvm.noalias}, %arg1: memref<4x32xf32> {llvm.noalias}, %arg2: memref<4x32xf32> {llvm.noalias}) {
# CHECK-NEXT:      %cst = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %c0 = arith.constant 0 : index
# CHECK-NEXT:      %c4 = arith.constant 4 : index
# CHECK-NEXT:      %c1 = arith.constant 1 : index
# CHECK-NEXT:      scf.for %arg3 = %c0 to %c4 step %c1 {
# CHECK-NEXT:        %subview = memref.subview %arg2[%arg3, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        %c0_3 = arith.constant 0 : index
# CHECK-NEXT:        %c32 = arith.constant 32 : index
# CHECK-NEXT:        %c1_4 = arith.constant 1 : index
# CHECK-NEXT:        scf.for %arg4 = %c0_3 to %c32 step %c1_4 {
# CHECK-NEXT:          %subview_5 = memref.subview %subview[0, %arg4] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          linalg.fill {__xtc_id_C_0_} ins(%cst : f32) outs(%subview_5 : memref<1x1xf32, strided<[32, 1], offset: ?>>)
# CHECK-NEXT:        } {"./j"}
# CHECK-NEXT:      } {"./i"}
# CHECK-NEXT:      %c0_0 = arith.constant 0 : index
# CHECK-NEXT:      %c4_1 = arith.constant 4 : index
# CHECK-NEXT:      %c1_2 = arith.constant 1 : index
# CHECK-NEXT:      scf.for %arg3 = %c0_0 to %c4_1 step %c1_2 {
# CHECK-NEXT:        %subview = memref.subview %arg0[0, %arg3] [4, 1] [1, 1] : memref<4x4xf32> to memref<4x1xf32, strided<[4, 1], offset: ?>>
# CHECK-NEXT:        %subview_3 = memref.subview %arg1[%arg3, 0] [1, 32] [1, 1] : memref<4x32xf32> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:        %alloca = memref.alloca() {alignment = 256 : i64} : memref<8x2x4xf32>
# CHECK-NEXT:        %subview_4 = memref.subview %alloca[0, 0, 0] [8, 1, 4] [1, 1, 1] : memref<8x2x4xf32> to memref<8x1x4xf32, strided<[8, 4, 1]>>
# CHECK-NEXT:        %expand_shape = memref.expand_shape %subview_3 [[0], [1, 2]] output_shape [1, 8, 4] : memref<1x32xf32, strided<[32, 1], offset: ?>> into memref<1x8x4xf32, strided<[32, 4, 1], offset: ?>>
# CHECK-NEXT:        linalg.generic {indexing_maps = [#map, #map1], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expand_shape : memref<1x8x4xf32, strided<[32, 4, 1], offset: ?>>) outs(%subview_4 : memref<8x1x4xf32, strided<[8, 4, 1]>>) {
# CHECK-NEXT:        ^bb0(%in: f32, %out: f32):
# CHECK-NEXT:          linalg.yield %in : f32
# CHECK-NEXT:        }
# CHECK-NEXT:        %subview_5 = memref.subview %arg2[0, 0] [4, 32] [1, 1] : memref<4x32xf32> to memref<4x32xf32, strided<[32, 1]>>
# CHECK-NEXT:        %c0_6 = arith.constant 0 : index
# CHECK-NEXT:        %c4_7 = arith.constant 4 : index
# CHECK-NEXT:        %c1_8 = arith.constant 1 : index
# CHECK-NEXT:        scf.for %arg4 = %c0_6 to %c4_7 step %c1_8 {
# CHECK-NEXT:          %subview_9 = memref.subview %subview[%arg4, 0] [1, 1] [1, 1] : memref<4x1xf32, strided<[4, 1], offset: ?>> to memref<1x1xf32, strided<[4, 1], offset: ?>>
# CHECK-NEXT:          %subview_10 = memref.subview %subview_5[%arg4, 0] [1, 32] [1, 1] : memref<4x32xf32, strided<[32, 1]>> to memref<1x32xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:          %c0_11 = arith.constant 0 : index
# CHECK-NEXT:          %c32 = arith.constant 32 : index
# CHECK-NEXT:          %c1_12 = arith.constant 1 : index
# CHECK-NEXT:          scf.for %arg5 = %c0_11 to %c32 step %c1_12 {
# CHECK-NEXT:            %subview_13 = memref.subview %subview_9[0, 0] [1, 1] [1, 1] : memref<1x1xf32, strided<[4, 1], offset: ?>> to memref<1x1xf32, strided<[4, 1], offset: ?>>
# CHECK-NEXT:            %subview_14 = memref.subview %subview_10[0, %arg5] [1, 1] [1, 1] : memref<1x32xf32, strided<[32, 1], offset: ?>> to memref<1x1xf32, strided<[32, 1], offset: ?>>
# CHECK-NEXT:            %0 = affine.apply #map2()[%arg5]
# CHECK-NEXT:            %1 = affine.apply #map3()[%arg5]
# CHECK-NEXT:            %subview_15 = memref.subview %alloca[%0, 0, %1] [1, 1, 1] [1, 1, 1] : memref<8x2x4xf32> to memref<f32, strided<[], offset: ?>>
# CHECK-NEXT:            %expand_shape_16 = memref.expand_shape %subview_15 [] output_shape [1, 1] : memref<f32, strided<[], offset: ?>> into memref<1x1xf32, strided<[1, 1], offset: ?>>
# CHECK-NEXT:            linalg.matmul {__xtc_id_C_} ins(%subview_13, %expand_shape_16 : memref<1x1xf32, strided<[4, 1], offset: ?>>, memref<1x1xf32, strided<[1, 1], offset: ?>>) outs(%subview_14 : memref<1x1xf32, strided<[32, 1], offset: ?>>)
# CHECK-NEXT:          } {"./j"}
# CHECK-NEXT:        } {"./i"}
# CHECK-NEXT:      } {"./k"}
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  CODE: 0
