# RUN: python %s 2>&1 | filecheck %s
# UNSUPPORTED: mlir-target=nvgpu

import xtc.graphs.xtc.op as O
from xtc.backends.mlir import Backend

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

impl = Backend(graph, use_tensor_dialect=True)

sch = impl.get_scheduler(default_node="conv")
sch.interchange(["b", "h", "w", "r", "s", "c", "f"])
sch.vectorize(["f"])
sch.fuse_consumer_at("w", chain=True)
sched = sch.schedule()

comp = impl.get_compiler(
    shared_lib=True,
    dump_file="conv2d_mul_add_relu_mlir_tensor",
    print_source_ir=True,
    print_transformed_ir=True,
    print_bufferization_ir=True,
)
module = comp.compile(sched)
executor = module.get_executor(validate=True)
res = executor.execute()
print(f"CODE: {res}")
# CHECK:       // -----// IR Dump Before transform //----- //
# CHECK-NEXT:  #map = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1 + d4, d2 + d5, d6)>
# CHECK-NEXT:  #map1 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d4, d5, d6, d3)>
# CHECK-NEXT:  #map2 = affine_map<(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2, d3)>
# CHECK-NEXT:  #map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
# CHECK-NEXT:  #map4 = affine_map<(d0, d1, d2, d3) -> (d3)>
# CHECK-NEXT:  #map5 = affine_map<(d0, d1, d2, d3) -> ()>
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @conv2d_mul_add_relu(%arg0: tensor<1x10x10x3xf32> {llvm.noalias}, %arg1: tensor<3x3x3x16xf32> {llvm.noalias}, %arg2: tensor<16xf32> {llvm.noalias}, %arg3: tensor<16xf32> {llvm.noalias}, %arg4: memref<1x8x8x16xf32> {llvm.noalias}) {
# CHECK-NEXT:      %0 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %cst = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %1 = linalg.fill {__xtc_id_conv_0_} ins(%cst : f32) outs(%0 : tensor<1x8x8x16xf32>) -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %2 = linalg.generic {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "parallel", "parallel", "parallel", "reduction", "reduction", "reduction"]} ins(%arg0, %arg1 : tensor<1x10x10x3xf32>, tensor<3x3x3x16xf32>) outs(%1 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_conv_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32):
# CHECK-NEXT:        %9 = arith.mulf %in, %in_1 fastmath<fast> : f32
# CHECK-NEXT:        %10 = arith.addf %out, %9 fastmath<fast> : f32
# CHECK-NEXT:        linalg.yield %10 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %3 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %4 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%2, %arg2 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%3 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_mul_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32):
# CHECK-NEXT:        %9 = arith.mulf %in, %in_1 fastmath<fast> : f32
# CHECK-NEXT:        linalg.yield %9 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %5 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %6 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%4, %arg3 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%5 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_add_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32):
# CHECK-NEXT:        %9 = arith.addf %in, %in_1 fastmath<fast> : f32
# CHECK-NEXT:        linalg.yield %9 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %7 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %cst_0 = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %8 = linalg.generic {indexing_maps = [#map3, #map5, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6, %cst_0 : tensor<1x8x8x16xf32>, f32) outs(%7 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_relu_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_1: f32, %out: f32):
# CHECK-NEXT:        %9 = arith.maximumf %in, %in_1 : f32
# CHECK-NEXT:        linalg.yield %9 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      bufferization.materialize_in_destination %8 in restrict writable %arg4 : (tensor<1x8x8x16xf32>, memref<1x8x8x16xf32>) -> ()
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @_vecto(%arg0: !transform.any_op {transform.consumed}) {
# CHECK-NEXT:      transform.structured.vectorize %arg0 : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @_post_bufferize(%arg0: !transform.any_op {transform.readonly}) {
# CHECK-NEXT:      %0 = transform.structured.match attributes {sym_name = "conv2d_mul_add_relu"} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %0 {
# CHECK-NEXT:        transform.apply_patterns.vector.lower_outerproduct
# CHECK-NEXT:        transform.apply_patterns.vector.lower_contraction
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @__transform_main(%arg0: !transform.any_op {transform.readonly}) {
# CHECK-NEXT:      %0 = transform.structured.match attributes {__xtc_id_conv_0_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op, %loops = transform.structured.tile_using_for %0 tile_sizes [1, 0, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops "./b" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_0, %loops_1 = transform.structured.tile_using_for %tiled_linalg_op tile_sizes [0, 1, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_1 "./h" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_2, %loops_3 = transform.structured.tile_using_for %tiled_linalg_op_0 tile_sizes [0, 0, 1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_3 "./w" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_4, %loops_5 = transform.structured.tile_using_for %tiled_linalg_op_2 tile_sizes [0, 0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_5 "./f" : !transform.any_op
# CHECK-NEXT:      %1 = transform.structured.match attributes {__xtc_id_conv_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_6, %loops_7 = transform.structured.tile_using_for %1 tile_sizes [1, 0, 0, 0, 0, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_7 "./b" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_8, %loops_9 = transform.structured.tile_using_for %tiled_linalg_op_6 tile_sizes [0, 1, 0, 0, 0, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_9 "./h" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_10, %loops_11 = transform.structured.tile_using_for %tiled_linalg_op_8 tile_sizes [0, 0, 1, 0, 0, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_11 "./w" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_12, %loops_13 = transform.structured.tile_using_for %tiled_linalg_op_10 tile_sizes [0, 0, 0, 0, 1, 0, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_13 "./r" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_14, %loops_15 = transform.structured.tile_using_for %tiled_linalg_op_12 tile_sizes [0, 0, 0, 0, 0, 1, 0] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_15 "./s" : !transform.any_op
# CHECK-NEXT:      %tiled_linalg_op_16, %loops_17 = transform.structured.tile_using_for %tiled_linalg_op_14 tile_sizes [0, 0, 0, 0, 0, 0, 1] : (!transform.any_op) -> (!transform.any_op, !transform.any_op)
# CHECK-NEXT:      transform.annotate %loops_17 "./c" : !transform.any_op
# CHECK-NEXT:      %2 = transform.get_parent_op %tiled_linalg_op_16 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %2 {
# CHECK-NEXT:        transform.apply_patterns.xtc.fold_unit_extent_dims_via_slices_for_vectorization
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      %3 = transform.structured.match interface{LinalgOp} in %2 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.include @_vecto failures(suppress) (%3) : (!transform.any_op) -> ()
# CHECK-NEXT:      %4 = transform.get_parent_op %loops_7 {isolated_from_above} : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %4 {
# CHECK-NEXT:        transform.apply_patterns.vector.reduction_to_contract
# CHECK-NEXT:        transform.apply_patterns.vector.fold_arith_extension
# CHECK-NEXT:        transform.apply_patterns.vector.transfer_permutation_patterns
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      %5 = transform.structured.match attributes {__xtc_id_mul_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_consumer, %new_loops:3 = transform.xtc.fuse_consumer %5 into %loops_7, %loops_9, %loops_11 {in_place} : (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
# CHECK-NEXT:      %6 = transform.structured.match attributes {__xtc_id_add_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_consumer_18, %new_loops_19:3 = transform.xtc.fuse_consumer %6 into %new_loops#0, %new_loops#1, %new_loops#2 {in_place} : (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
# CHECK-NEXT:      %7 = transform.structured.match attributes {__xtc_id_relu_} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %tiled_consumer_20, %new_loops_21:3 = transform.xtc.fuse_consumer %7 into %new_loops_19#0, %new_loops_19#1, %new_loops_19#2 {in_place} : (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op) -> (!transform.any_op, !transform.any_op, !transform.any_op, !transform.any_op)
# CHECK-NEXT:      %8 = transform.structured.match attributes {__xtc_id_relu_} in %new_loops_21#2 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      %9 = transform.get_parent_op %8 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %9 {
# CHECK-NEXT:        transform.apply_patterns.xtc.fold_unit_extent_dims_via_slices_for_vectorization
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      %10 = transform.structured.match interface{LinalgOp} in %9 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.foreach %10 : !transform.any_op {
# CHECK-NEXT:      ^bb0(%arg1: !transform.any_op):
# CHECK-NEXT:        transform.include @_vecto failures(suppress) (%arg1) : (!transform.any_op) -> ()
# CHECK-NEXT:      }
# CHECK-NEXT:      transform.annotate %new_loops_21#0 "./b" : !transform.any_op
# CHECK-NEXT:      transform.annotate %new_loops_21#1 "./h" : !transform.any_op
# CHECK-NEXT:      transform.annotate %new_loops_21#2 "./w" : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  // -----// IR Dump After transform //----- //
# CHECK-NEXT:  #map = affine_map<(d0, d1) -> (d1)>
# CHECK-NEXT:  #map1 = affine_map<(d0, d1) -> (d1, d0)>
# CHECK-NEXT:  #map2 = affine_map<(d0, d1) -> (d0)>
# CHECK-NEXT:  #map3 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
# CHECK-NEXT:  #map4 = affine_map<(d0, d1, d2, d3) -> (d3)>
# CHECK-NEXT:  #map5 = affine_map<(d0, d1, d2, d3) -> ()>
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @conv2d_mul_add_relu(%arg0: tensor<1x10x10x3xf32> {llvm.noalias}, %arg1: tensor<3x3x3x16xf32> {llvm.noalias}, %arg2: tensor<16xf32> {llvm.noalias}, %arg3: tensor<16xf32> {llvm.noalias}, %arg4: memref<1x8x8x16xf32> {llvm.noalias}) {
# CHECK-NEXT:      %0 = ub.poison : f32
# CHECK-NEXT:      %c3 = arith.constant 3 : index
# CHECK-NEXT:      %c16 = arith.constant 16 : index
# CHECK-NEXT:      %c8 = arith.constant 8 : index
# CHECK-NEXT:      %c1 = arith.constant 1 : index
# CHECK-NEXT:      %c0 = arith.constant 0 : index
# CHECK-NEXT:      %cst = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %1 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %2 = scf.for %arg5 = %c0 to %c1 step %c1 iter_args(%arg6 = %1) -> (tensor<1x8x8x16xf32>) {
# CHECK-NEXT:        %extracted_slice = tensor.extract_slice %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
# CHECK-NEXT:        %10 = scf.for %arg7 = %c0 to %c8 step %c1 iter_args(%arg8 = %extracted_slice) -> (tensor<1x8x8x16xf32>) {
# CHECK-NEXT:          %extracted_slice_0 = tensor.extract_slice %arg8[0, %arg7, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x1x8x16xf32>
# CHECK-NEXT:          %11 = scf.for %arg9 = %c0 to %c8 step %c1 iter_args(%arg10 = %extracted_slice_0) -> (tensor<1x1x8x16xf32>) {
# CHECK-NEXT:            %extracted_slice_2 = tensor.extract_slice %arg10[0, 0, %arg9, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x8x16xf32> to tensor<1x1x1x16xf32>
# CHECK-NEXT:            %12 = scf.for %arg11 = %c0 to %c16 step %c1 iter_args(%arg12 = %extracted_slice_2) -> (tensor<1x1x1x16xf32>) {
# CHECK-NEXT:              %extracted_slice_4 = tensor.extract_slice %arg12[0, 0, 0, %arg11] [1, 1, 1, 1] [1, 1, 1, 1] : tensor<1x1x1x16xf32> to tensor<1x1x1x1xf32>
# CHECK-NEXT:              %13 = linalg.fill {__xtc_id_conv_0_} ins(%cst : f32) outs(%extracted_slice_4 : tensor<1x1x1x1xf32>) -> tensor<1x1x1x1xf32>
# CHECK-NEXT:              %inserted_slice_5 = tensor.insert_slice %13 into %arg12[0, 0, 0, %arg11] [1, 1, 1, 1] [1, 1, 1, 1] : tensor<1x1x1x1xf32> into tensor<1x1x1x16xf32>
# CHECK-NEXT:              scf.yield %inserted_slice_5 : tensor<1x1x1x16xf32>
# CHECK-NEXT:            } {"./f"}
# CHECK-NEXT:            %inserted_slice_3 = tensor.insert_slice %12 into %arg10[0, 0, %arg9, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> into tensor<1x1x8x16xf32>
# CHECK-NEXT:            scf.yield %inserted_slice_3 : tensor<1x1x8x16xf32>
# CHECK-NEXT:          } {"./w"}
# CHECK-NEXT:          %inserted_slice_1 = tensor.insert_slice %11 into %arg8[0, %arg7, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x1x8x16xf32> into tensor<1x8x8x16xf32>
# CHECK-NEXT:          scf.yield %inserted_slice_1 : tensor<1x8x8x16xf32>
# CHECK-NEXT:        } {"./h"}
# CHECK-NEXT:        %inserted_slice = tensor.insert_slice %10 into %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> into tensor<1x8x8x16xf32>
# CHECK-NEXT:        scf.yield %inserted_slice : tensor<1x8x8x16xf32>
# CHECK-NEXT:      } {"./b"}
# CHECK-NEXT:      %3 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %4 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %5 = tensor.empty() : tensor<1x8x8x16xf32>
# CHECK-NEXT:      %6:4 = scf.for %arg5 = %c0 to %c1 step %c1 iter_args(%arg6 = %2, %arg7 = %3, %arg8 = %4, %arg9 = %5) -> (tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>) {
# CHECK-NEXT:        %extracted_slice = tensor.extract_slice %arg0[%arg5, 0, 0, 0] [1, 10, 10, 3] [1, 1, 1, 1] : tensor<1x10x10x3xf32> to tensor<1x10x10x3xf32>
# CHECK-NEXT:        %extracted_slice_0 = tensor.extract_slice %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
# CHECK-NEXT:        %extracted_slice_1 = tensor.extract_slice %arg2[0] [16] [1] : tensor<16xf32> to tensor<16xf32>
# CHECK-NEXT:        %extracted_slice_2 = tensor.extract_slice %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
# CHECK-NEXT:        %extracted_slice_3 = tensor.extract_slice %arg3[0] [16] [1] : tensor<16xf32> to tensor<16xf32>
# CHECK-NEXT:        %extracted_slice_4 = tensor.extract_slice %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
# CHECK-NEXT:        %extracted_slice_5 = tensor.extract_slice %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x8x8x16xf32>
# CHECK-NEXT:        %10:4 = scf.for %arg10 = %c0 to %c8 step %c1 iter_args(%arg11 = %extracted_slice_0, %arg12 = %extracted_slice_2, %arg13 = %extracted_slice_4, %arg14 = %extracted_slice_5) -> (tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>) {
# CHECK-NEXT:          %extracted_slice_6 = tensor.extract_slice %extracted_slice[0, %arg10, 0, 0] [1, 3, 10, 3] [1, 1, 1, 1] : tensor<1x10x10x3xf32> to tensor<1x3x10x3xf32>
# CHECK-NEXT:          %extracted_slice_7 = tensor.extract_slice %arg11[0, %arg10, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x1x8x16xf32>
# CHECK-NEXT:          %extracted_slice_8 = tensor.extract_slice %extracted_slice_1[0] [16] [1] : tensor<16xf32> to tensor<16xf32>
# CHECK-NEXT:          %extracted_slice_9 = tensor.extract_slice %arg11[0, %arg10, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x1x8x16xf32>
# CHECK-NEXT:          %extracted_slice_10 = tensor.extract_slice %extracted_slice_3[0] [16] [1] : tensor<16xf32> to tensor<16xf32>
# CHECK-NEXT:          %extracted_slice_11 = tensor.extract_slice %arg11[0, %arg10, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x1x8x16xf32>
# CHECK-NEXT:          %extracted_slice_12 = tensor.extract_slice %arg11[0, %arg10, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> to tensor<1x1x8x16xf32>
# CHECK-NEXT:          %14:4 = scf.for %arg15 = %c0 to %c8 step %c1 iter_args(%arg16 = %extracted_slice_7, %arg17 = %extracted_slice_9, %arg18 = %extracted_slice_11, %arg19 = %extracted_slice_12) -> (tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>) {
# CHECK-NEXT:            %extracted_slice_14 = tensor.extract_slice %extracted_slice_6[0, 0, %arg15, 0] [1, 3, 3, 3] [1, 1, 1, 1] : tensor<1x3x10x3xf32> to tensor<1x3x3x3xf32>
# CHECK-NEXT:            %extracted_slice_15 = tensor.extract_slice %arg16[0, 0, %arg15, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x8x16xf32> to tensor<1x1x1x16xf32>
# CHECK-NEXT:            %18 = scf.for %arg20 = %c0 to %c3 step %c1 iter_args(%arg21 = %extracted_slice_15) -> (tensor<1x1x1x16xf32>) {
# CHECK-NEXT:              %extracted_slice_30 = tensor.extract_slice %extracted_slice_14[0, %arg20, 0, 0] [1, 1, 3, 3] [1, 1, 1, 1] : tensor<1x3x3x3xf32> to tensor<1x1x3x3xf32>
# CHECK-NEXT:              %extracted_slice_31 = tensor.extract_slice %arg1[%arg20, 0, 0, 0] [1, 3, 3, 16] [1, 1, 1, 1] : tensor<3x3x3x16xf32> to tensor<1x3x3x16xf32>
# CHECK-NEXT:              %41 = scf.for %arg22 = %c0 to %c3 step %c1 iter_args(%arg23 = %arg21) -> (tensor<1x1x1x16xf32>) {
# CHECK-NEXT:                %extracted_slice_32 = tensor.extract_slice %extracted_slice_30[0, 0, %arg22, 0] [1, 1, 1, 3] [1, 1, 1, 1] : tensor<1x1x3x3xf32> to tensor<1x1x1x3xf32>
# CHECK-NEXT:                %extracted_slice_33 = tensor.extract_slice %extracted_slice_31[0, %arg22, 0, 0] [1, 1, 3, 16] [1, 1, 1, 1] : tensor<1x3x3x16xf32> to tensor<1x1x3x16xf32>
# CHECK-NEXT:                %42 = scf.for %arg24 = %c0 to %c3 step %c1 iter_args(%arg25 = %arg23) -> (tensor<1x1x1x16xf32>) {
# CHECK-NEXT:                  %extracted_slice_34 = tensor.extract_slice %extracted_slice_32[0, 0, 0, %arg24] [1, 1, 1, 1] [1, 1, 1, 1] : tensor<1x1x1x3xf32> to tensor<1x1x1x1xf32>
# CHECK-NEXT:                  %extracted_slice_35 = tensor.extract_slice %extracted_slice_33[0, 0, %arg24, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x3x16xf32> to tensor<1x1x1x16xf32>
# CHECK-NEXT:                  %extracted_slice_36 = tensor.extract_slice %extracted_slice_34[0, 0, 0, 0] [1, 1, 1, 1] [1, 1, 1, 1] : tensor<1x1x1x1xf32> to tensor<1xf32>
# CHECK-NEXT:                  %extracted_slice_37 = tensor.extract_slice %extracted_slice_35[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> to tensor<1x16xf32>
# CHECK-NEXT:                  %extracted_slice_38 = tensor.extract_slice %arg25[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> to tensor<16xf32>
# CHECK-NEXT:                  %43 = vector.transfer_read %extracted_slice_36[%c0], %0 {in_bounds = [true]} : tensor<1xf32>, vector<1xf32>
# CHECK-NEXT:                  %44 = vector.transfer_read %extracted_slice_37[%c0, %c0], %0 {in_bounds = [true, true]} : tensor<1x16xf32>, vector<1x16xf32>
# CHECK-NEXT:                  %45 = vector.transfer_read %extracted_slice_38[%c0], %0 {in_bounds = [true]} : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:                  %46 = vector.contract {indexing_maps = [#map, #map1, #map2], iterator_types = ["parallel", "reduction"], kind = #vector.kind<add>} %43, %44, %45 : vector<1xf32>, vector<1x16xf32> into vector<16xf32>
# CHECK-NEXT:                  %47 = vector.transfer_write %46, %extracted_slice_38[%c0] {in_bounds = [true]} : vector<16xf32>, tensor<16xf32>
# CHECK-NEXT:                  %inserted_slice_39 = tensor.insert_slice %47 into %arg25[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<16xf32> into tensor<1x1x1x16xf32>
# CHECK-NEXT:                  scf.yield %inserted_slice_39 : tensor<1x1x1x16xf32>
# CHECK-NEXT:                } {"./c"}
# CHECK-NEXT:                scf.yield %42 : tensor<1x1x1x16xf32>
# CHECK-NEXT:              } {"./s"}
# CHECK-NEXT:              scf.yield %41 : tensor<1x1x1x16xf32>
# CHECK-NEXT:            } {"./r"}
# CHECK-NEXT:            %extracted_slice_16 = tensor.extract_slice %18[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> to tensor<16xf32>
# CHECK-NEXT:            %extracted_slice_17 = tensor.extract_slice %18[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> to tensor<16xf32>
# CHECK-NEXT:            %c16_18 = arith.constant 16 : index
# CHECK-NEXT:            %c0_19 = arith.constant 0 : index
# CHECK-NEXT:            %19 = ub.poison : f32
# CHECK-NEXT:            %20 = vector.transfer_read %extracted_slice_16[%c0_19], %19 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %21 = ub.poison : f32
# CHECK-NEXT:            %22 = vector.transfer_read %extracted_slice_8[%c0_19], %21 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %23 = ub.poison : f32
# CHECK-NEXT:            %24 = vector.transfer_read %extracted_slice_17[%c0_19], %23 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %25 = arith.mulf %20, %22 fastmath<fast> : vector<16xf32>
# CHECK-NEXT:            %c0_20 = arith.constant 0 : index
# CHECK-NEXT:            %26 = vector.transfer_write %25, %extracted_slice_17[%c0_20] : vector<16xf32>, tensor<16xf32>
# CHECK-NEXT:            %c16_21 = arith.constant 16 : index
# CHECK-NEXT:            %c0_22 = arith.constant 0 : index
# CHECK-NEXT:            %27 = ub.poison : f32
# CHECK-NEXT:            %28 = vector.transfer_read %26[%c0_22], %27 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %29 = ub.poison : f32
# CHECK-NEXT:            %30 = vector.transfer_read %extracted_slice_10[%c0_22], %29 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %31 = ub.poison : f32
# CHECK-NEXT:            %32 = vector.transfer_read %26[%c0_22], %31 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %33 = arith.addf %28, %30 fastmath<fast> : vector<16xf32>
# CHECK-NEXT:            %c0_23 = arith.constant 0 : index
# CHECK-NEXT:            %34 = vector.transfer_write %33, %26[%c0_23] : vector<16xf32>, tensor<16xf32>
# CHECK-NEXT:            %c16_24 = arith.constant 16 : index
# CHECK-NEXT:            %c0_25 = arith.constant 0 : index
# CHECK-NEXT:            %35 = ub.poison : f32
# CHECK-NEXT:            %36 = vector.transfer_read %34[%c0_25], %35 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %37 = ub.poison : f32
# CHECK-NEXT:            %38 = vector.transfer_read %34[%c0_25], %37 : tensor<16xf32>, vector<16xf32>
# CHECK-NEXT:            %cst_26 = arith.constant dense<0.000000e+00> : vector<16xf32>
# CHECK-NEXT:            %39 = arith.maximumf %36, %cst_26 : vector<16xf32>
# CHECK-NEXT:            %c0_27 = arith.constant 0 : index
# CHECK-NEXT:            %40 = vector.transfer_write %39, %34[%c0_27] : vector<16xf32>, tensor<16xf32>
# CHECK-NEXT:            %inserted_slice_28 = tensor.insert_slice %40 into %18[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<16xf32> into tensor<1x1x1x16xf32>
# CHECK-NEXT:            %inserted_slice_29 = tensor.insert_slice %inserted_slice_28 into %arg16[0, 0, %arg15, 0] [1, 1, 1, 16] [1, 1, 1, 1] : tensor<1x1x1x16xf32> into tensor<1x1x8x16xf32>
# CHECK-NEXT:            scf.yield %inserted_slice_29, %arg17, %arg18, %arg19 : tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>, tensor<1x1x8x16xf32>
# CHECK-NEXT:          } {"./w"}
# CHECK-NEXT:          %15 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%14#0, %extracted_slice_8 : tensor<1x1x8x16xf32>, tensor<16xf32>) outs(%extracted_slice_9 : tensor<1x1x8x16xf32>) attrs =  {__xtc_id_mul_} {
# CHECK-NEXT:          ^bb0(%in: f32, %in_14: f32, %out: f32):
# CHECK-NEXT:            %18 = arith.mulf %in, %in_14 fastmath<fast> : f32
# CHECK-NEXT:            linalg.yield %18 : f32
# CHECK-NEXT:          } -> tensor<1x1x8x16xf32>
# CHECK-NEXT:          %16 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%14#0, %extracted_slice_10 : tensor<1x1x8x16xf32>, tensor<16xf32>) outs(%extracted_slice_11 : tensor<1x1x8x16xf32>) attrs =  {__xtc_id_add_} {
# CHECK-NEXT:          ^bb0(%in: f32, %in_14: f32, %out: f32):
# CHECK-NEXT:            %18 = arith.addf %in, %in_14 fastmath<fast> : f32
# CHECK-NEXT:            linalg.yield %18 : f32
# CHECK-NEXT:          } -> tensor<1x1x8x16xf32>
# CHECK-NEXT:          %17 = linalg.generic {indexing_maps = [#map3, #map5, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%14#0, %cst : tensor<1x1x8x16xf32>, f32) outs(%extracted_slice_12 : tensor<1x1x8x16xf32>) attrs =  {__xtc_id_relu_} {
# CHECK-NEXT:          ^bb0(%in: f32, %in_14: f32, %out: f32):
# CHECK-NEXT:            %18 = arith.maximumf %in, %in_14 : f32
# CHECK-NEXT:            linalg.yield %18 : f32
# CHECK-NEXT:          } -> tensor<1x1x8x16xf32>
# CHECK-NEXT:          %inserted_slice_13 = tensor.insert_slice %14#0 into %arg11[0, %arg10, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : tensor<1x1x8x16xf32> into tensor<1x8x8x16xf32>
# CHECK-NEXT:          scf.yield %inserted_slice_13, %arg12, %arg13, %arg14 : tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>
# CHECK-NEXT:        } {"./h"}
# CHECK-NEXT:        %11 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10#0, %extracted_slice_1 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%extracted_slice_2 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_mul_} {
# CHECK-NEXT:        ^bb0(%in: f32, %in_6: f32, %out: f32):
# CHECK-NEXT:          %14 = arith.mulf %in, %in_6 fastmath<fast> : f32
# CHECK-NEXT:          linalg.yield %14 : f32
# CHECK-NEXT:        } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:        %12 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10#0, %extracted_slice_3 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%extracted_slice_4 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_add_} {
# CHECK-NEXT:        ^bb0(%in: f32, %in_6: f32, %out: f32):
# CHECK-NEXT:          %14 = arith.addf %in, %in_6 fastmath<fast> : f32
# CHECK-NEXT:          linalg.yield %14 : f32
# CHECK-NEXT:        } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:        %13 = linalg.generic {indexing_maps = [#map3, #map5, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%10#0, %cst : tensor<1x8x8x16xf32>, f32) outs(%extracted_slice_5 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_relu_} {
# CHECK-NEXT:        ^bb0(%in: f32, %in_6: f32, %out: f32):
# CHECK-NEXT:          %14 = arith.maximumf %in, %in_6 : f32
# CHECK-NEXT:          linalg.yield %14 : f32
# CHECK-NEXT:        } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:        %inserted_slice = tensor.insert_slice %10#0 into %arg6[%arg5, 0, 0, 0] [1, 8, 8, 16] [1, 1, 1, 1] : tensor<1x8x8x16xf32> into tensor<1x8x8x16xf32>
# CHECK-NEXT:        scf.yield %inserted_slice, %arg7, %arg8, %arg9 : tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>, tensor<1x8x8x16xf32>
# CHECK-NEXT:      } {"./b"}
# CHECK-NEXT:      %7 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6#0, %arg2 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%3 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_mul_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
# CHECK-NEXT:        %10 = arith.mulf %in, %in_0 fastmath<fast> : f32
# CHECK-NEXT:        linalg.yield %10 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %8 = linalg.generic {indexing_maps = [#map3, #map4, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6#0, %arg3 : tensor<1x8x8x16xf32>, tensor<16xf32>) outs(%4 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_add_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
# CHECK-NEXT:        %10 = arith.addf %in, %in_0 fastmath<fast> : f32
# CHECK-NEXT:        linalg.yield %10 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      %9 = linalg.generic {indexing_maps = [#map3, #map5, #map3], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%6#0, %cst : tensor<1x8x8x16xf32>, f32) outs(%5 : tensor<1x8x8x16xf32>) attrs =  {__xtc_id_relu_} {
# CHECK-NEXT:      ^bb0(%in: f32, %in_0: f32, %out: f32):
# CHECK-NEXT:        %10 = arith.maximumf %in, %in_0 : f32
# CHECK-NEXT:        linalg.yield %10 : f32
# CHECK-NEXT:      } -> tensor<1x8x8x16xf32>
# CHECK-NEXT:      bufferization.materialize_in_destination %6#0 in restrict writable %arg4 : (tensor<1x8x8x16xf32>, memref<1x8x8x16xf32>) -> ()
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @_vecto(%arg0: !transform.any_op {transform.consumed}) {
# CHECK-NEXT:      transform.structured.vectorize %arg0 : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:    transform.named_sequence @_post_bufferize(%arg0: !transform.any_op {transform.readonly}) {
# CHECK-NEXT:      %0 = transform.structured.match attributes {sym_name = "conv2d_mul_add_relu"} in %arg0 : (!transform.any_op) -> !transform.any_op
# CHECK-NEXT:      transform.apply_patterns to %0 {
# CHECK-NEXT:        transform.apply_patterns.vector.lower_outerproduct
# CHECK-NEXT:        transform.apply_patterns.vector.lower_contraction
# CHECK-NEXT:      } : !transform.any_op
# CHECK-NEXT:      transform.yield 
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  // -----// IR Dump After Tensor Lowering //----- //
# CHECK-NEXT:  module attributes {transform.with_named_sequence} {
# CHECK-NEXT:    func.func @conv2d_mul_add_relu(%arg0: memref<1x10x10x3xf32> {llvm.noalias}, %arg1: memref<3x3x3x16xf32> {llvm.noalias}, %arg2: memref<16xf32> {llvm.noalias}, %arg3: memref<16xf32> {llvm.noalias}, %arg4: memref<1x8x8x16xf32> {llvm.noalias}) {
# CHECK-NEXT:      %cst = arith.constant dense<0.000000e+00> : vector<16xf32>
# CHECK-NEXT:      %0 = ub.poison : f32
# CHECK-NEXT:      %c3 = arith.constant 3 : index
# CHECK-NEXT:      %c16 = arith.constant 16 : index
# CHECK-NEXT:      %c8 = arith.constant 8 : index
# CHECK-NEXT:      %c1 = arith.constant 1 : index
# CHECK-NEXT:      %c0 = arith.constant 0 : index
# CHECK-NEXT:      %cst_0 = arith.constant 0.000000e+00 : f32
# CHECK-NEXT:      %1 = scf.for %arg5 = %c0 to %c8 step %c1 iter_args(%arg6 = %arg4) -> (memref<1x8x8x16xf32>) {
# CHECK-NEXT:        %subview = memref.subview %arg6[0, %arg5, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : memref<1x8x8x16xf32> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        %3 = scf.for %arg7 = %c0 to %c8 step %c1 iter_args(%arg8 = %subview) -> (memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:          %subview_2 = memref.subview %arg8[0, 0, %arg7, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          %4 = scf.for %arg9 = %c0 to %c16 step %c1 iter_args(%arg10 = %subview_2) -> (memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:            %subview_4 = memref.subview %arg10[0, 0, 0, %arg9] [1, 1, 1, 1] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x1xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:            linalg.fill {__xtc_id_conv_0_} ins(%cst_0 : f32) outs(%subview_4 : memref<1x1x1x1xf32, strided<[1024, 128, 16, 1], offset: ?>>)
# CHECK-NEXT:            %subview_5 = memref.subview %arg10[0, 0, 0, %arg9] [1, 1, 1, 1] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x1xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:            memref.copy %subview_4, %subview_5 : memref<1x1x1x1xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x1xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:            scf.yield %arg10 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          } {"./f"}
# CHECK-NEXT:          %subview_3 = memref.subview %arg8[0, 0, %arg7, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          memref.copy %4, %subview_3 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          scf.yield %arg8 : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        } {"./w"}
# CHECK-NEXT:        %subview_1 = memref.subview %arg6[0, %arg5, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : memref<1x8x8x16xf32> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        memref.copy %3, %subview_1 : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        scf.yield %arg6 : memref<1x8x8x16xf32>
# CHECK-NEXT:      } {"./h"}
# CHECK-NEXT:      %2 = scf.for %arg5 = %c0 to %c8 step %c1 iter_args(%arg6 = %1) -> (memref<1x8x8x16xf32>) {
# CHECK-NEXT:        %subview = memref.subview %arg0[0, %arg5, 0, 0] [1, 3, 10, 3] [1, 1, 1, 1] : memref<1x10x10x3xf32> to memref<1x3x10x3xf32, strided<[300, 30, 3, 1], offset: ?>>
# CHECK-NEXT:        %subview_1 = memref.subview %arg6[0, %arg5, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : memref<1x8x8x16xf32> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        %3 = scf.for %arg7 = %c0 to %c8 step %c1 iter_args(%arg8 = %subview_1) -> (memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:          %subview_3 = memref.subview %subview[0, 0, %arg7, 0] [1, 3, 3, 3] [1, 1, 1, 1] : memref<1x3x10x3xf32, strided<[300, 30, 3, 1], offset: ?>> to memref<1x3x3x3xf32, strided<[300, 30, 3, 1], offset: ?>>
# CHECK-NEXT:          %subview_4 = memref.subview %arg8[0, 0, %arg7, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          %4 = scf.for %arg9 = %c0 to %c3 step %c1 iter_args(%arg10 = %subview_4) -> (memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:            %subview_8 = memref.subview %subview_3[0, %arg9, 0, 0] [1, 1, 3, 3] [1, 1, 1, 1] : memref<1x3x3x3xf32, strided<[300, 30, 3, 1], offset: ?>> to memref<1x1x3x3xf32, strided<[300, 30, 3, 1], offset: ?>>
# CHECK-NEXT:            %subview_9 = memref.subview %arg1[%arg9, 0, 0, 0] [1, 3, 3, 16] [1, 1, 1, 1] : memref<3x3x3x16xf32> to memref<1x3x3x16xf32, strided<[144, 48, 16, 1], offset: ?>>
# CHECK-NEXT:            %11 = scf.for %arg11 = %c0 to %c3 step %c1 iter_args(%arg12 = %arg10) -> (memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:              %subview_10 = memref.subview %subview_8[0, 0, %arg11, 0] [1, 1, 1, 3] [1, 1, 1, 1] : memref<1x1x3x3xf32, strided<[300, 30, 3, 1], offset: ?>> to memref<1x1x1x3xf32, strided<[300, 30, 3, 1], offset: ?>>
# CHECK-NEXT:              %subview_11 = memref.subview %subview_9[0, %arg11, 0, 0] [1, 1, 3, 16] [1, 1, 1, 1] : memref<1x3x3x16xf32, strided<[144, 48, 16, 1], offset: ?>> to memref<1x1x3x16xf32, strided<[144, 48, 16, 1], offset: ?>>
# CHECK-NEXT:              %12 = scf.for %arg13 = %c0 to %c3 step %c1 iter_args(%arg14 = %arg12) -> (memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>) {
# CHECK-NEXT:                %subview_12 = memref.subview %subview_10[0, 0, 0, %arg13] [1, 1, 1, 1] [1, 1, 1, 1] : memref<1x1x1x3xf32, strided<[300, 30, 3, 1], offset: ?>> to memref<1x1x1x1xf32, strided<[300, 30, 3, 1], offset: ?>>
# CHECK-NEXT:                %subview_13 = memref.subview %subview_11[0, 0, %arg13, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x3x16xf32, strided<[144, 48, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[144, 48, 16, 1], offset: ?>>
# CHECK-NEXT:                %subview_14 = memref.subview %subview_12[0, 0, 0, 0] [1, 1, 1, 1] [1, 1, 1, 1] : memref<1x1x1x1xf32, strided<[300, 30, 3, 1], offset: ?>> to memref<1xf32, strided<[300], offset: ?>>
# CHECK-NEXT:                %subview_15 = memref.subview %subview_13[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[144, 48, 16, 1], offset: ?>> to memref<1x16xf32, strided<[144, 1], offset: ?>>
# CHECK-NEXT:                %subview_16 = memref.subview %arg14[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:                %13 = vector.transfer_read %subview_14[%c0], %0 {in_bounds = [true]} : memref<1xf32, strided<[300], offset: ?>>, vector<1xf32>
# CHECK-NEXT:                %14 = vector.transfer_read %subview_15[%c0, %c0], %0 {in_bounds = [true, true]} : memref<1x16xf32, strided<[144, 1], offset: ?>>, vector<1x16xf32>
# CHECK-NEXT:                %15 = vector.transfer_read %subview_16[%c0], %0 {in_bounds = [true]} : memref<16xf32, strided<[1], offset: ?>>, vector<16xf32>
# CHECK-NEXT:                %16 = vector.extract %14[0] : vector<16xf32> from vector<1x16xf32>
# CHECK-NEXT:                %17 = vector.extract %13[0] : f32 from vector<1xf32>
# CHECK-NEXT:                %18 = vector.broadcast %17 : f32 to vector<16xf32>
# CHECK-NEXT:                %19 = vector.fma %16, %18, %15 : vector<16xf32>
# CHECK-NEXT:                vector.transfer_write %19, %subview_16[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:                %subview_17 = memref.subview %arg14[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:                memref.copy %subview_16, %subview_17 : memref<16xf32, strided<[1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:                scf.yield %arg14 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:              } {"./c"}
# CHECK-NEXT:              scf.yield %12 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:            } {"./s"}
# CHECK-NEXT:            scf.yield %11 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          } {"./r"}
# CHECK-NEXT:          %subview_5 = memref.subview %4[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:          %5 = vector.transfer_read %subview_5[%c0], %0 {in_bounds = [true]} : memref<16xf32, strided<[1], offset: ?>>, vector<16xf32>
# CHECK-NEXT:          %6 = vector.transfer_read %arg2[%c0], %0 {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
# CHECK-NEXT:          %7 = arith.mulf %5, %6 fastmath<fast> : vector<16xf32>
# CHECK-NEXT:          %8 = vector.transfer_read %arg3[%c0], %0 {in_bounds = [true]} : memref<16xf32>, vector<16xf32>
# CHECK-NEXT:          %9 = arith.addf %7, %8 fastmath<fast> : vector<16xf32>
# CHECK-NEXT:          %10 = arith.maximumf %9, %cst : vector<16xf32>
# CHECK-NEXT:          vector.transfer_write %10, %subview_5[%c0] {in_bounds = [true]} : vector<16xf32>, memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:          %subview_6 = memref.subview %4[0, 0, 0, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:          memref.copy %subview_5, %subview_6 : memref<16xf32, strided<[1], offset: ?>> to memref<16xf32, strided<[1], offset: ?>>
# CHECK-NEXT:          %subview_7 = memref.subview %arg8[0, 0, %arg7, 0] [1, 1, 1, 16] [1, 1, 1, 1] : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          memref.copy %4, %subview_7 : memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x1x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:          scf.yield %arg8 : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        } {"./w"}
# CHECK-NEXT:        %subview_2 = memref.subview %arg6[0, %arg5, 0, 0] [1, 1, 8, 16] [1, 1, 1, 1] : memref<1x8x8x16xf32> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        memref.copy %3, %subview_2 : memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>> to memref<1x1x8x16xf32, strided<[1024, 128, 16, 1], offset: ?>>
# CHECK-NEXT:        scf.yield %arg6 : memref<1x8x8x16xf32>
# CHECK-NEXT:      } {"./h"}
# CHECK-NEXT:      memref.copy %2, %arg4 : memref<1x8x8x16xf32> to memref<1x8x8x16xf32>
# CHECK-NEXT:      return
# CHECK-NEXT:    }
# CHECK-NEXT:  }
# CHECK-NEXT:  
# CHECK-NEXT:  graph:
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
# CHECK-NEXT:  CODE: 0
