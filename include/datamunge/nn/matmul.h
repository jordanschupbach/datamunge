/** @file matmul.h
 *  @brief Broadcast matrix multiplication on packed host or device buffers.
 *  C++: ops.hpp. */
#ifndef DATAMUNGE_NN_MATMUL_H
#define DATAMUNGE_NN_MATMUL_H

#include <datamunge/compute/context.h>
#include <datamunge/nn/dtype.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Validated execution plan borrowing the input and output batch shapes.
 *  Initialize with datamunge_nn_matmul_plan() and keep all shape arrays alive and
 *  unmodified while using the plan.
 *  @see datamunge_nn_matmul_plan() */
typedef struct datamunge_nn_MatmulPlan {
  const int64_t* left_batch;    /**< Stored left batch dimensions. */
  const int64_t* right_batch;   /**< Stored right batch dimensions. */
  const int64_t* batch;         /**< Broadcast batch dimensions from the output shape. */
  size_t left_rank, right_rank, rank; /**< Batch ranks, excluding the two matrix axes. */
  int64_t left_count, right_count, count; /**< Number of matrices in each batch. */
  int64_t rows, columns, inner;  /**< Dimensions of the matrix product. */
  int64_t left_columns, right_columns; /**< Row strides of the stored matrices. */
  int64_t left_elements, right_elements, output_elements; /**< Elements per stored matrix. */
  bool transpose_left, transpose_right; /**< How to interpret the stored matrices. */
  bool matching_left, matching_right;   /**< Whether a batch already matches the output batch. */
} datamunge_nn_MatmulPlan;

/** @brief Validate the two matrix shapes and compute broadcast output geometry.
 *  @param left Shape of the stored left operand.
 *  @param left_rank Number of dimensions in left, at least two.
 *  @param right Shape of the stored right operand.
 *  @param right_rank Number of dimensions in right, at least two.
 *  @param transpose_left Whether to interpret the left matrices as transposed.
 *  @param transpose_right Whether to interpret the right matrices as transposed.
 *  @param shape Receives max(left_rank, right_rank) dimensions. Disjoint from the input arrays.
 *  @param plan Receives the validated plan on success.
 *  @return DATAMUNGE_OK or an argument or extent error.
 *  @par Example
 *  @code
 *  int64_t a_shape[] = {2, 3}, b_shape[] = {3, 4}, shape[2];
 *  datamunge_nn_MatmulPlan plan;
 *  datamunge_nn_matmul_plan(a_shape, 2, b_shape, 2, false, false, shape, &plan);
 *  // shape is {2, 4}.
 *  @endcode
 *  @see datamunge_nn_matmul_packed(), datamunge_nn_matmul_device() */
DATAMUNGE_C_API datamunge_status datamunge_nn_matmul_plan(
    const int64_t* left, size_t left_rank, const int64_t* right, size_t right_rank,
    bool transpose_left, bool transpose_right, int64_t* shape, datamunge_nn_MatmulPlan* plan);

/** @brief Multiply packed row-major host matrices using a prepared broadcast plan.
 *  Int32 and Int64 retain the low bits of each dot product in the output dtype.
 *  An empty inner axis produces zeros.
 *  @param plan Validated geometry from datamunge_nn_matmul_plan().
 *  @param dtype Shared Float32, Float64, Int32 or Int64 representation.
 *  @param left Aligned packed left operand.
 *  @param right Aligned packed right operand.
 *  @param output Aligned packed output disjoint from both input arrays.
 *  @return DATAMUNGE_OK or an argument, extent, allocation or execution error.
 *  @par Example
 *  @code
 *  int64_t a_shape[] = {1, 2}, b_shape[] = {2, 1}, shape[2];
 *  datamunge_nn_MatmulPlan plan;
 *  float a[] = {1, 2}, b[] = {3, 4}, c;
 *  datamunge_nn_matmul_plan(a_shape, 2, b_shape, 2, false, false, shape, &plan);
 *  datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_FLOAT32, a, b, &c);
 *  // c is 11.
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_matmul_packed(
    const datamunge_nn_MatmulPlan* plan, int dtype, const void* left, const void* right, void* output);

/** @brief Multiply packed device matrices using a prepared broadcast plan.
 *  Each buffer starts at its first logical element. Buffers must belong to context.
 *  @param plan Validated geometry from datamunge_nn_matmul_plan().
 *  @param dtype Shared Float32 or Float64 representation.
 *  @param context Borrowed compute context with a native GEMM implementation.
 *  @param left Borrowed packed left operand buffer.
 *  @param right Borrowed packed right operand buffer.
 *  @param output Borrowed packed output buffer, disjoint from both operands.
 *  @return DATAMUNGE_OK or an argument, extent, buffer or backend error.
 *  @see datamunge_nn_matmul_packed() for a host example. */
DATAMUNGE_C_API datamunge_status datamunge_nn_matmul_device(
    const datamunge_nn_MatmulPlan* plan, int dtype, datamunge_compute_Context* context,
    datamunge_compute_Buffer left, datamunge_compute_Buffer right, datamunge_compute_Buffer output);

DATAMUNGE_C_END
#endif
