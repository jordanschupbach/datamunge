/** @file cuda_half_matmul.h
 *  @brief CUDA matrix products with IEEE binary16 operands and outputs. C++: cuda_half_matmul.hpp.
 */
#ifndef DATAMUNGE_NN_CUDA_HALF_MATMUL_H
#define DATAMUNGE_NN_CUDA_HALF_MATMUL_H

#include <datamunge/base/view.h>
#include <datamunge/compute/context.h>

DATAMUNGE_C_BEGIN

/** @brief Retained CUDA context and compiled binary16 conversion and product kernels.
 *  Calls can share a live handle with independent destinations.
 *  @see datamunge_nn_CudaHalfMatmul_create() */
typedef struct datamunge_nn_CudaHalfMatmul datamunge_nn_CudaHalfMatmul;

/** @brief Compile both CUDA programs and create an owning handle.
 *  @param context CUDA context, retained on success.
 *  @param out Receives the new handle on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an absent or non-CUDA context or output
 * pointer, or an allocation or CUDA error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CudaHalfMatmul *product = NULL;
 *  const datamunge_status status = datamunge_nn_CudaHalfMatmul_create(cuda, &product);
 *  if (status == DATAMUNGE_OK) datamunge_nn_CudaHalfMatmul_free(product);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_CudaHalfMatmul_create(
    datamunge_compute_Context*    context,
    datamunge_nn_CudaHalfMatmul** out);

/** @brief Release the programs and context reference held by a handle.
 *  @param product Owned handle or NULL. Wait for all calls using it before releasing it.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CudaHalfMatmul_free(product);
 *  @endcode */
DATAMUNGE_C_API void datamunge_nn_CudaHalfMatmul_free(datamunge_nn_CudaHalfMatmul* product);

/** @brief Validate the input dimensions and compute the result shape.
 *  @param a_rows Physical rows of the first matrix.
 *  @param a_cols Physical columns of the first matrix.
 *  @param b_rows Rows of the second matrix.
 *  @param b_cols Columns of the second matrix.
 *  @param transpose_a Nonzero to transpose the first matrix.
 *  @param rows Receives the result row count on success.
 *  @param cols Receives the result column count on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Inputs and output must be nonempty
 *          and contain at most UINT32_MAX elements each.
 *  @par Example
 *  @code{.c}
 *  size_t rows, cols;
 *  datamunge_nn_cuda_half_matmul_shape(3, 2, 3, 4, 1, &rows, &cols);
 *  // rows == 2, cols == 4
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_cuda_half_matmul_shape(
    size_t  a_rows,
    size_t  a_cols,
    size_t  b_rows,
    size_t  b_cols,
    int     transpose_a,
    size_t* rows,
    size_t* cols);

/** @brief Multiply two packed host Float32 matrices using IEEE binary16 CUDA operands.
 *
 *  The GPU rounds inputs to binary16, accumulates in Float32 with fused
 *  multiply-add, then rounds to binary16 and widens the result for host output.
 *  @param product Borrowed live CUDA handle.
 *  @param a Packed row-major first operand, before any transpose.
 *  @param b Packed row-major second operand.
 *  @param transpose_a Nonzero to transpose @p a.
 *  @param out Packed row-major host destination of the resolved shape. A download error may leave
 * partial output.
 *  @return DATAMUNGE_OK or an argument, allocation, or CUDA error.
 *  @par Example
 *  @code{.c}
 *  const float values[] = {1, 2};
 *  float result;
 *  datamunge_nn_CudaHalfMatmul_multiply(product,
 *      datamunge_cmat_f32_of(values, 1, 2), datamunge_cmat_f32_of(values, 2, 1), 0,
 *      datamunge_mat_f32_of(&result, 1, 1));
 *  // result == 5
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_CudaHalfMatmul_multiply(
    const datamunge_nn_CudaHalfMatmul* product,
    datamunge_cmat_f32                 a,
    datamunge_cmat_f32                 b,
    int                                transpose_a,
    datamunge_mat_f32                  out);

DATAMUNGE_C_END
#endif
