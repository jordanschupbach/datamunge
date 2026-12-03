/** @file dense_matrix.h
 *  @brief Dense matrix kernels on strided views: arithmetic, products, transpose, norms, trace.
 *
 *  The kernels work on any datamunge_mat_* / datamunge_cmat_* view (row- or column-major,
 *  sub-blocks, transposes), never allocate, and use the same loop orders as the C++
 *  datamunge::linalg::DenseMatrix (an i-k-j product, row-major sums), so both give identical
 *  results. Each kernel exists for every element type suffix:
 *
 *  | Suffix | Type        | Norms |
 *  |--------|-------------|-------|
 *  | f64    | double      | yes   |
 *  | f32    | float       | yes   |
 *  | ld     | long double | yes   |
 *  | i64    | int64_t     | no    |
 *  | i32    | int32_t     | no    |
 *  | sz     | size_t      | no    |
 *  | u8     | uint8_t     | no    |
 *
 *  Integer arithmetic wraps as in C (operands promote, results convert back to the element
 *  type), matching the C++ template.
 *
 *  Aliasing: the elementwise kernels (add, sub, neg, scale) accept an output that is exactly
 *  one of their inputs (in-place update). matmul, matvec and transpose require an output that
 *  does not overlap their inputs.
 *
 *  C++: datamunge/linalg/dense_matrix.hpp (DenseMatrix<T> calls these for the types above).
 */
#ifndef DATAMUNGE_LINALG_DENSE_MATRIX_H
#define DATAMUNGE_LINALG_DENSE_MATRIX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/* clang-format off */
/** @brief Declares the dense kernels for element type T with view suffix S.
 *
 *  - `datamunge_linalg_dense_add_S(a, b, out)`: out = a + b (shapes must match).
 *  - `datamunge_linalg_dense_sub_S(a, b, out)`: out = a - b.
 *  - `datamunge_linalg_dense_neg_S(a, out)`: out = -a.
 *  - `datamunge_linalg_dense_scale_S(a, s, out)`: out = a * s.
 *  - `datamunge_linalg_dense_matmul_S(a, b, out)`: out = a b (a.cols == b.rows, out is
 *    a.rows x b.cols); out is overwritten.
 *  - `datamunge_linalg_dense_matvec_S(a, x, y)`: y = a x (x has a.cols elements, y a.rows).
 *  - `datamunge_linalg_dense_transpose_S(a, out)`: out = a^T (out is a.cols x a.rows).
 *  - `datamunge_linalg_dense_set_identity_S(out)`: out = I (out must be square).
 *  - `datamunge_linalg_dense_trace_S(a, &t)`: t = sum of the diagonal (a must be square).
 *
 *  Each returns DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT on a shape mismatch. */
#define DATAMUNGE_LINALG_DECLARE_DENSE(T, S)                                                                 \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_add_##S(datamunge_cmat_##S a, datamunge_cmat_##S b, \
                                                                  datamunge_mat_##S out);                     \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_sub_##S(datamunge_cmat_##S a, datamunge_cmat_##S b, \
                                                                  datamunge_mat_##S out);                     \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_neg_##S(datamunge_cmat_##S a, datamunge_mat_##S out); \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_scale_##S(datamunge_cmat_##S a, T s,              \
                                                                    datamunge_mat_##S out);                   \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_matmul_##S(datamunge_cmat_##S a, datamunge_cmat_##S b, \
                                                                     datamunge_mat_##S out);                  \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_matvec_##S(datamunge_cmat_##S a, datamunge_cvec_##S x, \
                                                                     datamunge_vec_##S y);                    \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_transpose_##S(datamunge_cmat_##S a,               \
                                                                        datamunge_mat_##S out);               \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_set_identity_##S(datamunge_mat_##S out);          \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_dense_trace_##S(datamunge_cmat_##S a, T* trace);

/** @brief Declares the norms for floating element type T with view suffix S.
 *
 *  - `datamunge_linalg_dense_norm_frobenius_S(a)`: sqrt of the sum of squares (row-major order).
 *  - `datamunge_linalg_dense_norm_1_S(a)`: largest column sum of absolute values.
 *  - `datamunge_linalg_dense_norm_inf_S(a)`: largest row sum of absolute values.
 *  - `datamunge_linalg_dense_norm_max_S(a)`: largest absolute element.
 *
 *  Each returns 0 for an empty matrix. */
#define DATAMUNGE_LINALG_DECLARE_DENSE_NORMS(T, S)                                          \
  DATAMUNGE_C_API T datamunge_linalg_dense_norm_frobenius_##S(datamunge_cmat_##S a);        \
  DATAMUNGE_C_API T datamunge_linalg_dense_norm_1_##S(datamunge_cmat_##S a);                \
  DATAMUNGE_C_API T datamunge_linalg_dense_norm_inf_##S(datamunge_cmat_##S a);              \
  DATAMUNGE_C_API T datamunge_linalg_dense_norm_max_##S(datamunge_cmat_##S a);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_DENSE(double, f64)
DATAMUNGE_LINALG_DECLARE_DENSE(float, f32)
DATAMUNGE_LINALG_DECLARE_DENSE(long double, ld)
DATAMUNGE_LINALG_DECLARE_DENSE(int64_t, i64)
DATAMUNGE_LINALG_DECLARE_DENSE(int32_t, i32)
DATAMUNGE_LINALG_DECLARE_DENSE(size_t, sz)
DATAMUNGE_LINALG_DECLARE_DENSE(uint8_t, u8)
DATAMUNGE_LINALG_DECLARE_DENSE_NORMS(double, f64)
DATAMUNGE_LINALG_DECLARE_DENSE_NORMS(float, f32)
DATAMUNGE_LINALG_DECLARE_DENSE_NORMS(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_DENSE_MATRIX_H */
