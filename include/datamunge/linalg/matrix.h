/** @file matrix.h
 *  @brief Kernels behind the dm::Mat / dm::SpMat facade: CSR validation and lookup, dense <-> CSR
 *         conversion, transposed products of dense and CSR operands, canonical solves and real
 *         matrix powers.
 *
 *  Literal ports of src/datamunge/linalg/matrix.cpp (identical results), for the suffixes f64,
 *  f32 and ld. CSR operands are datamunge_linalg_SparseCSR_S views (sparse.h). A flag `ta` / `tb`
 *  multiplies by the transpose of that operand without materializing it (except for a CSR x CSR
 *  product, whose operands the caller transposes with SparseCSR_transpose_S). Dense outputs are
 *  caller-provided views of the product shape; they are overwritten.
 *
 *  - `datamunge_linalg_csr_validate(...)`: checks offsets, column bounds and strictly increasing
 *    columns (DATAMUNGE_INVALID_ARGUMENT with the C++ "SpMat: ..." messages).
 *  - `datamunge_linalg_csr_find(row_ptr, col_idx, row, col, &offset)`: lower_bound of col in the
 *    row; returns nonzero when the entry is stored.
 *  - `csr_coefficient_S`, `SparseCSR_to_dense_S`, `dense_to_csr_count_S` / `dense_to_csr_S`,
 *    `SparseCSR_transpose_S`.
 *  - `matrix_multiply_dense_S(a, ta, b, tb, out)`, `matrix_multiply_sparse_dense_S`,
 *    `matrix_multiply_dense_sparse_S`, `SparseCSR_multiply_S(a, b, row_ptr, &col_idx, &values,
 *    &nnz)` (allocates col_idx and values with datamunge_alloc; zero sums are dropped).
 *  - `matrix_solve_system_S(a, b, x)`: LU for square a, Householder QR for tall a.
 *  - `matrix_integer_power_S(a, magnitude, negative, out)`: binary powering of a (or of a^-1).
 *  - `matrix_real_power_S(a, exponent, out)`: real principal power (Denman-Beavers square roots
 *    and a binomial Taylor series); DATAMUNGE_DOMAIN_ERROR, DATAMUNGE_OVERFLOW and
 *    DATAMUNGE_RUNTIME_ERROR as in C++.
 *
 *  C++: datamunge/linalg/matrix.hpp (BasicMat, Mat, SpMat).
 */
#ifndef DATAMUNGE_LINALG_MATRIX_H
#define DATAMUNGE_LINALG_MATRIX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/sparse.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Validates CSR storage (an all-empty 0 x 0 matrix is valid).
 *  @param rows Row count.  @param cols Column count.
 *  @param row_ptr Row offsets.  @param row_ptr_size Their count (rows + 1 expected).
 *  @param col_idx Column indices.  @param col_idx_size Their count.
 *  @param nnz Number of values.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_csr_validate(size_t rows, size_t cols, const size_t* row_ptr,
                                                               size_t row_ptr_size, const size_t* col_idx,
                                                               size_t col_idx_size, size_t nnz);

/** @brief Finds (row, col) in valid CSR storage.
 *  @param row_ptr Row offsets.  @param col_idx Sorted column indices.
 *  @param row Row.  @param col Column.
 *  @param offset Receives the lower_bound position of col within the row.
 *  @return Nonzero when the entry is stored at *offset. */
DATAMUNGE_C_API int datamunge_linalg_csr_find(const size_t* row_ptr, const size_t* col_idx, size_t row, size_t col,
                                              size_t* offset);

/* clang-format off */
/** @brief Declares the Mat kernels for floating type T with suffix S (see the file comment). */
#define DATAMUNGE_LINALG_DECLARE_MATRIX(T, S)                                                                     \
  DATAMUNGE_C_API T datamunge_linalg_csr_coefficient_##S(datamunge_linalg_SparseCSR_##S a, size_t row, size_t col); \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SparseCSR_to_dense_##S(datamunge_linalg_SparseCSR_##S a,        \
                                                                           datamunge_mat_##S out);                   \
  DATAMUNGE_C_API size_t datamunge_linalg_dense_to_csr_count_##S(datamunge_cmat_##S a);                             \
  DATAMUNGE_C_API void datamunge_linalg_dense_to_csr_##S(datamunge_cmat_##S a, size_t* row_ptr, size_t* col_idx,    \
                                                         T* values);                                                \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SparseCSR_transpose_##S(datamunge_linalg_SparseCSR_##S a,       \
                                                                            size_t* row_ptr, size_t* col_idx,       \
                                                                            T* values);                             \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_multiply_dense_##S(                                      \
      datamunge_cmat_##S a, int ta, datamunge_cmat_##S b, int tb, datamunge_mat_##S out);                           \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_multiply_sparse_dense_##S(                               \
      datamunge_linalg_SparseCSR_##S a, int ta, datamunge_cmat_##S b, int tb, datamunge_mat_##S out);               \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_multiply_dense_sparse_##S(                               \
      datamunge_cmat_##S a, int ta, datamunge_linalg_SparseCSR_##S b, int tb, datamunge_mat_##S out);               \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_SparseCSR_multiply_##S(                                         \
      datamunge_linalg_SparseCSR_##S a, datamunge_linalg_SparseCSR_##S b, size_t* row_ptr, size_t** col_idx,        \
      T** values, size_t* nnz);                                                                                     \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_solve_system_##S(datamunge_cmat_##S a,                   \
                                                                            datamunge_cmat_##S b,                   \
                                                                            datamunge_mat_##S x);                   \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_integer_power_##S(datamunge_cmat_##S a,                  \
                                                                             uintmax_t magnitude, int negative,     \
                                                                             datamunge_mat_##S out);                \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_matrix_real_power_##S(datamunge_cmat_##S a,                     \
                                                                          long double exponent,                     \
                                                                          datamunge_mat_##S out);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_MATRIX(double, f64)
DATAMUNGE_LINALG_DECLARE_MATRIX(float, f32)
DATAMUNGE_LINALG_DECLARE_MATRIX(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_MATRIX_H */
