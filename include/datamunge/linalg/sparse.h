/** @file sparse.h
 *  @brief Sparse matrix kernels: COO compression, SpMV for COO/CSR/CSC/ELL/DIA, and conversions.
 *
 *  The formats are described by read-only view structs over caller-owned arrays, so any
 *  storage (C arrays, NumPy, R vectors, the C++ SparseCOO/SparseCSR/... classes) can use them.
 *  Indices are 0-based size_t. Element types: f64 (double), f32 (float) and ld (long double;
 *  used by the Mat facade, while the C++ sparse classes call C for double and float).
 *
 *  The usual flow: append (row, col, value) triplets, compress them with
 *  datamunge_linalg_coo_compress_S() (sort by (row, col), sum duplicates, drop zeros), then
 *  convert once to the format that suits the hot loop and call its spmv.
 *
 *  Every spmv writes all `rows` elements of y (it zeroes y first) and requires that y does not
 *  overlap x or the matrix arrays.
 *
 *  C++: datamunge/linalg/sparse_coo.hpp, csr.hpp, csc.hpp, ell.hpp, dia.hpp.
 */
#ifndef DATAMUNGE_LINALG_SPARSE_H
#define DATAMUNGE_LINALG_SPARSE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Column index of an unused ELL slot. */
#define DATAMUNGE_LINALG_ELL_NO_ENTRY SIZE_MAX

/** @brief Builds CSR row pointers from compressed COO row indices (element-type independent).
 *  @param row_idx @p nnz row indices, sorted ascending (a compressed COO).
 *  @param nnz Number of entries.
 *  @param rows Number of rows; every index must be < rows.
 *  @param row_ptr Receives rows + 1 offsets: row i is entries [row_ptr[i], row_ptr[i+1]).
 *  The CSR column indices and values are the COO ones, unchanged. */
DATAMUNGE_C_API void datamunge_linalg_csr_row_ptr_from_coo(const size_t* row_idx, size_t nnz, size_t rows,
                                                           size_t* row_ptr);

/** @brief Number of ELL slots per row (the largest row count) of COO row indices.
 *  @param row_idx @p nnz row indices, each < @p rows.
 *  @param nnz Number of entries.
 *  @param rows Number of rows.
 *  @param width Receives the largest number of entries in one row (0 when empty).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_ell_width_from_coo(const size_t* row_idx, size_t nnz, size_t rows,
                                                                     size_t* width);

/** @brief The distinct diagonal offsets (col - row) of COO entries, ascending.
 *  @param row_idx @p nnz row indices.
 *  @param col_idx @p nnz column indices.
 *  @param nnz Number of entries.
 *  @param offsets Room for @p nnz offsets; receives the distinct ones, ascending.
 *  @param count Receives the number of distinct offsets.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_linalg_dia_offsets_from_coo(const size_t* row_idx, const size_t* col_idx,
                                                                       size_t nnz, ptrdiff_t* offsets, size_t* count);

/* clang-format off */
/** @brief Declares the view types and kernels for element type T with suffix S.
 *
 *  Views (all arrays caller-owned):
 *  - `datamunge_linalg_SparseCOO_S`: nnz triplets (row_idx, col_idx, values).
 *  - `datamunge_linalg_SparseCSR_S`: row_ptr (rows + 1), col_idx and values (nnz).
 *  - `datamunge_linalg_SparseCSC_S`: col_ptr (cols + 1), row_idx and values (nnz).
 *  - `datamunge_linalg_SparseELL_S`: rows x width slots, row-major; unused slots have column
 *    DATAMUNGE_LINALG_ELL_NO_ENTRY.
 *  - `datamunge_linalg_SparseDIA_S`: num_diags sorted offsets (col - row) and
 *    data[d * rows + row] = A(row, row + offsets[d]).
 *
 *  Kernels:
 *  - `datamunge_linalg_coo_compress_S(row, col, val, n, &nnz)`: sorts entries by (row, col)
 *    (stably), sums duplicates in their original order, drops zero sums; the first nnz
 *    entries of the arrays receive the result. DATAMUNGE_NO_MEMORY possible.
 *  - `datamunge_linalg_SparseCOO_spmv_S(a, x, y)`: y = A x (any entry order).
 *  - `datamunge_linalg_SparseCOO_spmv_tiled_S(a, x, y, block_rows)`: y = A x in row strips of
 *    block_rows (> 0) rows; entries must be sorted by row (compressed).
 *  - `datamunge_linalg_SparseCSR_spmv_S`, `..._SparseCSC_spmv_S`, `..._SparseELL_spmv_S`,
 *    `..._SparseDIA_spmv_S`: y = A x.
 *  - `datamunge_linalg_coo_to_csc_S(a, col_ptr, row_idx, values)`: compressed COO to CSC
 *    (col_ptr has cols + 1 elements; the others nnz). DATAMUNGE_NO_MEMORY possible.
 *  - `datamunge_linalg_coo_to_ell_S(a, width, col_idx, values)`: compressed COO to ELL with
 *    datamunge_linalg_ell_width_from_coo() slots per row (arrays of rows * width).
 *  - `datamunge_linalg_coo_to_dia_S(a, offsets, num_diags, data)`: compressed COO to DIA with
 *    the offsets from datamunge_linalg_dia_offsets_from_coo() (data has num_diags * rows).
 *  - `datamunge_linalg_SparseCSR_to_coo_S(a, row, col, val)`, `..._SparseCSC_to_coo_S`: write
 *    the nnz entries in storage order.
 *  - `datamunge_linalg_SparseELL_to_coo_S(a, row, col, val, &count)`: writes the used slots
 *    (room for rows * width). `..._SparseDIA_to_coo_S(a, row, col, val, &count)`: writes the
 *    nonzero in-range diagonal elements (room for num_diags * rows).
 *  Compress the result of a *_to_coo to get the canonical COO.
 *
 *  Preconditioning (C++: preconditioners.hpp):
 *  - `datamunge_linalg_SparseCOO_diagonal_S(a, d)` and the CSR/CSC/ELL/DIA variants: write the
 *    main diagonal (min(rows, cols) elements); COO sums duplicate (i, i) entries, the others take
 *    the first stored (i, i) entry.
 *  - `datamunge_linalg_jacobi_inverse_S(d, n, inv)`: inv[i] = 1 / d[i], or 1 where d[i] is 0.
 *  - `datamunge_linalg_jacobi_apply_S(inv, r, z, n)`: z[i] = inv[i] * r[i]. */
#define DATAMUNGE_LINALG_DECLARE_SPARSE(T, S)                                                                   \
  typedef struct datamunge_linalg_SparseCOO_##S {                                                               \
    size_t rows, cols, nnz;                                                                                     \
    const size_t* row_idx;                                                                                      \
    const size_t* col_idx;                                                                                      \
    const T* values;                                                                                            \
  } datamunge_linalg_SparseCOO_##S;                                                                             \
  typedef struct datamunge_linalg_SparseCSR_##S {                                                               \
    size_t rows, cols, nnz;                                                                                     \
    const size_t* row_ptr;                                                                                      \
    const size_t* col_idx;                                                                                      \
    const T* values;                                                                                            \
  } datamunge_linalg_SparseCSR_##S;                                                                             \
  typedef struct datamunge_linalg_SparseCSC_##S {                                                               \
    size_t rows, cols, nnz;                                                                                     \
    const size_t* col_ptr;                                                                                      \
    const size_t* row_idx;                                                                                      \
    const T* values;                                                                                            \
  } datamunge_linalg_SparseCSC_##S;                                                                             \
  typedef struct datamunge_linalg_SparseELL_##S {                                                               \
    size_t rows, cols, width;                                                                                   \
    const size_t* col_idx;                                                                                      \
    const T* values;                                                                                            \
  } datamunge_linalg_SparseELL_##S;                                                                             \
  typedef struct datamunge_linalg_SparseDIA_##S {                                                               \
    size_t rows, cols, num_diags;                                                                               \
    const ptrdiff_t* offsets;                                                                                   \
    const T* data;                                                                                              \
  } datamunge_linalg_SparseDIA_##S;                                                                             \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_coo_compress_##S(size_t* row_idx, size_t* col_idx,          \
                                                                     T* values, size_t n, size_t* nnz);         \
  DATAMUNGE_C_API void datamunge_linalg_SparseCOO_spmv_##S(datamunge_linalg_SparseCOO_##S a, const T* x, T* y); \
  DATAMUNGE_C_API void datamunge_linalg_SparseCOO_spmv_tiled_##S(datamunge_linalg_SparseCOO_##S a, const T* x,  \
                                                                 T* y, size_t block_rows);                      \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSR_spmv_##S(datamunge_linalg_SparseCSR_##S a, const T* x, T* y); \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSC_spmv_##S(datamunge_linalg_SparseCSC_##S a, const T* x, T* y); \
  DATAMUNGE_C_API void datamunge_linalg_SparseELL_spmv_##S(datamunge_linalg_SparseELL_##S a, const T* x, T* y); \
  DATAMUNGE_C_API void datamunge_linalg_SparseDIA_spmv_##S(datamunge_linalg_SparseDIA_##S a, const T* x, T* y); \
  DATAMUNGE_C_API datamunge_status datamunge_linalg_coo_to_csc_##S(datamunge_linalg_SparseCOO_##S a,            \
                                                                   size_t* col_ptr, size_t* row_idx, T* values);\
  DATAMUNGE_C_API datamunge_status datamunge_linalg_coo_to_ell_##S(datamunge_linalg_SparseCOO_##S a,            \
                                                                   size_t width, size_t* col_idx, T* values);   \
  DATAMUNGE_C_API void datamunge_linalg_coo_to_dia_##S(datamunge_linalg_SparseCOO_##S a,                        \
                                                       const ptrdiff_t* offsets, size_t num_diags, T* data);    \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSR_to_coo_##S(datamunge_linalg_SparseCSR_##S a, size_t* row_idx, \
                                                             size_t* col_idx, T* values);                       \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSC_to_coo_##S(datamunge_linalg_SparseCSC_##S a, size_t* row_idx, \
                                                             size_t* col_idx, T* values);                       \
  DATAMUNGE_C_API void datamunge_linalg_SparseELL_to_coo_##S(datamunge_linalg_SparseELL_##S a, size_t* row_idx, \
                                                             size_t* col_idx, T* values, size_t* count);        \
  DATAMUNGE_C_API void datamunge_linalg_SparseDIA_to_coo_##S(datamunge_linalg_SparseDIA_##S a, size_t* row_idx, \
                                                             size_t* col_idx, T* values, size_t* count);        \
  DATAMUNGE_C_API void datamunge_linalg_SparseCOO_diagonal_##S(datamunge_linalg_SparseCOO_##S a, T* d);         \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSR_diagonal_##S(datamunge_linalg_SparseCSR_##S a, T* d);         \
  DATAMUNGE_C_API void datamunge_linalg_SparseCSC_diagonal_##S(datamunge_linalg_SparseCSC_##S a, T* d);         \
  DATAMUNGE_C_API void datamunge_linalg_SparseELL_diagonal_##S(datamunge_linalg_SparseELL_##S a, T* d);         \
  DATAMUNGE_C_API void datamunge_linalg_SparseDIA_diagonal_##S(datamunge_linalg_SparseDIA_##S a, T* d);         \
  DATAMUNGE_C_API void datamunge_linalg_jacobi_inverse_##S(const T* d, size_t n, T* inv);                       \
  DATAMUNGE_C_API void datamunge_linalg_jacobi_apply_##S(const T* inv, const T* r, T* z, size_t n);
/* clang-format on */

DATAMUNGE_LINALG_DECLARE_SPARSE(double, f64)
DATAMUNGE_LINALG_DECLARE_SPARSE(float, f32)
DATAMUNGE_LINALG_DECLARE_SPARSE(long double, ld)

DATAMUNGE_C_END

#endif /* DATAMUNGE_LINALG_SPARSE_H */
