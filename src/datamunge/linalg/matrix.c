/** @file matrix.c
 *  @brief The Mat facade kernels: type-independent CSR helpers and matrix_impl.h for double,
 *         float and long double. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/matrix.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

datamunge_status datamunge_linalg_csr_validate(size_t rows, size_t cols, const size_t* row_ptr, size_t row_ptr_size,
                                               const size_t* col_idx, size_t col_idx_size, size_t nnz) {
  if (rows == 0 && cols == 0 && row_ptr_size == 0 && nnz == 0 && col_idx_size == 0) return DATAMUNGE_OK;
  if (rows == SIZE_MAX || row_ptr_size != rows + 1 || row_ptr[0] != 0 || row_ptr[rows] != nnz || col_idx_size != nnz)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SpMat: malformed CSR storage");
  for (size_t row = 0; row < rows; ++row) {
    if (row_ptr[row] > row_ptr[row + 1] || row_ptr[row + 1] > nnz)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SpMat: invalid CSR row offsets");
    for (size_t k = row_ptr[row]; k < row_ptr[row + 1]; ++k)
      if (col_idx[k] >= cols || (k > row_ptr[row] && col_idx[k - 1] >= col_idx[k]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SpMat: CSR columns must be in range and strictly increasing");
  }
  return DATAMUNGE_OK;
}

int datamunge_linalg_csr_find(const size_t* row_ptr, const size_t* col_idx, size_t row, size_t col, size_t* offset) {
  size_t lo = row_ptr[row], hi = row_ptr[row + 1];
  const size_t end = hi;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (col_idx[mid] < col)
      lo = mid + 1;
    else
      hi = mid;
  }
  *offset = lo;
  return lo != end && col_idx[lo] == col;
}

#define DM_T double
#define DM_S f64
#define DM_FABS fabs
#define DM_EPS DBL_EPSILON
#include "matrix_impl.h"

#define DM_T float
#define DM_S f32
#define DM_FABS fabsf
#define DM_EPS FLT_EPSILON
#include "matrix_impl.h"

#define DM_T long double
#define DM_S ld
#define DM_FABS fabsl
#define DM_EPS LDBL_EPSILON
#include "matrix_impl.h"
