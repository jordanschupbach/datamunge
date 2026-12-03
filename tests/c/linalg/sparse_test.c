/* C tests for datamunge/linalg/sparse.h. */
#include "../check.h"

#include <datamunge/linalg/sparse.h>

/* A = [[1 0 2], [0 0 3], [4 5 0]] given out of order with a duplicate and an explicit zero. */
static size_t rows_[] = {2, 0, 1, 0, 2, 1, 2};
static size_t cols_[] = {1, 2, 2, 0, 0, 0, 1};
static double vals_[] = {2, 2, 3, 1, 4, 0, 3};

int main(void) {
  size_t nnz = 0;
  CHECK_OK(datamunge_linalg_coo_compress_f64(rows_, cols_, vals_, 7, &nnz));
  CHECK(nnz == 5);
  CHECK(rows_[0] == 0 && cols_[0] == 0 && vals_[0] == 1);
  CHECK(rows_[4] == 2 && cols_[4] == 1 && vals_[4] == 5); /* 2 + 3 merged */

  const datamunge_linalg_SparseCOO_f64 coo = {3, 3, nnz, rows_, cols_, vals_};
  const double x[3] = {1, 2, 3};
  double y[3];
  datamunge_linalg_SparseCOO_spmv_f64(coo, x, y);
  CHECK_NEAR(y[0], 7, 0);
  CHECK_NEAR(y[1], 9, 0);
  CHECK_NEAR(y[2], 14, 0);
  datamunge_linalg_SparseCOO_spmv_tiled_f64(coo, x, y, 1);
  CHECK_NEAR(y[2], 14, 0);

  size_t row_ptr[4];
  datamunge_linalg_csr_row_ptr_from_coo(rows_, nnz, 3, row_ptr);
  CHECK(row_ptr[0] == 0 && row_ptr[1] == 2 && row_ptr[2] == 3 && row_ptr[3] == 5);
  const datamunge_linalg_SparseCSR_f64 csr = {3, 3, nnz, row_ptr, cols_, vals_};
  datamunge_linalg_SparseCSR_spmv_f64(csr, x, y);
  CHECK_NEAR(y[1], 9, 0);

  size_t col_ptr[4], crow[5];
  double cval[5];
  CHECK_OK(datamunge_linalg_coo_to_csc_f64(coo, col_ptr, crow, cval));
  CHECK(col_ptr[3] == 5 && crow[0] == 0 && crow[1] == 2);
  datamunge_linalg_SparseCSC_spmv_f64((datamunge_linalg_SparseCSC_f64){3, 3, nnz, col_ptr, crow, cval}, x, y);
  CHECK_NEAR(y[2], 14, 0);

  size_t width = 0, ecol[6];
  double evals[6];
  CHECK_OK(datamunge_linalg_ell_width_from_coo(rows_, nnz, 3, &width));
  CHECK(width == 2);
  CHECK_OK(datamunge_linalg_coo_to_ell_f64(coo, width, ecol, evals));
  CHECK(ecol[3] == DATAMUNGE_LINALG_ELL_NO_ENTRY);
  const datamunge_linalg_SparseELL_f64 ell = {3, 3, width, ecol, evals};
  datamunge_linalg_SparseELL_spmv_f64(ell, x, y);
  CHECK_NEAR(y[0], 7, 0);

  ptrdiff_t offsets[5];
  size_t ndiag = 0;
  CHECK_OK(datamunge_linalg_dia_offsets_from_coo(rows_, cols_, nnz, offsets, &ndiag));
  CHECK(ndiag == 5 && offsets[0] == -2 && offsets[4] == 2);
  double data[15];
  datamunge_linalg_coo_to_dia_f64(coo, offsets, ndiag, data);
  const datamunge_linalg_SparseDIA_f64 dia = {3, 3, ndiag, offsets, data};
  datamunge_linalg_SparseDIA_spmv_f64(dia, x, y);
  CHECK_NEAR(y[0], 7, 0);
  CHECK_NEAR(y[2], 14, 0);

  size_t r2[15], c2[15], count = 0;
  double v2[15];
  datamunge_linalg_SparseDIA_to_coo_f64(dia, r2, c2, v2, &count);
  CHECK(count == 5);
  CHECK_OK(datamunge_linalg_coo_compress_f64(r2, c2, v2, count, &count));
  for (size_t k = 0; k < count; ++k) CHECK(r2[k] == rows_[k] && c2[k] == cols_[k] && v2[k] == vals_[k]);
  datamunge_linalg_SparseELL_to_coo_f64(ell, r2, c2, v2, &count);
  CHECK(count == 5 && v2[4] == 5);
  return check_finish();
}
