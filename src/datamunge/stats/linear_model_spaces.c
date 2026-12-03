/** @file linear_model_spaces.c
 *  @brief Column bases and nesting for full and reduced linear models (private). */
#include "linear_model_spaces.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <float.h>
#include <math.h>
#include <stdint.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "linear model spaces: out of memory");
}

datamunge_status datamunge_stats_orthonormal_design(datamunge_cmat_f64 design, datamunge_text method,
                                                    datamunge_mat_ld basis) {
  const int mlen = (int)method.size;
  const char* mtext = method.data ? method.data : "";
  const size_t rows = design.rows, cols = design.cols;
  if (cols == 0) return DATAMUNGE_OK;
  if (rows > ((size_t)PTRDIFF_MAX / sizeof(long double)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "%.*s: dense design exceeds storage capacity", mlen, mtext);
  const size_t k = rows < cols ? rows : cols;
  long double* scaled = (long double*)datamunge_alloc((rows * cols) != 0 ? rows * cols * sizeof(long double) : 1);
  long double* U = (long double*)datamunge_calloc((rows * k) != 0 ? rows * k : 1, sizeof(long double));
  long double* s = (long double*)datamunge_calloc(k ? k : 1, sizeof(long double));
  long double* V = (long double*)datamunge_calloc((cols * k) != 0 ? cols * k : 1, sizeof(long double));
  datamunge_status st = DATAMUNGE_OK;
  if (!scaled || !U || !s || !V) {
    st = no_memory();
    goto done;
  }
  for (size_t j = 0; j < cols; ++j) {
    long double peak = 0;
    for (size_t i = 0; i < rows; ++i) {
      const long double a = fabsl((long double)AT(design, i, j));
      peak = peak < a ? a : peak;
    }
    if (peak == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%.*s: zero design column", mlen, mtext);
      goto done;
    }
    for (size_t i = 0; i < rows; ++i) scaled[i * cols + j] = AT(design, i, j) / peak;
  }
  datamunge_linalg_SVDInfo info = {0, 0, 0};
  st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(scaled, rows, cols), 0.0L, 60, datamunge_mat_ld_of(U, rows, k), s,
                               datamunge_mat_ld_of(V, cols, k), &info);
  if (st != DATAMUNGE_OK) goto done;
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%.*s: design factorization failed", mlen, mtext);
    goto done;
  }
  if (datamunge_linalg_SVDDecomposition_rank_ld(s, k, rows, cols, (long double)((double)rows * DBL_EPSILON)) != cols) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%.*s: aliased design", mlen, mtext);
    goto done;
  }
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) AT(basis, i, j) = U[i * k + j];
done:
  datamunge_free(scaled);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  return st;
}

datamunge_status datamunge_stats_nested_coordinates(datamunge_cmat_ld full, datamunge_cmat_ld reduced,
                                                    datamunge_text method, datamunge_mat_ld coordinates) {
  const size_t m = full.rows, p = full.cols, q = reduced.cols;
  datamunge_status st = DATAMUNGE_OK;
  long double* ft = (long double*)datamunge_alloc((m * p) != 0 ? m * p * sizeof(long double) : 1);
  long double* coord = NULL;
  long double* fitted = NULL;
  if (!ft) return no_memory();
  if (reduced.rows != m) {
    datamunge_free(ft);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*: cols != rhs.rows");
  }
  st = datamunge_linalg_dense_transpose_ld(full, datamunge_mat_ld_of(ft, p, m));
  if (st != DATAMUNGE_OK) goto done;
  coord = (long double*)datamunge_alloc((p * q) != 0 ? p * q * sizeof(long double) : 1);
  if (!coord) {
    st = no_memory();
    goto done;
  }
  st = datamunge_linalg_dense_matmul_ld(datamunge_cmat_ld_of(ft, p, m), reduced, datamunge_mat_ld_of(coord, p, q));
  if (st != DATAMUNGE_OK) goto done;
  if (q) {
    fitted = (long double*)datamunge_alloc((m * q) != 0 ? m * q * sizeof(long double) : 1);
    if (!fitted) {
      st = no_memory();
      goto done;
    }
    st = datamunge_linalg_dense_matmul_ld(full, datamunge_cmat_ld_of(coord, p, q), datamunge_mat_ld_of(fitted, m, q));
    if (st != DATAMUNGE_OK) goto done;
    const long double tolerance = 64.0L * (long double)m * DBL_EPSILON;
    long double squared_error = 0;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < q; ++j) {
        const long double value = AT(reduced, i, j) - fitted[i * q + j];
        squared_error += value * value;
      }
    if (squared_error > tolerance * tolerance * (long double)q) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%.*s: reduced design must be nested in the full design",
                           (int)method.size, method.data ? method.data : "");
      goto done;
    }
  }
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < q; ++j) AT(coordinates, i, j) = coord[i * q + j];
done:
  datamunge_free(ft);
  datamunge_free(coord);
  datamunge_free(fitted);
  return st;
}
