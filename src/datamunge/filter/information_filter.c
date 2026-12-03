/** @file information_filter.c
 *  @brief Information-form Kalman filter on the dense f64 kernels and LU inverses.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/filter/information_filter.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>

#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "InformationFilter: out of memory");
}

static datamunge_cmat_f64 cm(const double* p, size_t r, size_t c) { return datamunge_cmat_f64_of(p, r, c); }
static datamunge_mat_f64 mm(double* p, size_t r, size_t c) { return datamunge_mat_f64_of(p, r, c); }

/** @brief Library array of max(@p count, 1) doubles. */
static double* buf(size_t count) { return (double*)datamunge_alloc((count ? count : 1) * sizeof(double)); }

/** @brief Library copy of @p count doubles (never NULL on success). */
static double* copy(const double* src, size_t count) {
  double* p = buf(count);
  if (p && count) memcpy(p, src, count * sizeof(double));
  return p;
}

/** @brief lu(a).inverse() of an r x c matrix into @p out (r x r). */
static datamunge_status lu_inverse(const double* a, size_t r, size_t c, double* out) {
  double* lu = copy(a, r * c);
  size_t* piv = (size_t*)datamunge_alloc((r ? r : 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  int singular = 0;
  if (!lu || !piv) {
    st = no_memory();
    goto done;
  }
  if ((st = datamunge_linalg_lu_f64(mm(lu, r, c), piv, &singular)) != DATAMUNGE_OK) goto done;
  st = datamunge_linalg_LUDecomposition_inverse_f64(cm(lu, r, c), piv, singular, mm(out, r, r));
done:
  datamunge_free(lu);
  datamunge_free(piv);
  return st;
}

/** @brief The C++ DenseMatrix product (with its dimension message). */
static datamunge_status matmul(const double* a, size_t ar, size_t ac, const double* b, size_t br, size_t bc,
                               double* out) {
  if (ac != br) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*: cols != rhs.rows");
  for (size_t i = 0; i < ar * bc; ++i) out[i] = 0.0;
  return datamunge_linalg_dense_matmul_f64(cm(a, ar, ac), cm(b, br, bc), mm(out, ar, bc));
}

void datamunge_filter_InformationFilter_free(datamunge_filter_InformationFilter* f) {
  if (!f) return;
  datamunge_free(f->F);
  datamunge_free(f->H);
  datamunge_free(f->Q);
  datamunge_free(f->R);
  datamunge_free(f->Y);
  datamunge_free(f->y);
  memset(f, 0, sizeof *f);
}

datamunge_status datamunge_filter_InformationFilter_init(const double* F, size_t f_rows, size_t f_cols, const double* H,
                                                         size_t h_rows, size_t h_cols, const double* Q, size_t q_rows,
                                                         size_t q_cols, const double* R, size_t r_rows, size_t r_cols,
                                                         const double* x0, size_t n, const double* P0, size_t p_rows,
                                                         size_t p_cols, datamunge_filter_InformationFilter* out) {
  if (f_rows != n || f_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InformationFilter: F must be n x n where n = x0.size()");
  if (q_rows != n || q_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InformationFilter: Q must be n x n");
  if (p_rows != n || p_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InformationFilter: P0 must be n x n");
  if (h_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InformationFilter: H must have n columns");
  datamunge_filter_InformationFilter f;
  memset(&f, 0, sizeof f);
  f.n = n, f.h_rows = h_rows, f.r_rows = r_rows, f.r_cols = r_cols;
  f.F = copy(F, n * n);
  f.H = copy(H, h_rows * n);
  f.Q = copy(Q, n * n);
  f.R = copy(R, r_rows * r_cols);
  f.Y = buf(n * n);
  f.y = buf(n);
  datamunge_status st = DATAMUNGE_OK;
  if (!f.F || !f.H || !f.Q || !f.R || !f.Y || !f.y) {
    st = no_memory();
    goto fail;
  }
  if ((st = lu_inverse(P0, n, n, f.Y)) != DATAMUNGE_OK) goto fail;
  if ((st = matmul(f.Y, n, n, x0, n, 1, f.y)) != DATAMUNGE_OK) goto fail;
  *out = f;
  return DATAMUNGE_OK;
fail:
  datamunge_filter_InformationFilter_free(&f);
  return st;
}

datamunge_status datamunge_filter_InformationFilter_predict(datamunge_filter_InformationFilter* f) {
  const size_t n = f->n, nn = n * n;
  double* P = buf(nn);
  double* x = buf(n);
  double* xp = buf(n);
  double* FP = buf(nn);
  double* Ft = buf(nn);
  double* FPFt = buf(nn);
  double* Y = buf(nn);
  datamunge_status st = DATAMUNGE_OK;
  if (!P || !x || !xp || !FP || !Ft || !FPFt || !Y) {
    st = no_memory();
    goto done;
  }
  if ((st = lu_inverse(f->Y, n, n, P)) != DATAMUNGE_OK) goto done;
  if ((st = matmul(P, n, n, f->y, n, 1, x)) != DATAMUNGE_OK) goto done;
  if ((st = matmul(f->F, n, n, x, n, 1, xp)) != DATAMUNGE_OK) goto done;
  if ((st = matmul(f->F, n, n, P, n, n, FP)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_transpose_f64(cm(f->F, n, n), mm(Ft, n, n))) != DATAMUNGE_OK) goto done;
  if ((st = matmul(FP, n, n, Ft, n, n, FPFt)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_add_f64(cm(FPFt, n, n), cm(f->Q, n, n), mm(P, n, n))) != DATAMUNGE_OK) goto done;
  if ((st = lu_inverse(P, n, n, Y)) != DATAMUNGE_OK) goto done;
  memcpy(f->Y, Y, n * n * sizeof(double));
  st = matmul(f->Y, n, n, xp, n, 1, f->y);
done:
  datamunge_free(P);
  datamunge_free(x);
  datamunge_free(xp);
  datamunge_free(FP);
  datamunge_free(Ft);
  datamunge_free(FPFt);
  datamunge_free(Y);
  return st;
}

datamunge_status datamunge_filter_InformationFilter_update(datamunge_filter_InformationFilter* f, const double* z,
                                                           size_t z_size) {
  if (z_size != f->h_rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "InformationFilter::update: z size must match H.rows()");
  const size_t n = f->n, m = f->h_rows, r = f->r_rows;
  double* Rinv = buf(r * r);
  double* Ht = buf(n * m);
  double* HtR = buf(n * r);
  double* info = buf(n * n);
  double* contrib = buf(n);
  datamunge_status st = DATAMUNGE_OK;
  if (!Rinv || !Ht || !HtR || !info || !contrib) {
    st = no_memory();
    goto done;
  }
  if ((st = lu_inverse(f->R, f->r_rows, f->r_cols, Rinv)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_transpose_f64(cm(f->H, m, n), mm(Ht, n, m))) != DATAMUNGE_OK) goto done;
  if ((st = matmul(Ht, n, m, Rinv, r, r, HtR)) != DATAMUNGE_OK) goto done;
  /* HtR is n x r with r == m here. */
  if ((st = matmul(HtR, n, r, f->H, m, n, info)) != DATAMUNGE_OK) goto done;
  if ((st = matmul(HtR, n, r, z, m, 1, contrib)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_add_f64(cm(f->Y, n, n), cm(info, n, n), mm(f->Y, n, n))) != DATAMUNGE_OK) goto done;
  st = datamunge_linalg_dense_add_f64(cm(f->y, n, 1), cm(contrib, n, 1), mm(f->y, n, 1));
done:
  datamunge_free(Rinv);
  datamunge_free(Ht);
  datamunge_free(HtR);
  datamunge_free(info);
  datamunge_free(contrib);
  return st;
}

datamunge_status datamunge_filter_InformationFilter_covariance(const datamunge_filter_InformationFilter* f,
                                                               double* out) {
  return lu_inverse(f->Y, f->n, f->n, out);
}

datamunge_status datamunge_filter_InformationFilter_state(const datamunge_filter_InformationFilter* f, double* out) {
  const size_t n = f->n;
  double* P = buf(n * n);
  if (!P) return no_memory();
  datamunge_status st = lu_inverse(f->Y, n, n, P);
  if (st == DATAMUNGE_OK) st = matmul(P, n, n, f->y, n, 1, out);
  datamunge_free(P);
  return st;
}

datamunge_status datamunge_filter_InformationFilter_filter(datamunge_filter_InformationFilter* f, const double* const* z,
                                                           const size_t* z_sizes, size_t count, double* xs, double* Ps) {
  const size_t n = f->n;
  for (size_t k = 0; k < count; ++k) {
    DATAMUNGE_TRY(datamunge_filter_InformationFilter_predict(f));
    DATAMUNGE_TRY(datamunge_filter_InformationFilter_update(f, z[k], z_sizes[k]));
    DATAMUNGE_TRY(datamunge_filter_InformationFilter_state(f, xs + k * n));
    DATAMUNGE_TRY(datamunge_filter_InformationFilter_covariance(f, Ps + k * n * n));
  }
  return DATAMUNGE_OK;
}
