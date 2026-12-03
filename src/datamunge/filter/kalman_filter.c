/** @file kalman_filter.c
 *  @brief Covariance-form Kalman filter and RTS smoother over the dense C kernels, behind
 *         datamunge/filter/kalman_filter.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/filter/kalman_filter.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "KalmanFilter: out of memory"); }

static datamunge_cmat_f64 cm(const double* d, size_t r, size_t c) {
  datamunge_cmat_f64 v = {d, r, c, (ptrdiff_t)c, 1};
  return v;
}
static datamunge_mat_f64 mm(double* d, size_t r, size_t c) {
  datamunge_mat_f64 v = {d, r, c, (ptrdiff_t)c, 1};
  return v;
}

/** @brief Allocates r x c doubles (at least one). */
static double* alloc_mat(size_t r, size_t c) { return (double*)datamunge_alloc((r != 0 && c != 0 ? r * c : 1) * sizeof(double)); }

datamunge_status datamunge_filter_kalman_check_shapes(size_t n, size_t f_rows, size_t f_cols, size_t h_rows,
                                                      size_t h_cols, size_t q_rows, size_t q_cols, size_t r_rows,
                                                      size_t r_cols, size_t p_rows, size_t p_cols) {
  if (f_rows != n || f_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter: F must be n x n where n = x0.size()");
  if (q_rows != n || q_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter: Q must be n x n");
  if (p_rows != n || p_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter: P0 must be n x n");
  if (h_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter: H must have n columns");
  if (r_rows != h_rows || r_cols != h_rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter: R must be m x m where m = H.rows()");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_predict(const datamunge_filter_KalmanModel* k, double* x, double* P) {
  const size_t n = k->n;
  datamunge_status st = DATAMUNGE_OK;
  double* xn = alloc_mat(n, 1);
  double* FP = alloc_mat(n, n);
  double* Ft = alloc_mat(n, n);
  double* FPFt = alloc_mat(n, n);
  if (!xn || !FP || !Ft || !FPFt) {
    st = no_memory();
    goto done;
  }
  /* x = F x (as a product with an n x 1 column). */
  if ((st = datamunge_linalg_dense_matmul_f64(cm(k->F, n, n), cm(x, n, 1), mm(xn, n, 1))) != DATAMUNGE_OK) goto done;
  /* P = F P F^T + Q */
  if ((st = datamunge_linalg_dense_matmul_f64(cm(k->F, n, n), cm(P, n, n), mm(FP, n, n))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_transpose_f64(cm(k->F, n, n), mm(Ft, n, n))) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_dense_matmul_f64(cm(FP, n, n), cm(Ft, n, n), mm(FPFt, n, n))) != DATAMUNGE_OK) goto done;
  if (n) memcpy(x, xn, n * sizeof(double));
  st = datamunge_linalg_dense_add_f64(cm(FPFt, n, n), cm(k->Q, n, n), mm(P, n, n));
done:
  datamunge_free(xn);
  datamunge_free(FP);
  datamunge_free(Ft);
  datamunge_free(FPFt);
  return st;
}

/** @brief out = inverse(A) via LU of a copy of A (n x n). */
static datamunge_status lu_inverse(const double* A, size_t n, double* out) {
  double* LU = alloc_mat(n, n);
  size_t* piv = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  int singular = 0;
  if (!LU || !piv) {
    st = no_memory();
    goto done;
  }
  if (n) memcpy(LU, A, n * n * sizeof(double));
  if ((st = datamunge_linalg_lu_f64(mm(LU, n, n), piv, &singular)) != DATAMUNGE_OK) goto done;
  st = datamunge_linalg_LUDecomposition_inverse_f64(cm(LU, n, n), piv, singular, mm(out, n, n));
done:
  datamunge_free(LU);
  datamunge_free(piv);
  return st;
}

datamunge_status datamunge_filter_kalman_update(const datamunge_filter_KalmanModel* k, const double* z, size_t z_size,
                                                double* x, double* P) {
  const size_t n = k->n, m = k->m;
  if (z_size != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KalmanFilter::update: z size must match H.rows()");
  datamunge_status st = DATAMUNGE_OK;
  double* Hx = alloc_mat(m, 1);
  double* y = alloc_mat(m, 1);
  double* HP = alloc_mat(m, n);
  double* Ht = alloc_mat(n, m);
  double* HPHt = alloc_mat(m, m);
  double* S = alloc_mat(m, m);
  double* Sinv = alloc_mat(m, m);
  double* PHt = alloc_mat(n, m);
  double* K = alloc_mat(n, m);
  double* Ky = alloc_mat(n, 1);
  double* I = alloc_mat(n, n);
  double* KH = alloc_mat(n, n);
  double* IKH = alloc_mat(n, n);
  double* Pn = alloc_mat(n, n);
  if (!Hx || !y || !HP || !Ht || !HPHt || !S || !Sinv || !PHt || !K || !Ky || !I || !KH || !IKH || !Pn) {
    st = no_memory();
    goto done;
  }
#define TRY_K(expr)                    \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(k->H, m, n), cm(x, n, 1), mm(Hx, m, 1)));
  for (size_t i = 0; i < m; ++i) y[i] = z[i] - Hx[i];
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(k->H, m, n), cm(P, n, n), mm(HP, m, n)));
  TRY_K(datamunge_linalg_dense_transpose_f64(cm(k->H, m, n), mm(Ht, n, m)));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(HP, m, n), cm(Ht, n, m), mm(HPHt, m, m)));
  TRY_K(datamunge_linalg_dense_add_f64(cm(HPHt, m, m), cm(k->R, m, m), mm(S, m, m)));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(P, n, n), cm(Ht, n, m), mm(PHt, n, m)));
  TRY_K(lu_inverse(S, m, Sinv));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(PHt, n, m), cm(Sinv, m, m), mm(K, n, m)));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(K, n, m), cm(y, m, 1), mm(Ky, n, 1)));
  if (n) memset(I, 0, n * n * sizeof(double));
  TRY_K(datamunge_linalg_dense_set_identity_f64(mm(I, n, n)));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(K, n, m), cm(k->H, m, n), mm(KH, n, n)));
  TRY_K(datamunge_linalg_dense_sub_f64(cm(I, n, n), cm(KH, n, n), mm(IKH, n, n)));
  TRY_K(datamunge_linalg_dense_matmul_f64(cm(IKH, n, n), cm(P, n, n), mm(Pn, n, n)));
#undef TRY_K
  for (size_t i = 0; i < n; ++i) x[i] = x[i] + Ky[i];
  if (n) memcpy(P, Pn, n * n * sizeof(double));
done:
  datamunge_free(Hx);
  datamunge_free(y);
  datamunge_free(HP);
  datamunge_free(Ht);
  datamunge_free(HPHt);
  datamunge_free(S);
  datamunge_free(Sinv);
  datamunge_free(PHt);
  datamunge_free(K);
  datamunge_free(Ky);
  datamunge_free(I);
  datamunge_free(KH);
  datamunge_free(IKH);
  datamunge_free(Pn);
  return st;
}

datamunge_status datamunge_filter_kalman_filter(const datamunge_filter_KalmanModel* k, const double* const* z,
                                                const size_t* z_sizes, size_t count, double* x, double* P, double* xs,
                                                double* Ps) {
  const size_t n = k->n;
  for (size_t t = 0; t < count; ++t) {
    DATAMUNGE_TRY(datamunge_filter_kalman_predict(k, x, P));
    DATAMUNGE_TRY(datamunge_filter_kalman_update(k, z[t], z_sizes[t], x, P));
    if (n) {
      memcpy(xs + t * n, x, n * sizeof(double));
      memcpy(Ps + t * n * n, P, n * n * sizeof(double));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_kalman_smooth(const datamunge_filter_KalmanModel* k, const double* const* z,
                                                const size_t* z_sizes, size_t count, double* x, double* P, double* xf,
                                                double* Pf, double* xs, double* Ps) {
  if (count == 0) return DATAMUNGE_OK;
  const size_t n = k->n, nn = n * n;
  datamunge_status st = DATAMUNGE_OK;
  double* xp = alloc_mat(count, n);
  double* Pp = (double*)datamunge_alloc((nn != 0 ? count * nn : 1) * sizeof(double));
  double* Ft = alloc_mat(n, n);
  double* PfFt = alloc_mat(n, n);
  double* inv = alloc_mat(n, n);
  double* C = alloc_mat(n, n);
  double* Ct = alloc_mat(n, n);
  double* d = alloc_mat(n, 1);
  double* Cd = alloc_mat(n, 1);
  double* D = alloc_mat(n, n);
  double* CD = alloc_mat(n, n);
  double* CDCt = alloc_mat(n, n);
  if (!xp || !Pp || !Ft || !PfFt || !inv || !C || !Ct || !d || !Cd || !D || !CD || !CDCt) {
    st = no_memory();
    goto done;
  }
#define TRY_K(expr)                    \
  if ((st = (expr)) != DATAMUNGE_OK) \
  goto done
  for (size_t t = 0; t < count; ++t) {
    TRY_K(datamunge_filter_kalman_predict(k, x, P));
    if (n) {
      memcpy(xp + t * n, x, n * sizeof(double));
      memcpy(Pp + t * nn, P, nn * sizeof(double));
    }
    TRY_K(datamunge_filter_kalman_update(k, z[t], z_sizes[t], x, P));
    if (n) {
      memcpy(xf + t * n, x, n * sizeof(double));
      memcpy(Pf + t * nn, P, nn * sizeof(double));
    }
  }
  if (n) {
    memcpy(xs + (count - 1) * n, xf + (count - 1) * n, n * sizeof(double));
    memcpy(Ps + (count - 1) * nn, Pf + (count - 1) * nn, nn * sizeof(double));
  }
  TRY_K(datamunge_linalg_dense_transpose_f64(cm(k->F, n, n), mm(Ft, n, n)));
  for (size_t i = count - 1; i-- > 0;) {
    TRY_K(datamunge_linalg_dense_matmul_f64(cm(Pf + i * nn, n, n), cm(Ft, n, n), mm(PfFt, n, n)));
    TRY_K(lu_inverse(Pp + (i + 1) * nn, n, inv));
    TRY_K(datamunge_linalg_dense_matmul_f64(cm(PfFt, n, n), cm(inv, n, n), mm(C, n, n)));
    for (size_t j = 0; j < n; ++j) d[j] = xs[(i + 1) * n + j] - xp[(i + 1) * n + j];
    TRY_K(datamunge_linalg_dense_matmul_f64(cm(C, n, n), cm(d, n, 1), mm(Cd, n, 1)));
    for (size_t j = 0; j < n; ++j) xs[i * n + j] = xf[i * n + j] + Cd[j];
    TRY_K(datamunge_linalg_dense_sub_f64(cm(Ps + (i + 1) * nn, n, n), cm(Pp + (i + 1) * nn, n, n), mm(D, n, n)));
    TRY_K(datamunge_linalg_dense_matmul_f64(cm(C, n, n), cm(D, n, n), mm(CD, n, n)));
    TRY_K(datamunge_linalg_dense_transpose_f64(cm(C, n, n), mm(Ct, n, n)));
    TRY_K(datamunge_linalg_dense_matmul_f64(cm(CD, n, n), cm(Ct, n, n), mm(CDCt, n, n)));
    TRY_K(datamunge_linalg_dense_add_f64(cm(Pf + i * nn, n, n), cm(CDCt, n, n), mm(Ps + i * nn, n, n)));
  }
#undef TRY_K
done:
  datamunge_free(xp);
  datamunge_free(Pp);
  datamunge_free(Ft);
  datamunge_free(PfFt);
  datamunge_free(inv);
  datamunge_free(C);
  datamunge_free(Ct);
  datamunge_free(d);
  datamunge_free(Cd);
  datamunge_free(D);
  datamunge_free(CD);
  datamunge_free(CDCt);
  return st;
}
