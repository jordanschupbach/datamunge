/** @file extended_kalman_filter.c
 *  @brief Extended Kalman filter behind datamunge/filter/extended_kalman_filter.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/filter/extended_kalman_filter.h>
#include <string.h>

#include "detail/nonlinear.h"

#define NOMEM datamunge_filter_detail_no_memory
#define BUF datamunge_filter_detail_buf
#define COPY datamunge_filter_detail_copy
#define MATMUL datamunge_filter_detail_matmul
#define ADD datamunge_filter_detail_add

datamunge_status datamunge_filter_numerical_jacobian(const datamunge_filter_VectorFunction* fn, const double* x,
                                                     size_t n, double h, double** J, size_t* m) {
  return datamunge_filter_detail_jacobian(fn, x, n, h, J, m);
}

void datamunge_filter_ExtendedKalmanFilter_free(datamunge_filter_ExtendedKalmanFilter* f) {
  if (!f) return;
  datamunge_free(f->Q);
  datamunge_free(f->R);
  datamunge_free(f->x);
  datamunge_free(f->P);
  memset(f, 0, sizeof *f);
}

datamunge_status datamunge_filter_ExtendedKalmanFilter_init(datamunge_filter_VectorFunction fn,
                                                            datamunge_filter_VectorFunction hn, const double* Q,
                                                            size_t q_rows, size_t q_cols, const double* R,
                                                            size_t r_rows, size_t r_cols, const double* x0, size_t n,
                                                            const double* P0, size_t p_rows, size_t p_cols,
                                                            double jacobian_step,
                                                            datamunge_filter_ExtendedKalmanFilter* out) {
  memset(out, 0, sizeof *out);
  if (q_rows != n || q_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ExtendedKalmanFilter: Q must be n x n where n = x0.size()");
  if (p_rows != n || p_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ExtendedKalmanFilter: P0 must be n x n");
  if (jacobian_step <= 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ExtendedKalmanFilter: jacobian_step must be positive");
  datamunge_filter_ExtendedKalmanFilter k;
  memset(&k, 0, sizeof k);
  k.f = fn;
  k.h = hn;
  k.n = n;
  k.r_rows = r_rows;
  k.r_cols = r_cols;
  k.x_size = n;
  k.jacobian_step = jacobian_step;
  k.Q = COPY(Q, n * n);
  k.R = COPY(R, r_rows * r_cols);
  k.x = COPY(x0, n);
  k.P = COPY(P0, n * n);
  if (!k.Q || !k.R || !k.x || !k.P) {
    datamunge_filter_ExtendedKalmanFilter_free(&k);
    return NOMEM();
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ExtendedKalmanFilter_clone(const datamunge_filter_ExtendedKalmanFilter* src,
                                                             datamunge_filter_ExtendedKalmanFilter* out) {
  datamunge_filter_ExtendedKalmanFilter k = *src;
  memset(out, 0, sizeof *out);
  k.Q = COPY(src->Q, src->n * src->n);
  k.R = COPY(src->R, src->r_rows * src->r_cols);
  k.x = COPY(src->x, src->x_size);
  k.P = COPY(src->P, src->n * src->n);
  if (!k.Q || !k.R || !k.x || !k.P) {
    datamunge_filter_ExtendedKalmanFilter_free(&k);
    return NOMEM();
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ExtendedKalmanFilter_predict(datamunge_filter_ExtendedKalmanFilter* k) {
  const size_t n = k->n, xs0 = k->x_size;
  double *F = NULL, *xn = NULL, *FP = NULL, *Ft = NULL, *FPFt = NULL, *Pn = NULL;
  size_t m = 0, xs = 0;
  /* F = numerical_jacobian(f, x): m x xs0. */
  datamunge_status st = datamunge_filter_detail_jacobian(&k->f, k->x, xs0, k->jacobian_step, &F, &m);
  if (st != DATAMUNGE_OK) return st;
  if ((st = datamunge_filter_detail_eval(&k->f, k->x, xs0, &xn, &xs)) != DATAMUNGE_OK) goto done;
  /* x = f(x) is committed before P is computed (as in the C++ class). */
  datamunge_free(k->x);
  k->x = xn;
  k->x_size = xs;
  xn = NULL;
  FP = BUF(m * n);
  Ft = BUF(xs0 * m);
  FPFt = BUF(m * m);
  Pn = BUF(m * m);
  if (!FP || !Ft || !FPFt || !Pn) {
    st = NOMEM();
    goto done;
  }
  /* P = F * P * F^T + Q */
  if ((st = MATMUL(F, m, xs0, k->P, n, n, FP)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < xs0; ++j) Ft[j * m + i] = F[i * xs0 + j];
  if ((st = MATMUL(FP, m, n, Ft, xs0, m, FPFt)) != DATAMUNGE_OK) goto done;
  if ((st = ADD(FPFt, m, m, k->Q, n, n, 0, Pn)) != DATAMUNGE_OK) goto done;
  memcpy(k->P, Pn, n * n * sizeof(double));
done:
  datamunge_free(F);
  datamunge_free(xn);
  datamunge_free(FP);
  datamunge_free(Ft);
  datamunge_free(FPFt);
  datamunge_free(Pn);
  return st;
}

datamunge_status datamunge_filter_ExtendedKalmanFilter_update(datamunge_filter_ExtendedKalmanFilter* k,
                                                              const double* z, size_t z_size) {
  const size_t n = k->n, xs = k->x_size;
  double *H = NULL, *zp = NULL, *y = NULL, *HP = NULL, *Ht = NULL, *HPHt = NULL, *S = NULL, *PHt = NULL,
         *Sinv = NULL, *K = NULL, *corr = NULL, *I = NULL, *KH = NULL, *IKH = NULL, *Pn = NULL, *xn = NULL;
  size_t m = 0, mz = 0;
  /* H = numerical_jacobian(h, x): m x xs. */
  datamunge_status st = datamunge_filter_detail_jacobian(&k->h, k->x, xs, k->jacobian_step, &H, &m);
  if (st != DATAMUNGE_OK) return st;
  if ((st = datamunge_filter_detail_eval(&k->h, k->x, xs, &zp, &mz)) != DATAMUNGE_OK) goto done;
  if (z_size != mz) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "ExtendedKalmanFilter::update: z size must match h(x)'s output size");
    goto done;
  }
  y = BUF(mz);
  HP = BUF(m * n);
  Ht = BUF(xs * m);
  HPHt = BUF(m * m);
  if (!y || !HP || !Ht || !HPHt) {
    st = NOMEM();
    goto done;
  }
  for (size_t i = 0; i < z_size; ++i) y[i] = z[i] - zp[i];
  /* S = H * P * H^T + R */
  if ((st = MATMUL(H, m, xs, k->P, n, n, HP)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < xs; ++j) Ht[j * m + i] = H[i * xs + j];
  if ((st = MATMUL(HP, m, n, Ht, xs, m, HPHt)) != DATAMUNGE_OK) goto done;
  S = BUF(m * m);
  PHt = BUF(n * m);
  Sinv = BUF(m * m);
  K = BUF(n * m);
  if (!S || !PHt || !Sinv || !K) {
    st = NOMEM();
    goto done;
  }
  if ((st = ADD(HPHt, m, m, k->R, k->r_rows, k->r_cols, 0, S)) != DATAMUNGE_OK) goto done;
  /* K = P * H^T * lu(S).inverse() */
  if ((st = MATMUL(k->P, n, n, Ht, xs, m, PHt)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_filter_detail_lu_inverse(S, m, m, Sinv)) != DATAMUNGE_OK) goto done;
  if ((st = MATMUL(PHt, n, m, Sinv, m, m, K)) != DATAMUNGE_OK) goto done;
  /* correction = to_vector(K * to_column(y)) */
  corr = BUF(n);
  if (!corr) {
    st = NOMEM();
    goto done;
  }
  if ((st = MATMUL(K, n, m, y, mz, 1, corr)) != DATAMUNGE_OK) goto done;
  /* Here xs == n (H * P succeeded). */
  xn = COPY(k->x, xs);
  I = datamunge_filter_detail_zeros(xs * xs);
  KH = BUF(n * xs);
  IKH = BUF(xs * xs);
  Pn = BUF(xs * n);
  if (!xn || !I || !KH || !IKH || !Pn) {
    st = NOMEM();
    goto done;
  }
  for (size_t i = 0; i < xs; ++i) xn[i] += corr[i];
  for (size_t i = 0; i < xs; ++i) I[i * xs + i] = 1.0;
  /* P = (I - K * H) * P */
  if ((st = MATMUL(K, n, m, H, m, xs, KH)) != DATAMUNGE_OK) goto done;
  if ((st = ADD(I, xs, xs, KH, n, xs, 1, IKH)) != DATAMUNGE_OK) goto done;
  if ((st = MATMUL(IKH, xs, xs, k->P, n, n, Pn)) != DATAMUNGE_OK) goto done;
  memcpy(k->x, xn, xs * sizeof(double));
  memcpy(k->P, Pn, n * n * sizeof(double));
done:
  datamunge_free(H);
  datamunge_free(zp);
  datamunge_free(y);
  datamunge_free(HP);
  datamunge_free(Ht);
  datamunge_free(HPHt);
  datamunge_free(S);
  datamunge_free(PHt);
  datamunge_free(Sinv);
  datamunge_free(K);
  datamunge_free(corr);
  datamunge_free(I);
  datamunge_free(KH);
  datamunge_free(IKH);
  datamunge_free(Pn);
  datamunge_free(xn);
  return st;
}
