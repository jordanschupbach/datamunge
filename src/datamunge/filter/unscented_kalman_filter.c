/** @file unscented_kalman_filter.c
 *  @brief Unscented Kalman filter behind datamunge/filter/unscented_kalman_filter.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/filter/unscented_kalman_filter.h>
#include <string.h>

#include "detail/nonlinear.h"

#define NOMEM datamunge_filter_detail_no_memory
#define BUF datamunge_filter_detail_buf
#define COPY datamunge_filter_detail_copy
#define MATMUL datamunge_filter_detail_matmul
#define ADD datamunge_filter_detail_add

typedef datamunge_filter_UnscentedKalmanFilter ukf;

static const char WHO[] = "UnscentedKalmanFilter";

void datamunge_filter_UnscentedKalmanFilter_free(ukf* f) {
  if (!f) return;
  datamunge_free(f->Q);
  datamunge_free(f->R);
  datamunge_free(f->x);
  datamunge_free(f->P);
  memset(f, 0, sizeof *f);
}

datamunge_status datamunge_filter_UnscentedKalmanFilter_init(datamunge_filter_VectorFunction fn,
                                                             datamunge_filter_VectorFunction hn, const double* Q,
                                                             size_t q_rows, size_t q_cols, const double* R,
                                                             size_t r_rows, size_t r_cols, const double* x0, size_t n,
                                                             const double* P0, size_t p_rows, size_t p_cols,
                                                             double alpha, double beta, double kappa, ukf* out) {
  memset(out, 0, sizeof *out);
  if (q_rows != n || q_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UnscentedKalmanFilter: Q must be n x n where n = x0.size()");
  if (p_rows != n || p_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UnscentedKalmanFilter: P0 must be n x n");
  if (alpha <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "UnscentedKalmanFilter: alpha must be positive");
  ukf k;
  memset(&k, 0, sizeof k);
  k.f = fn;
  k.h = hn;
  k.n = n;
  k.r_rows = r_rows;
  k.r_cols = r_cols;
  k.x_size = n;
  k.alpha = alpha;
  k.beta = beta;
  k.kappa = kappa;
  k.Q = COPY(Q, n * n);
  k.R = COPY(R, r_rows * r_cols);
  k.x = COPY(x0, n);
  k.P = COPY(P0, n * n);
  if (!k.Q || !k.R || !k.x || !k.P) {
    datamunge_filter_UnscentedKalmanFilter_free(&k);
    return NOMEM();
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_UnscentedKalmanFilter_clone(const ukf* src, ukf* out) {
  ukf k = *src;
  memset(out, 0, sizeof *out);
  k.Q = COPY(src->Q, src->n * src->n);
  k.R = COPY(src->R, src->r_rows * src->r_cols);
  k.x = COPY(src->x, src->x_size);
  k.P = COPY(src->P, src->n * src->n);
  if (!k.Q || !k.R || !k.x || !k.P) {
    datamunge_filter_UnscentedKalmanFilter_free(&k);
    return NOMEM();
  }
  *out = k;
  return DATAMUNGE_OK;
}

static double lambda(const ukf* k) { return k->alpha * k->alpha * ((double)k->n + k->kappa) - (double)k->n; }

/** @brief Sigma points of (x, P): 2n + 1 rows of x_size values (row-major). */
static datamunge_status sigma_points(const ukf* k, double** out) {
  const size_t n = k->n, xs = k->x_size, count = 2 * n + 1;
  const double scale = (double)n + lambda(k);
  if (xs < n) return datamunge_filter_detail_ragged(WHO);
  double* scaled = BUF(n * n);
  double* L = BUF(n * n);
  double* pts = BUF(count * xs);
  datamunge_status st = DATAMUNGE_OK;
  if (!scaled || !L || !pts) {
    st = NOMEM();
    goto done;
  }
  /* L = cholesky(P * scale).L */
  if ((st = datamunge_filter_detail_scale(k->P, n, n, scale, scaled)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_filter_detail_cholesky_L(scaled, n, n, L)) != DATAMUNGE_OK) goto done;
  for (size_t p = 0; p < count; ++p)
    if (xs) memcpy(pts + p * xs, k->x, xs * sizeof(double));
  for (size_t i = 0; i < n; ++i) {
    for (size_t r = 0; r < n; ++r) {
      pts[(1 + i) * xs + r] += L[r * n + i];
      pts[(1 + n + i) * xs + r] -= L[r * n + i];
    }
  }
  *out = pts;
  pts = NULL;
done:
  datamunge_free(scaled);
  datamunge_free(L);
  datamunge_free(pts);
  return st;
}

/** @brief Evaluates @p fn at each of @p count points (dim values each) into a row-major
 *         count x *width array, width = length of the first value (later values are read up to
 *         it; a shorter one is an error, where the C++ code read out of bounds). */
static datamunge_status propagate(const datamunge_filter_VectorFunction* fn, const double* pts, size_t count,
                                  size_t dim, double** out, size_t* width) {
  double* all = NULL;
  size_t w = 0;
  for (size_t p = 0; p < count; ++p) {
    double* v = NULL;
    size_t m = 0;
    datamunge_status st = datamunge_filter_detail_eval(fn, pts + p * dim, dim, &v, &m);
    if (st != DATAMUNGE_OK) {
      datamunge_free(all);
      return st;
    }
    if (p == 0) {
      w = m;
      all = BUF(count * w);
      if (!all) {
        datamunge_free(v);
        return NOMEM();
      }
    }
    if (m < w) {
      datamunge_free(v);
      datamunge_free(all);
      return datamunge_filter_detail_ragged(WHO);
    }
    if (w) memcpy(all + p * w, v, w * sizeof(double));
    datamunge_free(v);
  }
  *out = all;
  *width = w;
  return DATAMUNGE_OK;
}

static void weighted_mean(const ukf* k, const double* pts, size_t count, size_t w, double* mean) {
  const double lam = lambda(k);
  const double w0 = lam / ((double)k->n + lam);
  const double wi = 1.0 / (2.0 * ((double)k->n + lam));
  for (size_t d = 0; d < w; ++d) mean[d] = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double wt = (i == 0) ? w0 : wi;
    for (size_t d = 0; d < w; ++d) mean[d] += wt * pts[i * w + d];
  }
}

static void weighted_covariance(const ukf* k, const double* a, const double* am, size_t aw, const double* b,
                                const double* bm, size_t bw, size_t count, double* cov) {
  const double lam = lambda(k);
  const double wc0 = lam / ((double)k->n + lam) + (1.0 - k->alpha * k->alpha + k->beta);
  const double wci = 1.0 / (2.0 * ((double)k->n + lam));
  for (size_t i = 0; i < aw * bw; ++i) cov[i] = 0.0;
  for (size_t i = 0; i < count; ++i) {
    const double wt = (i == 0) ? wc0 : wci;
    for (size_t r = 0; r < aw; ++r) {
      const double da = a[i * aw + r] - am[r];
      for (size_t c = 0; c < bw; ++c) cov[r * bw + c] += wt * da * (b[i * bw + c] - bm[c]);
    }
  }
}

datamunge_status datamunge_filter_UnscentedKalmanFilter_predict(ukf* k) {
  const size_t n = k->n, count = 2 * n + 1;
  double *sigma = NULL, *prop = NULL, *mean = NULL, *cov = NULL, *Pn = NULL;
  size_t w = 0;
  datamunge_status st = sigma_points(k, &sigma);
  if (st != DATAMUNGE_OK) return st;
  if ((st = propagate(&k->f, sigma, count, k->x_size, &prop, &w)) != DATAMUNGE_OK) goto done;
  mean = BUF(w);
  cov = BUF(w * w);
  Pn = BUF(w * w);
  if (!mean || !cov || !Pn) {
    st = NOMEM();
    goto done;
  }
  weighted_mean(k, prop, count, w, mean);
  /* x = weighted_mean(propagated) is committed before P. */
  datamunge_free(k->x);
  k->x = mean;
  k->x_size = w;
  mean = NULL;
  weighted_covariance(k, prop, k->x, w, prop, k->x, w, count, cov);
  if ((st = ADD(cov, w, w, k->Q, n, n, 0, Pn)) != DATAMUNGE_OK) goto done;
  memcpy(k->P, Pn, n * n * sizeof(double));
done:
  datamunge_free(sigma);
  datamunge_free(prop);
  datamunge_free(mean);
  datamunge_free(cov);
  datamunge_free(Pn);
  return st;
}

datamunge_status datamunge_filter_UnscentedKalmanFilter_update(ukf* k, const double* z, size_t z_size) {
  const size_t n = k->n, count = 2 * n + 1, xs = k->x_size;
  double *sigma = NULL, *obs = NULL, *zp = NULL, *cov = NULL, *Pzz = NULL, *Pxz = NULL, *inv = NULL, *K = NULL,
         *innov = NULL, *corr = NULL, *KP = NULL, *Kt = NULL, *KPK = NULL, *Pn = NULL;
  size_t m = 0;
  datamunge_status st = sigma_points(k, &sigma);
  if (st != DATAMUNGE_OK) return st;
  if ((st = propagate(&k->h, sigma, count, xs, &obs, &m)) != DATAMUNGE_OK) goto done;
  zp = BUF(m);
  if (!zp) {
    st = NOMEM();
    goto done;
  }
  weighted_mean(k, obs, count, m, zp);
  if (z_size != m) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "UnscentedKalmanFilter::update: z size must match h(x)'s output size");
    goto done;
  }
  cov = BUF(m * m);
  Pzz = BUF(m * m);
  Pxz = BUF(xs * m);
  inv = BUF(m * m);
  K = BUF(xs * m);
  innov = BUF(m);
  corr = BUF(xs);
  if (!cov || !Pzz || !Pxz || !inv || !K || !innov || !corr) {
    st = NOMEM();
    goto done;
  }
  weighted_covariance(k, obs, zp, m, obs, zp, m, count, cov);
  if ((st = ADD(cov, m, m, k->R, k->r_rows, k->r_cols, 0, Pzz)) != DATAMUNGE_OK) goto done;
  weighted_covariance(k, sigma, k->x, xs, obs, zp, m, count, Pxz);
  /* K = P_xz * lu(P_zz).inverse() */
  if ((st = datamunge_filter_detail_lu_inverse(Pzz, m, m, inv)) != DATAMUNGE_OK) goto done;
  if ((st = MATMUL(Pxz, xs, m, inv, m, m, K)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < z_size; ++i) innov[i] = z[i] - zp[i];
  if ((st = MATMUL(K, xs, m, innov, m, 1, corr)) != DATAMUNGE_OK) goto done;
  KP = BUF(xs * m);
  Kt = BUF(m * xs);
  KPK = BUF(xs * xs);
  Pn = BUF(n * n);
  if (!KP || !Kt || !KPK || !Pn) {
    st = NOMEM();
    goto done;
  }
  /* x += correction is committed before P = P - K * P_zz * K^T. */
  for (size_t i = 0; i < xs; ++i) k->x[i] += corr[i];
  if ((st = MATMUL(K, xs, m, Pzz, m, m, KP)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < xs; ++i)
    for (size_t j = 0; j < m; ++j) Kt[j * xs + i] = K[i * m + j];
  if ((st = MATMUL(KP, xs, m, Kt, m, xs, KPK)) != DATAMUNGE_OK) goto done;
  if ((st = ADD(k->P, n, n, KPK, xs, xs, 1, Pn)) != DATAMUNGE_OK) goto done;
  memcpy(k->P, Pn, n * n * sizeof(double));
done:
  datamunge_free(sigma);
  datamunge_free(obs);
  datamunge_free(zp);
  datamunge_free(cov);
  datamunge_free(Pzz);
  datamunge_free(Pxz);
  datamunge_free(inv);
  datamunge_free(K);
  datamunge_free(innov);
  datamunge_free(corr);
  datamunge_free(KP);
  datamunge_free(Kt);
  datamunge_free(KPK);
  datamunge_free(Pn);
  return st;
}
