/** @file ensemble_kalman_filter.c
 *  @brief Ensemble Kalman filter behind datamunge/filter/ensemble_kalman_filter.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/filter/ensemble_kalman_filter.h>
#include <string.h>

#include "detail/nonlinear.h"

#define NOMEM datamunge_filter_detail_no_memory
#define BUF datamunge_filter_detail_buf
#define COPY datamunge_filter_detail_copy
#define MATMUL datamunge_filter_detail_matmul
#define ADD datamunge_filter_detail_add

typedef datamunge_filter_EnsembleKalmanFilter enkf;

static const char WHO[] = "EnsembleKalmanFilter";

void datamunge_filter_EnsembleKalmanFilter_free(enkf* f) {
  if (!f) return;
  datamunge_free(f->Q);
  datamunge_free(f->R);
  if (f->members)
    for (size_t i = 0; i < f->ensemble_size; ++i) datamunge_free(f->members[i]);
  datamunge_free(f->members);
  datamunge_free(f->member_sizes);
  memset(f, 0, sizeof *f);
}

/** @brief Allocates the member arrays (members zeroed to NULL). */
static datamunge_status alloc_members(enkf* k, size_t count) {
  k->members = (double**)datamunge_alloc(count * sizeof(double*));
  k->member_sizes = (size_t*)datamunge_alloc(count * sizeof(size_t));
  if (!k->members || !k->member_sizes) return NOMEM();
  for (size_t i = 0; i < count; ++i) {
    k->members[i] = NULL;
    k->member_sizes[i] = 0;
  }
  k->ensemble_size = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_init(datamunge_filter_VectorFunction fn,
                                                            datamunge_filter_VectorFunction hn, const double* Q,
                                                            size_t q_rows, size_t q_cols, const double* R,
                                                            size_t r_rows, size_t r_cols, const double* x0, size_t n,
                                                            const double* P0, size_t p_rows, size_t p_cols,
                                                            int ensemble_size, uint32_t seed, enkf* out) {
  memset(out, 0, sizeof *out);
  if (ensemble_size < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EnsembleKalmanFilter: ensemble_size must be at least 2");
  if (q_rows != n || q_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EnsembleKalmanFilter: Q must be n x n where n = x0.size()");
  if (p_rows != n || p_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "EnsembleKalmanFilter: P0 must be n x n");
  enkf k;
  memset(&k, 0, sizeof k);
  k.f = fn;
  k.h = hn;
  k.n = n;
  k.r_rows = r_rows;
  k.r_cols = r_cols;
  datamunge_random_MersenneTwister32_seed(&k.rng, seed);
  double *L0 = BUF(n * n), *z = BUF(n), *noise = BUF(n);
  datamunge_status st = DATAMUNGE_OK;
  k.Q = COPY(Q, n * n);
  k.R = COPY(R, r_rows * r_cols);
  if (!L0 || !z || !noise || !k.Q || !k.R) {
    st = NOMEM();
    goto fail;
  }
  if ((st = alloc_members(&k, (size_t)ensemble_size)) != DATAMUNGE_OK) goto fail;
  if ((st = datamunge_filter_detail_cholesky_L(P0, n, n, L0)) != DATAMUNGE_OK) goto fail;
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k.rng);
    for (size_t e = 0; e < k.ensemble_size; ++e) {
      double* member = COPY(x0, n);
      if (!member) {
        st = NOMEM();
        goto fail;
      }
      k.members[e] = member;
      k.member_sizes[e] = n;
      if ((st = datamunge_filter_detail_normals(&src, z, n)) != DATAMUNGE_OK) goto fail;
      if ((st = MATMUL(L0, n, n, z, n, 1, noise)) != DATAMUNGE_OK) goto fail;
      for (size_t i = 0; i < n; ++i) member[i] += noise[i];
    }
  }
  datamunge_free(L0);
  datamunge_free(z);
  datamunge_free(noise);
  *out = k;
  return DATAMUNGE_OK;
fail:
  datamunge_free(L0);
  datamunge_free(z);
  datamunge_free(noise);
  datamunge_filter_EnsembleKalmanFilter_free(&k);
  return st;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_clone(const enkf* src, enkf* out) {
  enkf k = *src;
  memset(out, 0, sizeof *out);
  k.members = NULL;
  k.member_sizes = NULL;
  k.ensemble_size = 0;
  k.Q = COPY(src->Q, src->n * src->n);
  k.R = COPY(src->R, src->r_rows * src->r_cols);
  if (!k.Q || !k.R || alloc_members(&k, src->ensemble_size) != DATAMUNGE_OK) {
    datamunge_filter_EnsembleKalmanFilter_free(&k);
    return NOMEM();
  }
  for (size_t e = 0; e < k.ensemble_size; ++e) {
    k.members[e] = COPY(src->members[e], src->member_sizes[e]);
    k.member_sizes[e] = src->member_sizes[e];
    if (!k.members[e]) {
      datamunge_filter_EnsembleKalmanFilter_free(&k);
      return NOMEM();
    }
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_predict(enkf* k) {
  const size_t n = k->n;
  double *L = BUF(n * n), *z = NULL, *noise = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!L) return NOMEM();
  if ((st = datamunge_filter_detail_cholesky_L(k->Q, n, n, L)) != DATAMUNGE_OK) goto done;
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k->rng);
    for (size_t e = 0; e < k->ensemble_size; ++e) {
      double* v = NULL;
      size_t m = 0;
      if ((st = datamunge_filter_detail_eval(&k->f, k->members[e], k->member_sizes[e], &v, &m)) != DATAMUNGE_OK)
        goto done;
      /* member = f(member) is committed before its noise. */
      datamunge_free(k->members[e]);
      k->members[e] = v;
      k->member_sizes[e] = m;
      datamunge_free(z);
      datamunge_free(noise);
      z = BUF(m);
      noise = BUF(n);
      if (!z || !noise) {
        st = NOMEM();
        goto done;
      }
      if ((st = datamunge_filter_detail_normals(&src, z, m)) != DATAMUNGE_OK) goto done;
      if ((st = MATMUL(L, n, n, z, m, 1, noise)) != DATAMUNGE_OK) goto done;
      for (size_t i = 0; i < m; ++i) v[i] += noise[i];
    }
  }
done:
  datamunge_free(L);
  datamunge_free(z);
  datamunge_free(noise);
  return st;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_update(enkf* k, const double* z, size_t z_size) {
  const size_t N = k->ensemble_size, n = k->member_sizes[0];
  double** obs = (double**)datamunge_alloc(N * sizeof(double*));
  size_t* obs_sizes = (size_t*)datamunge_alloc(N * sizeof(size_t));
  double *xm = NULL, *ym = NULL, *Pxy = NULL, *Pyy = NULL, *S = NULL, *inv = NULL, *K = NULL, *Lr = NULL,
         *noise = NULL, *pert = NULL, *innov = NULL, *corr = NULL;
  size_t m = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!obs || !obs_sizes) {
    datamunge_free(obs);
    datamunge_free(obs_sizes);
    return NOMEM();
  }
  for (size_t i = 0; i < N; ++i) obs[i] = NULL;
  for (size_t i = 0; i < N; ++i)
    if ((st = datamunge_filter_detail_eval(&k->h, k->members[i], k->member_sizes[i], &obs[i], &obs_sizes[i])) !=
        DATAMUNGE_OK)
      goto done;
  m = obs_sizes[0];
  if (z_size != m) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "EnsembleKalmanFilter::update: z size must match h(x)'s output size");
    goto done;
  }
  for (size_t i = 0; i < N; ++i)
    if (k->member_sizes[i] < n || obs_sizes[i] < m) {
      st = datamunge_filter_detail_ragged(WHO);
      goto done;
    }
  xm = datamunge_filter_detail_zeros(n);
  ym = datamunge_filter_detail_zeros(m);
  Pxy = datamunge_filter_detail_zeros(n * m);
  Pyy = datamunge_filter_detail_zeros(m * m);
  S = BUF(m * m);
  inv = BUF(m * m);
  K = BUF(n * m);
  Lr = BUF(k->r_rows * k->r_rows);
  noise = BUF(m);
  pert = BUF(m);
  innov = BUF(m);
  corr = BUF(n);
  if (!xm || !ym || !Pxy || !Pyy || !S || !inv || !K || !Lr || !noise || !pert || !innov || !corr) {
    st = NOMEM();
    goto done;
  }
  for (size_t i = 0; i < N; ++i) {
    for (size_t d = 0; d < n; ++d) xm[d] += k->members[i][d];
    for (size_t d = 0; d < m; ++d) ym[d] += obs[i][d];
  }
  for (size_t d = 0; d < n; ++d) xm[d] /= (double)N;
  for (size_t d = 0; d < m; ++d) ym[d] /= (double)N;
  for (size_t i = 0; i < N; ++i) {
    for (size_t r = 0; r < n; ++r) {
      const double dx = k->members[i][r] - xm[r];
      for (size_t c = 0; c < m; ++c) Pxy[r * m + c] += dx * (obs[i][c] - ym[c]);
    }
    for (size_t r = 0; r < m; ++r) {
      const double dyr = obs[i][r] - ym[r];
      for (size_t c = 0; c < m; ++c) Pyy[r * m + c] += dyr * (obs[i][c] - ym[c]);
    }
  }
  {
    const double denom = (double)(N - 1);
    if ((st = datamunge_filter_detail_scale(Pxy, n, m, 1.0 / denom, Pxy)) != DATAMUNGE_OK) goto done;
    if ((st = datamunge_filter_detail_scale(Pyy, m, m, 1.0 / denom, Pyy)) != DATAMUNGE_OK) goto done;
  }
  if ((st = ADD(Pyy, m, m, k->R, k->r_rows, k->r_cols, 0, S)) != DATAMUNGE_OK) goto done;
  /* K = P_xy * lu(P_yy).inverse() */
  if ((st = datamunge_filter_detail_lu_inverse(S, m, m, inv)) != DATAMUNGE_OK) goto done;
  if ((st = MATMUL(Pxy, n, m, inv, m, m, K)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_filter_detail_cholesky_L(k->R, k->r_rows, k->r_cols, Lr)) != DATAMUNGE_OK) goto done;
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k->rng);
    for (size_t i = 0; i < N; ++i) {
      if ((st = datamunge_filter_detail_normals(&src, noise, m)) != DATAMUNGE_OK) goto done;
      if ((st = MATMUL(Lr, k->r_rows, k->r_rows, noise, m, 1, pert)) != DATAMUNGE_OK) goto done;
      for (size_t d = 0; d < m; ++d) innov[d] = (z[d] + pert[d]) - obs[i][d];
      if ((st = MATMUL(K, n, m, innov, m, 1, corr)) != DATAMUNGE_OK) goto done;
      for (size_t d = 0; d < n; ++d) k->members[i][d] += corr[d];
    }
  }
done:
  for (size_t i = 0; i < N; ++i) datamunge_free(obs[i]);
  datamunge_free(obs);
  datamunge_free(obs_sizes);
  datamunge_free(xm);
  datamunge_free(ym);
  datamunge_free(Pxy);
  datamunge_free(Pyy);
  datamunge_free(S);
  datamunge_free(inv);
  datamunge_free(K);
  datamunge_free(Lr);
  datamunge_free(noise);
  datamunge_free(pert);
  datamunge_free(innov);
  datamunge_free(corr);
  return st;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_state(const enkf* k, double* out) {
  const size_t n = k->member_sizes[0];
  for (size_t e = 0; e < k->ensemble_size; ++e)
    if (k->member_sizes[e] < n) return datamunge_filter_detail_ragged(WHO);
  for (size_t d = 0; d < n; ++d) out[d] = 0.0;
  for (size_t e = 0; e < k->ensemble_size; ++e)
    for (size_t d = 0; d < n; ++d) out[d] += k->members[e][d];
  for (size_t d = 0; d < n; ++d) out[d] /= (double)k->ensemble_size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_EnsembleKalmanFilter_covariance(const enkf* k, double* out) {
  const size_t n = k->member_sizes[0];
  double* mean = BUF(n);
  if (!mean) return NOMEM();
  datamunge_status st = datamunge_filter_EnsembleKalmanFilter_state(k, mean);
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n * n; ++i) out[i] = 0.0;
    for (size_t e = 0; e < k->ensemble_size; ++e) {
      const double* member = k->members[e];
      for (size_t r = 0; r < n; ++r) {
        const double dr = member[r] - mean[r];
        for (size_t c = 0; c < n; ++c) out[r * n + c] += dr * (member[c] - mean[c]);
      }
    }
    st = datamunge_filter_detail_scale(out, n, n, 1.0 / (double)(k->ensemble_size - 1), out);
  }
  datamunge_free(mean);
  return st;
}
