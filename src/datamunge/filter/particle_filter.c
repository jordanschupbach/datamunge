/** @file particle_filter.c
 *  @brief Bootstrap particle filter behind datamunge/filter/particle_filter.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/filter/particle_filter.h>
#include <math.h>
#include <string.h>

#include "detail/nonlinear.h"

#define NOMEM datamunge_filter_detail_no_memory
#define BUF datamunge_filter_detail_buf
#define COPY datamunge_filter_detail_copy
#define MATMUL datamunge_filter_detail_matmul

typedef datamunge_filter_ParticleFilter pf;

static const char WHO[] = "ParticleFilter";

static void free_set(double** p, size_t* sizes, size_t count) {
  if (p)
    for (size_t i = 0; i < count; ++i) datamunge_free(p[i]);
  datamunge_free(p);
  datamunge_free(sizes);
}

void datamunge_filter_ParticleFilter_free(pf* f) {
  if (!f) return;
  datamunge_free(f->Q);
  datamunge_free(f->R);
  free_set(f->particles, f->particle_sizes, f->count);
  free_set(f->weighted_particles, f->weighted_particle_sizes, f->count);
  datamunge_free(f->weights);
  datamunge_free(f->weighted_weights);
  memset(f, 0, sizeof *f);
}

/** @brief A set of @p count NULL particles. */
static datamunge_status new_set(size_t count, double*** p, size_t** sizes) {
  *p = (double**)datamunge_alloc(count * sizeof(double*));
  *sizes = (size_t*)datamunge_alloc(count * sizeof(size_t));
  if (!*p || !*sizes) {
    datamunge_free(*p);
    datamunge_free(*sizes);
    *p = NULL;
    *sizes = NULL;
    return NOMEM();
  }
  for (size_t i = 0; i < count; ++i) {
    (*p)[i] = NULL;
    (*sizes)[i] = 0;
  }
  return DATAMUNGE_OK;
}

/** @brief Deep copy of a particle set. */
static datamunge_status copy_set(double* const* src, const size_t* src_sizes, size_t count, double*** p,
                                 size_t** sizes) {
  DATAMUNGE_TRY(new_set(count, p, sizes));
  for (size_t i = 0; i < count; ++i) {
    (*p)[i] = COPY(src[i], src_sizes[i]);
    (*sizes)[i] = src_sizes[i];
    if (!(*p)[i]) {
      free_set(*p, *sizes, count);
      *p = NULL;
      *sizes = NULL;
      return NOMEM();
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ParticleFilter_init(datamunge_filter_VectorFunction fn,
                                                      datamunge_filter_VectorFunction hn, const double* Q, size_t q_rows,
                                                      size_t q_cols, const double* R, size_t r_rows, size_t r_cols,
                                                      const double* x0, size_t n, const double* P0, size_t p_rows,
                                                      size_t p_cols, int num_particles, uint32_t seed, pf* out) {
  memset(out, 0, sizeof *out);
  if (num_particles < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParticleFilter: num_particles must be at least 2");
  if (q_rows != n || q_cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParticleFilter: Q must be n x n where n = x0.size()");
  if (p_rows != n || p_cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParticleFilter: P0 must be n x n");
  pf k;
  memset(&k, 0, sizeof k);
  k.f = fn;
  k.h = hn;
  k.n = n;
  k.r_rows = r_rows;
  k.r_cols = r_cols;
  datamunge_random_MersenneTwister32_seed(&k.rng, seed);
  double *L0 = BUF(n * n), *z = BUF(n), *noise = BUF(n);
  datamunge_status st = DATAMUNGE_OK;
  const size_t count = (size_t)num_particles;
  k.Q = COPY(Q, n * n);
  k.R = COPY(R, r_rows * r_cols);
  k.weights = BUF(count);
  if (!L0 || !z || !noise || !k.Q || !k.R || !k.weights) {
    st = NOMEM();
    goto fail;
  }
  if ((st = new_set(count, &k.particles, &k.particle_sizes)) != DATAMUNGE_OK) goto fail;
  k.count = count;
  if ((st = datamunge_filter_detail_cholesky_L(P0, n, n, L0)) != DATAMUNGE_OK) goto fail;
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k.rng);
    for (size_t e = 0; e < count; ++e) {
      double* p = COPY(x0, n);
      if (!p) {
        st = NOMEM();
        goto fail;
      }
      k.particles[e] = p;
      k.particle_sizes[e] = n;
      if ((st = datamunge_filter_detail_normals(&src, z, n)) != DATAMUNGE_OK) goto fail;
      if ((st = MATMUL(L0, n, n, z, n, 1, noise)) != DATAMUNGE_OK) goto fail;
      for (size_t i = 0; i < n; ++i) p[i] += noise[i];
    }
  }
  for (size_t e = 0; e < count; ++e) k.weights[e] = 1.0 / (double)count;
  datamunge_free(L0);
  datamunge_free(z);
  datamunge_free(noise);
  *out = k;
  return DATAMUNGE_OK;
fail:
  datamunge_free(L0);
  datamunge_free(z);
  datamunge_free(noise);
  datamunge_filter_ParticleFilter_free(&k);
  return st;
}

datamunge_status datamunge_filter_ParticleFilter_clone(const pf* src, pf* out) {
  pf k = *src;
  memset(out, 0, sizeof *out);
  k.particles = k.weighted_particles = NULL;
  k.particle_sizes = k.weighted_particle_sizes = NULL;
  k.Q = COPY(src->Q, src->n * src->n);
  k.R = COPY(src->R, src->r_rows * src->r_cols);
  k.weights = COPY(src->weights, src->count);
  k.weighted_weights = src->weighted_weights ? COPY(src->weighted_weights, src->count) : NULL;
  if (!k.Q || !k.R || !k.weights || (src->weighted_weights && !k.weighted_weights) ||
      copy_set(src->particles, src->particle_sizes, src->count, &k.particles, &k.particle_sizes) != DATAMUNGE_OK ||
      (src->weighted_particles &&
       copy_set(src->weighted_particles, src->weighted_particle_sizes, src->count, &k.weighted_particles,
                &k.weighted_particle_sizes) != DATAMUNGE_OK)) {
    datamunge_filter_ParticleFilter_free(&k);
    return NOMEM();
  }
  *out = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ParticleFilter_predict(pf* k) {
  const size_t n = k->n;
  double *L = BUF(n * n), *z = NULL, *noise = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!L) return NOMEM();
  if ((st = datamunge_filter_detail_cholesky_L(k->Q, n, n, L)) != DATAMUNGE_OK) goto done;
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k->rng);
    for (size_t e = 0; e < k->count; ++e) {
      double* v = NULL;
      size_t m = 0;
      if ((st = datamunge_filter_detail_eval(&k->f, k->particles[e], k->particle_sizes[e], &v, &m)) != DATAMUNGE_OK)
        goto done;
      /* p = f(p) is committed before its noise. */
      datamunge_free(k->particles[e]);
      k->particles[e] = v;
      k->particle_sizes[e] = m;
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

/** @brief Index drawn with probability proportional to @p weights: the first i whose running sum
 *         exceeds uniform01() * total (the last index if none does). Replaces
 *         std::discrete_distribution. */
static datamunge_status roulette(datamunge_random_Source* rng, const double* weights, size_t size, size_t* out) {
  double total = 0.0, u = 0.0, acc = 0.0;
  for (size_t i = 0; i < size; ++i) total += weights[i];
  DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
  u *= total;
  for (size_t i = 0; i < size; ++i) {
    acc += weights[i];
    if (u < acc) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  *out = size - 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ParticleFilter_update(pf* k, const double* z, size_t z_size) {
  const size_t N = k->count, rr = k->r_rows;
  double *Rinv = BUF(rr * rr), *lw = BUF(N), *res = BUF(z_size), *wres = BUF(rr), *w = BUF(N), *ww = NULL;
  double** wp = NULL;
  size_t* wps = NULL;
  double** rs = NULL;
  size_t* rss = NULL;
  size_t* pick = (size_t*)datamunge_alloc(N * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  if (!Rinv || !lw || !res || !wres || !w || !pick) {
    st = NOMEM();
    goto done;
  }
  if ((st = datamunge_filter_detail_lu_inverse(k->R, rr, k->r_cols, Rinv)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < N; ++i) {
    double* pred = NULL;
    size_t m = 0;
    if ((st = datamunge_filter_detail_eval(&k->h, k->particles[i], k->particle_sizes[i], &pred, &m)) != DATAMUNGE_OK)
      goto done;
    if (m != z_size) {
      datamunge_free(pred);
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ParticleFilter::update: z size must match h(x)'s output size");
      goto done;
    }
    for (size_t d = 0; d < z_size; ++d) res[d] = z[d] - pred[d];
    datamunge_free(pred);
    if ((st = MATMUL(Rinv, rr, rr, res, z_size, 1, wres)) != DATAMUNGE_OK) goto done;
    double quad = 0.0;
    for (size_t d = 0; d < z_size; ++d) quad += res[d] * wres[d];
    lw[i] = log(k->weights[i]) - 0.5 * quad;
  }
  {
    /* std::max_element: the first largest under operator<. */
    double max_lw = lw[0];
    for (size_t i = 1; i < N; ++i)
      if (max_lw < lw[i]) max_lw = lw[i];
    double sum = 0.0;
    for (size_t i = 0; i < N; ++i) {
      w[i] = exp(lw[i] - max_lw);
      sum += w[i];
    }
    for (size_t i = 0; i < N; ++i) w[i] /= sum;
  }
  /* Resample from the normalized weights (one source for the whole resampling). */
  {
    datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&k->rng);
    for (size_t i = 0; i < N; ++i)
      if ((st = roulette(&src, w, N, &pick[i])) != DATAMUNGE_OK) goto done;
  }
  ww = COPY(w, N);
  if (!ww || copy_set(k->particles, k->particle_sizes, N, &wp, &wps) != DATAMUNGE_OK ||
      new_set(N, &rs, &rss) != DATAMUNGE_OK) {
    st = NOMEM();
    goto done;
  }
  for (size_t i = 0; i < N; ++i) {
    rs[i] = COPY(k->particles[pick[i]], k->particle_sizes[pick[i]]);
    rss[i] = k->particle_sizes[pick[i]];
    if (!rs[i]) {
      st = NOMEM();
      goto done;
    }
  }
  /* Commit. */
  free_set(k->weighted_particles, k->weighted_particle_sizes, N);
  k->weighted_particles = wp;
  k->weighted_particle_sizes = wps;
  wp = NULL;
  wps = NULL;
  datamunge_free(k->weighted_weights);
  k->weighted_weights = ww;
  ww = NULL;
  free_set(k->particles, k->particle_sizes, N);
  k->particles = rs;
  k->particle_sizes = rss;
  rs = NULL;
  rss = NULL;
  for (size_t i = 0; i < N; ++i) k->weights[i] = 1.0 / (double)N;
done:
  datamunge_free(Rinv);
  datamunge_free(lw);
  datamunge_free(res);
  datamunge_free(wres);
  datamunge_free(w);
  datamunge_free(ww);
  datamunge_free(pick);
  free_set(wp, wps, wp ? N : 0);
  free_set(rs, rss, rs ? N : 0);
  return st;
}

double datamunge_filter_ParticleFilter_effective_sample_size(const pf* k) {
  if (!k->weighted_weights) return (double)k->count;
  double s = 0;
  for (size_t i = 0; i < k->count; ++i) s += k->weighted_weights[i] * k->weighted_weights[i];
  return 1.0 / s;
}

datamunge_status datamunge_filter_ParticleFilter_state(const pf* k, double* out) {
  const size_t n = k->particle_sizes[0];
  for (size_t i = 0; i < k->count; ++i)
    if (k->particle_sizes[i] < n) return datamunge_filter_detail_ragged(WHO);
  for (size_t d = 0; d < n; ++d) out[d] = 0.0;
  for (size_t i = 0; i < k->count; ++i)
    for (size_t d = 0; d < n; ++d) out[d] += k->weights[i] * k->particles[i][d];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_ParticleFilter_covariance(const pf* k, double* out) {
  const size_t n = k->particle_sizes[0];
  double* mean = BUF(n);
  if (!mean) return NOMEM();
  datamunge_status st = datamunge_filter_ParticleFilter_state(k, mean);
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n * n; ++i) out[i] = 0.0;
    for (size_t i = 0; i < k->count; ++i) {
      const double* p = k->particles[i];
      for (size_t r = 0; r < n; ++r) {
        const double dr = p[r] - mean[r];
        for (size_t c = 0; c < n; ++c) out[r * n + c] += k->weights[i] * dr * (p[c] - mean[c]);
      }
    }
  }
  datamunge_free(mean);
  return st;
}
