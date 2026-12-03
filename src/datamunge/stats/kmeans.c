/** @file kmeans.c
 *  @brief Lloyd's algorithm with k-means++ restarts behind datamunge/stats/kmeans.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/kmeans.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "KMeans: out of memory"); }

datamunge_stats_KMeansOptions datamunge_stats_kmeans_defaults(void) {
  datamunge_stats_KMeansOptions o = {8, 300, 10, 1e-4, 42};
  return o;
}

void datamunge_stats_KMeansResult_free(datamunge_stats_KMeansResult* r) {
  if (!r) return;
  datamunge_free(r->centers);
  datamunge_free(r->labels);
  memset(r, 0, sizeof *r);
}

/** @brief Squared distance between row @p i of x (row-major, width d) and center @p c. */
static double squared_distance(const double* x, size_t i, const double* centers, size_t c, size_t d) {
  double s = 0.0;
  for (size_t j = 0; j < d; ++j) {
    const double diff = x[i * d + j] - centers[c * d + j];
    s += diff * diff;
  }
  return s;
}

static size_t nearest_center(const double* x, size_t i, const double* centers, size_t k, size_t d, double* dist) {
  size_t best = 0;
  double best_dist = squared_distance(x, i, centers, 0, d);
  for (size_t c = 1; c < k; ++c) {
    const double v = squared_distance(x, i, centers, c, d);
    if (v < best_dist) {
      best_dist = v;
      best = c;
    }
  }
  *dist = best_dist;
  return best;
}

/** @brief k-means++ seeding into @p centers (k x d); @p min_dist is n scratch. */
static datamunge_status plus_plus(const double* x, size_t n, size_t d, size_t k, datamunge_random_Source* src,
                                  double* centers, double* min_dist) {
  memset(centers, 0, k * d * sizeof(double));
  uint64_t first = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, (uint64_t)(n - 1), &first));
  for (size_t j = 0; j < d; ++j) centers[j] = x[(size_t)first * d + j];
  for (size_t i = 0; i < n; ++i) min_dist[i] = DBL_MAX;
  for (size_t c = 1; c < k; ++c) {
    for (size_t i = 0; i < n; ++i) {
      double d2 = 0.0;
      for (size_t j = 0; j < d; ++j) {
        const double diff = x[i * d + j] - centers[(c - 1) * d + j];
        d2 += diff * diff;
      }
      if (d2 < min_dist[i]) min_dist[i] = d2;
    }
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) total += min_dist[i];
    if (total <= 0.0) {
      uint64_t next = 0;
      DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, (uint64_t)(n - 1), &next));
      for (size_t j = 0; j < d; ++j) centers[c * d + j] = x[(size_t)next * d + j];
      continue;
    }
    double target = 0.0;
    if (isfinite(total)) {
      DATAMUNGE_TRY(datamunge_random_uniform(src, 0.0, total, &target));
    } else { /* infinite or NaN mass: scale a unit draw (the sampler needs finite bounds) */
      double u = 0.0;
      DATAMUNGE_TRY(datamunge_random_uniform01(src, &u));
      target = total * u;
    }
    size_t chosen = n - 1;
    for (size_t i = 0; i < n; ++i) {
      if (target <= min_dist[i]) {
        chosen = i;
        break;
      }
      target -= min_dist[i];
    }
    for (size_t j = 0; j < d; ++j) centers[c * d + j] = x[chosen * d + j];
  }
  return DATAMUNGE_OK;
}

/** @brief One Lloyd run from @p centers (updated in place); @p nc (k x d) and @p counts (k) are scratch. */
static void lloyd(const double* x, size_t n, size_t d, size_t k, size_t max_iterations, double tolerance,
                  double* centers, double* nc, size_t* counts, size_t* labels, double* inertia, size_t* iterations) {
  size_t iter = 0;
  for (; iter < max_iterations; ++iter) {
    double dist = 0.0;
    for (size_t i = 0; i < n; ++i) labels[i] = nearest_center(x, i, centers, k, d, &dist);
    memset(nc, 0, k * d * sizeof(double));
    memset(counts, 0, k * sizeof(size_t));
    for (size_t i = 0; i < n; ++i) {
      const size_t c = labels[i];
      ++counts[c];
      for (size_t j = 0; j < d; ++j) nc[c * d + j] += x[i * d + j];
    }
    for (size_t c = 0; c < k; ++c) {
      if (counts[c] == 0) {
        size_t farthest = 0;
        double farthest_dist = -1.0;
        for (size_t i = 0; i < n; ++i) {
          nearest_center(x, i, centers, k, d, &dist);
          if (dist > farthest_dist) {
            farthest_dist = dist;
            farthest = i;
          }
        }
        for (size_t j = 0; j < d; ++j) nc[c * d + j] = x[farthest * d + j];
      } else {
        for (size_t j = 0; j < d; ++j) nc[c * d + j] /= (double)counts[c];
      }
    }
    double max_shift = 0.0;
    for (size_t c = 0; c < k; ++c) {
      double shift_sq = 0.0;
      for (size_t j = 0; j < d; ++j) {
        const double diff = nc[c * d + j] - centers[c * d + j];
        shift_sq += diff * diff;
      }
      const double s = sqrt(shift_sq);
      max_shift = max_shift < s ? s : max_shift; /* std::max(max_shift, s) */
    }
    memcpy(centers, nc, k * d * sizeof(double));
    if (max_shift < tolerance) {
      ++iter;
      break;
    }
  }
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    double dist = 0.0;
    labels[i] = nearest_center(x, i, centers, k, d, &dist);
    total += dist;
  }
  *inertia = total;
  *iterations = iter;
}

datamunge_status datamunge_stats_kmeans_check(size_t features, const datamunge_stats_KMeansOptions* o) {
  if (features == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KMeans: feature_columns must not be empty");
  if (o->n_clusters == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KMeans: n_clusters must be at least 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_kmeans_fit(const double* const* values, const uint8_t* const* valid, size_t d,
                                            size_t nrows, const datamunge_stats_KMeansOptions* o,
                                            datamunge_stats_KMeansResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_stats_kmeans_check(d, o));
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    int ok = 1;
    for (size_t j = 0; ok && j < d; ++j)
      if (valid && valid[j] && !valid[j][i]) ok = 0;
    n += (size_t)ok;
  }
  const size_t k = o->n_clusters;
  if (n < k)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KMeans: fewer complete observations than n_clusters");
  if (d > SIZE_MAX / sizeof(double) / n || d > SIZE_MAX / sizeof(double) / k) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  double* x = (double*)datamunge_alloc(n * d * sizeof(double));
  double* cur = (double*)datamunge_alloc(k * d * sizeof(double));
  double* best = (double*)datamunge_alloc(k * d * sizeof(double));
  double* nc = (double*)datamunge_alloc(k * d * sizeof(double));
  double* min_dist = (double*)datamunge_alloc(n * sizeof(double));
  size_t* counts = (size_t*)datamunge_alloc(k * sizeof(size_t));
  size_t* labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* best_labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!x || !cur || !best || !nc || !min_dist || !counts || !labels || !best_labels) {
    st = no_memory();
    goto done;
  }
  {
    size_t r = 0;
    for (size_t i = 0; i < nrows; ++i) {
      int ok = 1;
      for (size_t j = 0; ok && j < d; ++j)
        if (valid && valid[j] && !valid[j][i]) ok = 0;
      if (!ok) continue;
      for (size_t j = 0; j < d; ++j) x[r * d + j] = values[j][i];
      ++r;
    }
  }
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, o->seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&rng);
  int have_best = 0;
  double best_inertia = 0.0;
  size_t best_iterations = 0;
  for (size_t init = 0; init < o->n_init; ++init) {
    if ((st = plus_plus(x, n, d, k, &src, cur, min_dist)) != DATAMUNGE_OK) goto done;
    double inertia = 0.0;
    size_t iterations = 0;
    lloyd(x, n, d, k, o->max_iterations, o->tolerance, cur, nc, counts, labels, &inertia, &iterations);
    if (!have_best || inertia < best_inertia) {
      double* t = best;
      best = cur;
      cur = t;
      size_t* tl = best_labels;
      best_labels = labels;
      labels = tl;
      best_inertia = inertia;
      best_iterations = iterations;
      have_best = 1;
    }
  }
  out->observations = n;
  if (have_best) {
    out->centers = best;
    out->center_rows = k;
    out->center_cols = d;
    out->labels = best_labels;
    out->label_count = n;
    out->inertia = best_inertia;
    out->iterations = best_iterations;
    best = NULL;
    best_labels = NULL;
  }
done:
  datamunge_free(x);
  datamunge_free(cur);
  datamunge_free(best);
  datamunge_free(nc);
  datamunge_free(min_dist);
  datamunge_free(counts);
  datamunge_free(labels);
  datamunge_free(best_labels);
  if (st != DATAMUNGE_OK) datamunge_stats_KMeansResult_free(out);
  return st;
}

datamunge_status datamunge_stats_kmeans_predict(datamunge_cmat_f64 centers, datamunge_cmat_f64 x, size_t* out) {
  if (x.rows != 0 && (centers.rows == 0 || centers.cols != x.cols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KMeans::predict: centers and data shapes do not match");
  for (size_t i = 0; i < x.rows; ++i) {
    size_t best = 0;
    double best_dist = 0.0;
    for (size_t c = 0; c < centers.rows; ++c) {
      double s = 0.0;
      for (size_t j = 0; j < x.cols; ++j) {
        const double diff = x.data[(ptrdiff_t)i * x.row_stride + (ptrdiff_t)j * x.col_stride] -
                            centers.data[(ptrdiff_t)c * centers.row_stride + (ptrdiff_t)j * centers.col_stride];
        s += diff * diff;
      }
      if (c == 0 || s < best_dist) {
        best_dist = s;
        best = c;
      }
    }
    out[i] = best;
  }
  return DATAMUNGE_OK;
}
