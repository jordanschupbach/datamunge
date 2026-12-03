/** @file spatial_autocorrelation.c
 *  @brief Neighbour weights, weight constants and Moran/Geary moments and permutation tests.
 */
#include <datamunge/stats/spatial_autocorrelation.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief Element (i, j) of a matrix view. */
#define SA_AT(m, i, j) datamunge_cmat_f64_get((m), (i), (j))

/** @brief Allocates @p count doubles (NO_MEMORY on failure or overflow). */
static datamunge_status sa_alloc(size_t count, size_t size, void** out) {
  *out = NULL;
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "spatial autocorrelation: out of memory");
  *out = datamunge_alloc(count * size);
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "spatial autocorrelation: out of memory");
  return DATAMUNGE_OK;
}

/** @brief Euclidean distance between two rows. */
static double sa_distance(datamunge_cmat_f64 c, size_t i, size_t j) {
  double s = 0;
  for (size_t a = 0; a < c.cols; ++a) s += (SA_AT(c, i, a) - SA_AT(c, j, a)) * (SA_AT(c, i, a) - SA_AT(c, j, a));
  return sqrt(s);
}

/** @brief Rejects empty or nonfinite coordinates. */
static datamunge_status sa_check_coordinates(datamunge_cmat_f64 c, const char* who) {
  int ok = c.rows != 0 && c.cols != 0;
  for (size_t i = 0; ok && i < c.rows; ++i)
    for (size_t j = 0; ok && j < c.cols; ++j) ok = isfinite(SA_AT(c, i, j));
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: coordinates must be finite and nonempty", who);
  return DATAMUNGE_OK;
}

/** @brief Whether every element of a matrix is finite. */
static int sa_finite_matrix(datamunge_cmat_f64 m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j)
      if (!isfinite(SA_AT(m, i, j))) return 0;
  return 1;
}

/** @brief Whether every value is finite. */
static int sa_finite(const double* x, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return 0;
  return 1;
}

/** @brief Weight constants of Cliff and Ord. */
typedef struct sa_WeightConstants {
  double s0; /**< Sum of weights. */
  double s1; /**< Half the sum of (w_ij + w_ji)^2. */
  double s2; /**< Sum of (row sum + column sum)^2. */
} sa_WeightConstants;

/** @brief Validates the inputs of a global test and computes the weight constants. */
static datamunge_status sa_validate(const double* x, size_t n, datamunge_cmat_f64 w, sa_WeightConstants* k) {
  if (n < 4 || w.rows != n || w.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "spatial autocorrelation: need four or more values and an n-by-n weight matrix");
  if (!sa_finite(x, n) || !sa_finite_matrix(w))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial autocorrelation: values and weights must be finite");
  double* sums = NULL;
  DATAMUNGE_TRY(sa_alloc(2 * n, sizeof(double), (void**)&sums));
  double *rows = sums, *cols = sums + n;
  for (size_t i = 0; i < 2 * n; ++i) sums[i] = 0.0;
  k->s0 = k->s1 = k->s2 = 0;
  for (size_t i = 0; i < n; ++i) {
    if (SA_AT(w, i, i) != 0) {
      datamunge_free(sums);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial autocorrelation: the weight diagonal must be zero");
    }
    for (size_t j = 0; j < n; ++j) {
      k->s0 += SA_AT(w, i, j);
      k->s1 += 0.5 * (SA_AT(w, i, j) + SA_AT(w, j, i)) * (SA_AT(w, i, j) + SA_AT(w, j, i));
      rows[i] += SA_AT(w, i, j);
      cols[j] += SA_AT(w, i, j);
    }
  }
  for (size_t i = 0; i < n; ++i) k->s2 += (rows[i] + cols[i]) * (rows[i] + cols[i]);
  datamunge_free(sums);
  if (!(k->s0 != 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial autocorrelation: weights sum to zero");
  return DATAMUNGE_OK;
}

/** @brief Moran's I of centred values z. */
static double sa_moran_statistic(const double* z, size_t n, datamunge_cmat_f64 w, double s0, double zz) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    double lag = 0;
    for (size_t j = 0; j < n; ++j) lag += SA_AT(w, i, j) * z[j];
    s += z[i] * lag;
  }
  return (double)n / s0 * s / zz;
}

/** @brief Geary's C of values x. */
static double sa_geary_statistic(const double* x, size_t n, datamunge_cmat_f64 w, double s0, double zz) {
  double s = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (SA_AT(w, i, j) != 0) s += SA_AT(w, i, j) * (x[i] - x[j]) * (x[i] - x[j]);
  return ((double)n - 1) * s / (2 * s0 * zz);
}

/** @brief Upper standard normal tail P(Z > z). */
static double sa_upper(double z) { return 0.5 * erfc(z / sqrt(2.0)); }

/** @brief Normal p-value for a deviate signed towards positive autocorrelation. */
static double sa_normal_p(double z, datamunge_stats_SpatialAlternative alt) {
  switch (alt) {
  case DATAMUNGE_STATS_SPATIAL_POSITIVE:
    return sa_upper(z);
  case DATAMUNGE_STATS_SPATIAL_NEGATIVE:
    return sa_upper(-z);
  case DATAMUNGE_STATS_SPATIAL_TWO_SIDED: {
    const double t = 2 * sa_upper(fabs(z));
    return t < 1.0 ? t : 1.0; /* std::min(1.0, t) */
  }
  }
  return sa_upper(z);
}

/** @brief Centred values, sum of squares and kurtosis. */
typedef struct sa_Moments {
  double* z; /**< Centred values (datamunge_alloc). */
  double zz; /**< Sum of squares. */
  double k;  /**< n sum z^4 / (sum z^2)^2. */
} sa_Moments;

/** @brief Computes the moments used by the statistics (rejects constant values). */
static datamunge_status sa_moments(const double* x, size_t n, sa_Moments* m) {
  m->z = NULL;
  m->zz = m->k = 0;
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += x[i];
  const double mean = sum / (double)n;
  DATAMUNGE_TRY(sa_alloc(n, sizeof(double), (void**)&m->z));
  double z4 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double v = x[i];
    m->z[i] = v - mean;
    m->zz += (v - mean) * (v - mean);
    z4 += pow(v - mean, 4);
  }
  if (!(m->zz > 0)) {
    datamunge_free(m->z);
    m->z = NULL;
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "spatial autocorrelation: values are constant");
  }
  m->k = (double)n * z4 / (m->zz * m->zz);
  return DATAMUNGE_OK;
}

/** @brief Statistic of a permuted vector: Moran (centres first) or Geary. */
typedef struct sa_GlobalStat {
  int moran;            /**< Moran's I (1) or Geary's C (0). */
  datamunge_cmat_f64 w; /**< Weights. */
  double s0;            /**< Weight sum. */
  double zz;            /**< Sum of squares of the observed values. */
  double* scratch;      /**< n doubles for centred values. */
} sa_GlobalStat;

/** @brief Evaluates the global statistic of permuted values @p p. */
static double sa_global_stat(const sa_GlobalStat* s, const double* p, size_t n) {
  if (!s->moran) return sa_geary_statistic(p, n, s->w, s->s0, s->zz);
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += p[i];
  const double mean = sum / (double)n;
  for (size_t i = 0; i < n; ++i) s->scratch[i] = p[i] - mean;
  return sa_moran_statistic(s->scratch, n, s->w, s->s0, s->zz);
}

/** @brief Fills the permutation fields of a global test. */
static datamunge_status sa_permutation_test(datamunge_stats_SpatialAutocorrelationTest* t, const double* x, size_t n,
                                            const datamunge_stats_SpatialAutocorrelationOptions* o,
                                            sa_GlobalStat* stat, int positive_is_large) {
  t->permutation_p_value = t->permutation_mean = t->permutation_sd = NAN;
  if (o->permutations == 0) return DATAMUNGE_OK;
  double* perm = NULL;
  DATAMUNGE_TRY(sa_alloc(2 * n, sizeof(double), (void**)&perm));
  memcpy(perm, x, n * sizeof(double));
  stat->scratch = perm + n;
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  size_t above = 0, below = 0;
  double mean = 0, sq = 0;
  const double abs_stat = fabs(t->statistic);
  const double tol = 1e-12 * (1.0 < abs_stat ? abs_stat : 1.0);
  for (size_t s = 0; s < o->permutations; ++s) {
    for (size_t i = n - 1; i > 0; --i) {
      double u = 0;
      const datamunge_status status = datamunge_random_uniform01(&rng, &u);
      if (status != DATAMUNGE_OK) {
        datamunge_free(perm);
        return status;
      }
      const size_t j = (size_t)(u * (double)(i + 1));
      const size_t target = i < j ? i : j;
      const double tmp = perm[i];
      perm[i] = perm[target];
      perm[target] = tmp;
    }
    const double v = sa_global_stat(stat, perm, n);
    mean += v;
    sq += v * v;
    above += v >= t->statistic - tol;
    below += v <= t->statistic + tol;
  }
  datamunge_free(perm);
  const double m = (double)o->permutations;
  t->permutation_mean = mean / m;
  t->permutation_sd = o->permutations > 1 ? sqrt((sq - mean * mean / m) / (m - 1)) : NAN;
  const double pos = (1.0 + (double)(positive_is_large ? above : below)) / (m + 1);
  const double neg = (1.0 + (double)(positive_is_large ? below : above)) / (m + 1);
  if (o->alternative == DATAMUNGE_STATS_SPATIAL_POSITIVE) {
    t->permutation_p_value = pos;
  } else if (o->alternative == DATAMUNGE_STATS_SPATIAL_NEGATIVE) {
    t->permutation_p_value = neg;
  } else {
    const double smaller = neg < pos ? neg : pos;
    t->permutation_p_value = 2 * smaller < 1.0 ? 2 * smaller : 1.0;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_knn_weights(datamunge_cmat_f64 coordinates, size_t k, double** out) {
  *out = NULL;
  DATAMUNGE_TRY(sa_check_coordinates(coordinates, "knn_weights"));
  const size_t n = coordinates.rows;
  if (k == 0 || k >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knn_weights: k must be in [1, n)");
  double *w = NULL, *d = NULL;
  size_t *order = NULL, *scratch = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_NO_MEMORY, "knn_weights: out of memory");
  if ((status = sa_alloc(n * n, sizeof(double), (void**)&w)) != DATAMUNGE_OK ||
      (status = sa_alloc(n, sizeof(double), (void**)&d)) != DATAMUNGE_OK ||
      (status = sa_alloc(n, sizeof(size_t), (void**)&order)) != DATAMUNGE_OK ||
      (status = sa_alloc(n, sizeof(size_t), (void**)&scratch)) != DATAMUNGE_OK) {
    datamunge_free(w);
    datamunge_free(d);
    datamunge_free(order);
    return status;
  }
  for (size_t i = 0; i < n * n; ++i) w[i] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) d[j] = j == i ? INFINITY : sa_distance(coordinates, i, j);
    for (size_t j = 0; j < n; ++j) order[j] = j;
    /* Stable bottom-up merge sort of the indices by distance (std::stable_sort order). */
    for (size_t width = 1; width < n; width *= 2) {
      for (size_t lo = 0; lo < n; lo += 2 * width) {
        const size_t mid = lo + width < n ? lo + width : n;
        const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
        size_t a = lo, b = mid, o = lo;
        while (a < mid && b < hi) scratch[o++] = d[order[b]] < d[order[a]] ? order[b++] : order[a++];
        while (a < mid) scratch[o++] = order[a++];
        while (b < hi) scratch[o++] = order[b++];
      }
      size_t* tmp = order;
      order = scratch;
      scratch = tmp;
    }
    for (size_t r = 0; r < k; ++r) w[i * n + order[r]] = 1;
  }
  datamunge_free(d);
  datamunge_free(order);
  datamunge_free(scratch);
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_distance_band_weights(datamunge_cmat_f64 coordinates, double lower, double upper,
                                                       double** out) {
  *out = NULL;
  DATAMUNGE_TRY(sa_check_coordinates(coordinates, "distance_band_weights"));
  if (!(lower >= 0) || !(upper > lower) || !isfinite(upper))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "distance_band_weights: need 0 <= lower < upper");
  const size_t n = coordinates.rows;
  if (n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_NO_MEMORY, "distance_band_weights: out of memory");
  double* w = NULL;
  DATAMUNGE_TRY(sa_alloc(n * n, sizeof(double), (void**)&w));
  for (size_t i = 0; i < n * n; ++i) w[i] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double dij = sa_distance(coordinates, i, j);
      if (dij > lower && dij <= upper) w[i * n + j] = w[j * n + i] = 1;
    }
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_row_standardize(datamunge_cmat_f64 weights, double** out) {
  *out = NULL;
  if (weights.rows != weights.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "row_standardize: weights must be square");
  const size_t n = weights.rows;
  if (n && n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_NO_MEMORY, "row_standardize: out of memory");
  double* w = NULL;
  DATAMUNGE_TRY(sa_alloc(n * n, sizeof(double), (void**)&w));
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) w[i * n + j] = SA_AT(weights, i, j);
  for (size_t i = 0; i < n; ++i) {
    double s = 0;
    for (size_t j = 0; j < n; ++j) {
      if (w[i * n + j] < 0) {
        datamunge_free(w);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "row_standardize: weights must be nonnegative");
      }
      s += w[i * n + j];
    }
    if (s > 0)
      for (size_t j = 0; j < n; ++j) w[i * n + j] /= s;
  }
  *out = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_morans_i(const double* values, size_t n, datamunge_cmat_f64 weights,
                                          const datamunge_stats_SpatialAutocorrelationOptions* options,
                                          datamunge_stats_SpatialAutocorrelationTest* out) {
  sa_WeightConstants c;
  sa_Moments m;
  DATAMUNGE_TRY(sa_validate(values, n, weights, &c));
  DATAMUNGE_TRY(sa_moments(values, n, &m));
  const double nd = (double)n, s02 = c.s0 * c.s0;
  datamunge_stats_SpatialAutocorrelationTest t;
  memset(&t, 0, sizeof t);
  t.statistic = sa_moran_statistic(m.z, n, weights, c.s0, m.zz);
  t.expectation = -1 / (nd - 1);
  if (options->randomisation) {
    const double a = nd * (c.s1 * (nd * nd - 3 * nd + 3) - nd * c.s2 + 3 * s02);
    const double b = m.k * (c.s1 * (nd * nd - nd) - 2 * nd * c.s2 + 6 * s02);
    t.variance = (a - b) / ((nd - 1) * (nd - 2) * (nd - 3) * s02) - t.expectation * t.expectation;
  } else {
    t.variance = (nd * nd * c.s1 - nd * c.s2 + 3 * s02) / (s02 * (nd * nd - 1)) - t.expectation * t.expectation;
  }
  t.z = (t.statistic - t.expectation) / sqrt(t.variance);
  t.p_value = sa_normal_p(t.z, options->alternative);
  sa_GlobalStat stat = {1, weights, c.s0, m.zz, NULL};
  const datamunge_status status = sa_permutation_test(&t, values, n, options, &stat, 1);
  datamunge_free(m.z);
  if (status != DATAMUNGE_OK) return status;
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gearys_c(const double* values, size_t n, datamunge_cmat_f64 weights,
                                          const datamunge_stats_SpatialAutocorrelationOptions* options,
                                          datamunge_stats_SpatialAutocorrelationTest* out) {
  sa_WeightConstants c;
  sa_Moments m;
  DATAMUNGE_TRY(sa_validate(values, n, weights, &c));
  DATAMUNGE_TRY(sa_moments(values, n, &m));
  const double nd = (double)n, s02 = c.s0 * c.s0, k = m.k;
  datamunge_stats_SpatialAutocorrelationTest t;
  memset(&t, 0, sizeof t);
  t.statistic = sa_geary_statistic(values, n, weights, c.s0, m.zz);
  t.expectation = 1;
  if (options->randomisation) {
    double v = (nd - 1) * c.s1 * (nd * nd - 3 * nd + 3 - k * (nd - 1));
    v -= 0.25 * (nd - 1) * c.s2 * (nd * nd + 3 * nd - 6 - k * (nd * nd - nd + 2));
    v += s02 * (nd * nd - 3 - k * (nd - 1) * (nd - 1));
    t.variance = v / (nd * (nd - 2) * (nd - 3) * s02);
  } else {
    t.variance = ((2 * c.s1 + c.s2) * (nd - 1) - 4 * s02) / (2 * (nd + 1) * s02);
  }
  t.z = (t.expectation - t.statistic) / sqrt(t.variance);
  t.p_value = sa_normal_p(t.z, options->alternative);
  sa_GlobalStat stat = {0, weights, c.s0, m.zz, NULL};
  const datamunge_status status = sa_permutation_test(&t, values, n, options, &stat, 0);
  datamunge_free(m.z);
  if (status != DATAMUNGE_OK) return status;
  *out = t;
  return DATAMUNGE_OK;
}

/** @brief Checks the inputs of a local statistic. */
static datamunge_status sa_validate_local(const double* x, size_t n, datamunge_cmat_f64 w, int allow_diagonal) {
  if (n < 4 || w.rows != n || w.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "local statistic: need four or more values and an n-by-n weight matrix");
  if (!sa_finite(x, n) || !sa_finite_matrix(w))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "local statistic: values and weights must be finite");
  if (!allow_diagonal)
    for (size_t i = 0; i < n; ++i)
      if (SA_AT(w, i, i) != 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "local statistic: the weight diagonal must be zero");
  return DATAMUNGE_OK;
}

/** @brief Maps a permuted neighbour lag to the local statistic: scale * (offset + lag). */
typedef struct sa_LocalMap {
  int moran;    /**< Local Moran (zi / m2 * lag) or Getis-Ord ((self + lag) / denom). */
  double a;     /**< zi / m2 (Moran) or self (Getis-Ord). */
  double denom; /**< Getis-Ord denominator. */
} sa_LocalMap;

/** @brief Applies a local map. */
static double sa_local_map(const sa_LocalMap* map, double lag) {
  return map->moran ? map->a * lag : (map->a + lag) / map->denom;
}

/** @brief Conditional permutation summary of one location. */
typedef struct sa_PermutationSummary {
  double p;    /**< Permutation p-value. */
  double mean; /**< Mean of the permuted statistic. */
  double sd;   /**< SD of the permuted statistic. */
} sa_PermutationSummary;

/** @brief Runs conditional permutations for location i; @p neighbour_weights and @p pool are
 *  n-element scratch buffers. */
static datamunge_status sa_conditional_permutation(size_t i, const double* pool_values, size_t n, datamunge_cmat_f64 w,
                                                   size_t r, datamunge_stats_SpatialAlternative alt, double observed,
                                                   const sa_LocalMap* map, datamunge_random_Source* rng,
                                                   double* neighbour_weights, size_t* pool,
                                                   sa_PermutationSummary* out) {
  size_t k = 0, pool_size = 0;
  for (size_t j = 0; j < n; ++j)
    if (j != i && SA_AT(w, i, j) != 0) neighbour_weights[k++] = SA_AT(w, i, j);
  for (size_t j = 0; j < n; ++j)
    if (j != i) pool[pool_size++] = j;
  size_t ge = 0, le = 0;
  double sum = 0, sq = 0;
  const double abs_obs = fabs(observed);
  const double tol = 1e-12 * (1.0 < abs_obs ? abs_obs : 1.0);
  for (size_t s = 0; s < r; ++s) {
    double lag = 0;
    for (size_t a = 0; a < k; ++a) {
      double u = 0;
      DATAMUNGE_TRY(datamunge_random_uniform01(rng, &u));
      const size_t limit = pool_size - a - 1, draw = (size_t)(u * (double)(pool_size - a));
      const size_t b = a + (draw < limit ? draw : limit);
      const size_t tmp = pool[a];
      pool[a] = pool[b];
      pool[b] = tmp;
      lag += neighbour_weights[a] * pool_values[pool[a]];
    }
    const double v = sa_local_map(map, lag);
    sum += v;
    sq += v * v;
    ge += v >= observed - tol;
    le += v <= observed + tol;
  }
  const double m = (double)r;
  out->mean = sum / m;
  if (r > 1) {
    const double v = (sq - sum * sum / m) / (m - 1);
    out->sd = sqrt(0.0 < v ? v : 0.0); /* std::max(0.0, v) */
  } else {
    out->sd = NAN;
  }
  const double up = (1.0 + (double)ge) / (m + 1), down = (1.0 + (double)le) / (m + 1);
  out->p = alt == DATAMUNGE_STATS_SPATIAL_POSITIVE   ? up
           : alt == DATAMUNGE_STATS_SPATIAL_NEGATIVE ? down
                                                     : (1.0 + (double)(le < ge ? le : ge)) / (m + 1);
  return DATAMUNGE_OK;
}

/** @brief Quadrant from a deviation and its spatial lag (zero counts as low, as spdep). */
static datamunge_stats_LisaQuadrant sa_quadrant_of(double z, double lag) {
  if (z > 0) return lag > 0 ? DATAMUNGE_STATS_LISA_HIGH_HIGH : DATAMUNGE_STATS_LISA_HIGH_LOW;
  return lag > 0 ? DATAMUNGE_STATS_LISA_LOW_HIGH : DATAMUNGE_STATS_LISA_LOW_LOW;
}

/** @brief Scratch of the local statistics. */
typedef struct sa_LocalScratch {
  datamunge_stats_LocalStatistic* out; /**< n results. */
  double* neighbour_weights;           /**< n doubles. */
  size_t* pool;                        /**< n indices. */
} sa_LocalScratch;

/** @brief Allocates the local scratch. */
static datamunge_status sa_local_alloc(size_t n, sa_LocalScratch* s) {
  memset(s, 0, sizeof *s);
  datamunge_status status = sa_alloc(n, sizeof *s->out, (void**)&s->out);
  if (status == DATAMUNGE_OK) status = sa_alloc(n, sizeof(double), (void**)&s->neighbour_weights);
  if (status == DATAMUNGE_OK) status = sa_alloc(n, sizeof(size_t), (void**)&s->pool);
  if (status == DATAMUNGE_OK) memset(s->out, 0, n * sizeof *s->out);
  return status;
}

/** @brief Releases the local scratch (and the results unless taken). */
static void sa_local_free(sa_LocalScratch* s) {
  datamunge_free(s->out);
  datamunge_free(s->neighbour_weights);
  datamunge_free(s->pool);
}

datamunge_status datamunge_stats_local_morans_i(const double* values, size_t n, datamunge_cmat_f64 weights,
                                                const datamunge_stats_LocalStatisticOptions* options,
                                                datamunge_stats_LocalStatistic** out) {
  *out = NULL;
  DATAMUNGE_TRY(sa_validate_local(values, n, weights, 0));
  sa_Moments mo;
  DATAMUNGE_TRY(sa_moments(values, n, &mo));
  sa_LocalScratch scratch;
  datamunge_status status = sa_local_alloc(n, &scratch);
  if (status != DATAMUNGE_OK) goto done;
  {
    const double nd = (double)n, m2 = mo.zz / nd;
    double z4 = 0;
    for (size_t i = 0; i < n; ++i) z4 += mo.z[i] * mo.z[i] * mo.z[i] * mo.z[i];
    const double b2 = (z4 / nd) / (m2 * m2);
    const double a_coef = (nd - b2) / (nd - 1), b_coef = (2 * b2 - nd) / ((nd - 1) * (nd - 2));
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, options->seed);
    datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
    for (size_t i = 0; i < n; ++i) {
      double lag = 0, wi = 0, wi2 = 0;
      for (size_t j = 0; j < n; ++j) {
        lag += SA_AT(weights, i, j) * mo.z[j];
        wi += SA_AT(weights, i, j);
        wi2 += SA_AT(weights, i, j) * SA_AT(weights, i, j);
      }
      const double zi = mo.z[i];
      datamunge_stats_LocalStatistic* s = &scratch.out[i];
      s->statistic = zi / m2 * lag;
      if (options->conditional) {
        s->expectation = -(zi * zi * wi) / ((nd - 1) * m2);
        s->variance = (zi / m2) * (zi / m2) * (nd / (nd - 2)) * (wi2 - wi * wi / (nd - 1)) * (m2 - zi * zi / (nd - 1));
      } else {
        s->expectation = -wi / (nd - 1);
        s->variance = a_coef * wi2 + b_coef * (wi * wi - wi2) - s->expectation * s->expectation;
      }
      s->z = (s->statistic - s->expectation) / sqrt(s->variance);
      s->p_value = sa_normal_p(s->z, options->alternative);
      s->quadrant = sa_quadrant_of(zi, lag);
      s->permutation_p_value = s->permutation_mean = s->permutation_sd = NAN;
      if (options->permutations > 0) {
        const sa_LocalMap map = {1, zi / m2, 0};
        sa_PermutationSummary ps;
        status = sa_conditional_permutation(i, mo.z, n, weights, options->permutations, options->alternative,
                                            s->statistic, &map, &rng, scratch.neighbour_weights, scratch.pool, &ps);
        if (status != DATAMUNGE_OK) goto done;
        s->permutation_p_value = ps.p;
        s->permutation_mean = ps.mean;
        s->permutation_sd = ps.sd;
      }
    }
    *out = scratch.out;
    scratch.out = NULL;
  }
done:
  sa_local_free(&scratch);
  datamunge_free(mo.z);
  return status;
}

datamunge_status datamunge_stats_local_getis_ord(const double* values, size_t n, datamunge_cmat_f64 weights, bool star,
                                                 const datamunge_stats_LocalStatisticOptions* options,
                                                 datamunge_stats_LocalStatistic** out) {
  *out = NULL;
  DATAMUNGE_TRY(sa_validate_local(values, n, weights, star));
  sa_Moments mo;
  DATAMUNGE_TRY(sa_moments(values, n, &mo));
  sa_LocalScratch scratch;
  datamunge_status status = sa_local_alloc(n, &scratch);
  if (status != DATAMUNGE_OK) goto done;
  {
    const double nd = (double)n;
    double total = 0, total2 = 0;
    for (size_t i = 0; i < n; ++i) {
      total += values[i];
      total2 += values[i] * values[i];
    }
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, options->seed);
    datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
    for (size_t i = 0; i < n; ++i) {
      double lag = 0, wi = 0, s1i = 0, zlag = 0;
      for (size_t j = 0; j < n; ++j) {
        if (!star && j == i) continue;
        lag += SA_AT(weights, i, j) * values[j];
        zlag += j == i ? 0.0 : SA_AT(weights, i, j) * mo.z[j];
        wi += SA_AT(weights, i, j);
        s1i += SA_AT(weights, i, j) * SA_AT(weights, i, j);
      }
      double xbar = 0, s2 = 0, denom = 0, vg = 0;
      if (star) {
        xbar = total / nd;
        s2 = mo.zz / nd;
        vg = s2 * (nd * s1i - wi * wi) / (nd - 1);
        denom = total;
      } else {
        xbar = (total - values[i]) / (nd - 1);
        s2 = (total2 - values[i] * values[i]) / (nd - 1) - xbar * xbar;
        vg = s2 * ((nd - 1) * s1i - wi * wi) / (nd - 2);
        denom = total - values[i];
      }
      const double eg = wi * xbar;
      datamunge_stats_LocalStatistic* s = &scratch.out[i];
      s->statistic = lag / denom;
      s->expectation = eg / denom;
      s->variance = vg / (denom * denom);
      s->z = (lag - eg) / sqrt(vg);
      s->p_value = sa_normal_p(s->z, options->alternative);
      s->quadrant = sa_quadrant_of(mo.z[i], zlag);
      s->permutation_p_value = s->permutation_mean = s->permutation_sd = NAN;
      if (options->permutations > 0) {
        const double self = star ? SA_AT(weights, i, i) * values[i] : 0.0;
        const sa_LocalMap map = {0, self, denom};
        sa_PermutationSummary ps;
        status = sa_conditional_permutation(i, values, n, weights, options->permutations, options->alternative,
                                            s->statistic, &map, &rng, scratch.neighbour_weights, scratch.pool, &ps);
        if (status != DATAMUNGE_OK) goto done;
        s->permutation_p_value = ps.p;
        s->permutation_mean = ps.mean;
        s->permutation_sd = ps.sd;
      }
    }
    *out = scratch.out;
    scratch.out = NULL;
  }
done:
  sa_local_free(&scratch);
  datamunge_free(mo.z);
  return status;
}
