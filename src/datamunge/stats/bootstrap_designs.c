/** @file bootstrap_designs.c
 *  @brief Row-resampling geometry and fitted-null bootstrap calibration (bootstrap_designs.h). */
#include "../base/u64map.h"

#include <datamunge/base/alloc.h>
#include <datamunge/random/variates.h>
#include <datamunge/stats/bootstrap_designs.h>
#include <datamunge/stats/detail/test_common.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Rows grouped by label in first-occurrence order (CSR layout). */
typedef struct bd_groups {
  size_t  count;   /**< Number of groups. */
  size_t* offsets; /**< count + 1 starts into rows. */
  size_t* rows;    /**< Rows of each group, in original order. */
} bd_groups;

static void bd_groups_free(bd_groups* g) {
  datamunge_free(g->offsets);
  datamunge_free(g->rows);
}

static datamunge_status bd_group(const size_t* labels, size_t n, bd_groups* g) {
  datamunge_u64map map;
  size_t *         id, *fill, row;
  datamunge_status s = DATAMUNGE_OK;
  memset(g, 0, sizeof *g);
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bootstrap: need at least one row label");
  datamunge_u64map_init(&map);
  id        = (size_t*)datamunge_alloc(n * sizeof(size_t));
  fill      = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  g->rows   = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!id || !fill || !g->rows) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap: out of memory");
    goto done;
  }
  for (row = 0; row < n && s == DATAMUNGE_OK; ++row) {
    int inserted = 0;
    s            = datamunge_u64map_emplace(&map, (uint64_t)labels[row], g->count, &id[row], &inserted);
    if (inserted) ++g->count;
  }
  if (s != DATAMUNGE_OK) goto done;
  g->offsets = (size_t*)datamunge_calloc(g->count + 1, sizeof(size_t));
  if (!g->offsets) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap: out of memory");
    goto done;
  }
  for (row = 0; row < n; ++row) ++g->offsets[id[row] + 1];
  for (row = 0; row < g->count; ++row) g->offsets[row + 1] += g->offsets[row];
  for (row = 0; row < n; ++row) g->rows[g->offsets[id[row]] + fill[id[row]]++] = row;
done:
  datamunge_u64map_free(&map);
  datamunge_free(id);
  datamunge_free(fill);
  if (s != DATAMUNGE_OK) bd_groups_free(g);
  return s;
}

/** @brief A uniform index in [0, size). */
static datamunge_status bd_choose(datamunge_random_Source* rng, size_t size, size_t* out) {
  uint64_t v = 0;
  DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, 0, (uint64_t)(size - 1), &v));
  *out = (size_t)v;
  return DATAMUNGE_OK;
}

static size_t bd_next(size_t index, size_t size) { return index == size - 1 ? 0 : index + 1; }

datamunge_status datamunge_stats_stratified_bootstrap_indices(const size_t* strata, size_t n,
                                                              datamunge_random_Source* rng, size_t* out) {
  bd_groups        g;
  datamunge_status s = DATAMUNGE_OK;
  size_t           i, r;
  DATAMUNGE_TRY(bd_group(strata, n, &g));
  for (i = 0; i < g.count && s == DATAMUNGE_OK; ++i) {
    const size_t* rows = g.rows + g.offsets[i];
    const size_t  size = g.offsets[i + 1] - g.offsets[i];
    for (r = 0; r < size; ++r) {
      size_t pick = 0;
      s           = bd_choose(rng, size, &pick);
      if (s != DATAMUNGE_OK) break;
      out[rows[r]] = rows[pick];
    }
  }
  bd_groups_free(&g);
  return s;
}

datamunge_status datamunge_stats_cluster_bootstrap_indices(const size_t* clusters, size_t n,
                                                           datamunge_random_Source* rng, size_t** indices,
                                                           size_t* count, size_t** offsets, size_t* offset_count) {
  bd_groups        g;
  datamunge_status s = DATAMUNGE_OK;
  size_t *         idx = NULL, *off = NULL, used = 0, cap = n, i;
  *indices           = NULL;
  *offsets           = NULL;
  *count = *offset_count = 0;
  DATAMUNGE_TRY(bd_group(clusters, n, &g));
  idx = (size_t*)datamunge_alloc(cap * sizeof(size_t));
  off = (size_t*)datamunge_alloc((g.count + 1) * sizeof(size_t));
  if (!idx || !off) {
    s = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap: out of memory");
    goto done;
  }
  off[0] = 0;
  for (i = 0; i < g.count; ++i) {
    size_t pick = 0, size;
    s           = bd_choose(rng, g.count, &pick);
    if (s != DATAMUNGE_OK) goto done;
    size = g.offsets[pick + 1] - g.offsets[pick];
    if (used + size > cap) {
      size_t  next = cap;
      size_t* grown;
      while (next < used + size) next = next > SIZE_MAX / 2 / sizeof(size_t) ? used + size : 2 * next;
      grown = (size_t*)datamunge_realloc(idx, next * sizeof(size_t));
      if (!grown) {
        s = datamunge_error(DATAMUNGE_NO_MEMORY, "bootstrap: out of memory");
        goto done;
      }
      idx = grown;
      cap = next;
    }
    memcpy(idx + used, g.rows + g.offsets[pick], size * sizeof(size_t));
    used += size;
    off[i + 1] = used;
  }
  *indices      = idx;
  *count        = used;
  *offsets      = off;
  *offset_count = g.count + 1;
  idx = off = NULL;
done:
  datamunge_free(idx);
  datamunge_free(off);
  bd_groups_free(&g);
  return s;
}

datamunge_status datamunge_stats_block_bootstrap_indices(size_t series_size, size_t block_size,
                                                         datamunge_random_Source* rng, int circular, size_t** out) {
  size_t  starts, copied = 0, *indices;
  *out = NULL;
  if (block_size == 0 || block_size > series_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "block bootstrap: require 1 <= block size <= series size");
  starts  = circular ? series_size : series_size - block_size + 1;
  indices = (size_t*)datamunge_alloc(series_size * sizeof(size_t));
  if (!indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "block bootstrap: out of memory");
  while (copied < series_size) {
    size_t row = 0, length, i;
    const datamunge_status s = bd_choose(rng, starts, &row);
    if (s != DATAMUNGE_OK) {
      datamunge_free(indices);
      return s;
    }
    length = series_size - copied < block_size ? series_size - copied : block_size;
    for (i = 0; i < length; ++i) {
      indices[copied++] = row;
      row               = bd_next(row, series_size);
    }
  }
  *out = indices;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_stationary_bootstrap_indices(size_t series_size, double mean_block_size,
                                                              datamunge_random_Source* rng, size_t** out) {
  double           restart_probability;
  size_t *         indices, i;
  datamunge_status s;
  *out = NULL;
  if (series_size == 0 || !(mean_block_size >= 1 && isfinite(mean_block_size)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stationary bootstrap: invalid series size or mean block length");
  restart_probability = 1 / mean_block_size;
  indices             = (size_t*)datamunge_alloc(series_size * sizeof(size_t));
  if (!indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "stationary bootstrap: out of memory");
  s = bd_choose(rng, series_size, &indices[0]);
  for (i = 1; i < series_size && s == DATAMUNGE_OK; ++i) {
    int restart = 0;
    s           = datamunge_random_bernoulli(rng, restart_probability, &restart);
    if (s != DATAMUNGE_OK) break;
    if (restart)
      s = bd_choose(rng, series_size, &indices[i]);
    else
      indices[i] = bd_next(indices[i - 1], series_size);
  }
  if (s != DATAMUNGE_OK) {
    datamunge_free(indices);
    return s;
  }
  *out = indices;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_balanced_bootstrap_indices(size_t sample_size, size_t replicates,
                                                            datamunge_random_Source* rng, size_t** out) {
  size_t *pool, total, remaining, i;
  *out = NULL;
  if (sample_size == 0 || replicates == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "balanced bootstrap: positive dimensions required");
  if (replicates > SIZE_MAX / sample_size)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "balanced bootstrap: index pool size overflow");
  total = sample_size * replicates;
  if (total > SIZE_MAX / sizeof(size_t)) return datamunge_error(DATAMUNGE_NO_MEMORY, "balanced bootstrap: out of memory");
  pool = (size_t*)datamunge_alloc(total * sizeof(size_t));
  if (!pool) return datamunge_error(DATAMUNGE_NO_MEMORY, "balanced bootstrap: out of memory");
  for (i = 0; i < total; ++i) pool[i] = i % sample_size;
  for (remaining = total; remaining > 1; --remaining) {
    size_t                 j = 0, t;
    const datamunge_status s = bd_choose(rng, remaining, &j);
    if (s != DATAMUNGE_OK) {
      datamunge_free(pool);
      return s;
    }
    t                   = pool[remaining - 1];
    pool[remaining - 1] = pool[j];
    pool[j]             = t;
  }
  *out = pool;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_parametric_bootstrap_test(double observed, size_t draws,
                                                           datamunge_stats_BootstrapSimulate simulate,
                                                           void* simulate_userdata,
                                                           datamunge_stats_SampleStatistic statistic,
                                                           void* statistic_userdata, datamunge_random_Source* source,
                                                           datamunge_stats_Alternative alternative,
                                                           datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  size_t                               extreme = 0, iteration;
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (!isfinite(observed) || draws == 0 || !simulate || !statistic)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parametric bootstrap: invalid statistic, draw count or callback");
  for (iteration = 0; iteration < draws; ++iteration) {
    const double* sample = NULL;
    size_t        n      = 0;
    double        replicate = 0;
    DATAMUNGE_TRY(simulate(source, &sample, &n, simulate_userdata));
    DATAMUNGE_TRY(datamunge_stats_detail_check_sample(sample, n, 1));
    DATAMUNGE_TRY(statistic(sample, n, &replicate, statistic_userdata));
    if (!isfinite(replicate))
      return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "parametric bootstrap: nonfinite refitted statistic");
    if (alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER)
      extreme += replicate >= observed;
    else if (alternative == DATAMUNGE_STATS_ALTERNATIVE_LESS)
      extreme += replicate <= observed;
    else
      extreme += fabs(replicate) >= fabs(observed);
  }
  result.statistic   = observed;
  result.parameter1  = (double)draws;
  result.parameter2  = (double)extreme;
  result.p_value     = (double)((1.0L + extreme) / (1.0L + draws));
  result.alternative = alternative;
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(&result, datamunge_text_of("Parametric bootstrap test")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Wild-bootstrap response simulator state. */
typedef struct bd_wild {
  const double* fitted;
  const double* residuals;
  size_t        n;
  double        low, high, probability_low;
  double*       response;
} bd_wild;

static datamunge_status bd_wild_simulate(datamunge_random_Source* source, const double** sample, size_t* n,
                                         void* userdata) {
  bd_wild* w = (bd_wild*)userdata;
  size_t   i;
  for (i = 0; i < w->n; ++i) {
    int low = 0;
    DATAMUNGE_TRY(datamunge_random_bernoulli(source, w->probability_low, &low));
    w->response[i] = fma(low ? w->low : w->high, w->residuals[i], w->fitted[i]);
  }
  *sample = w->response;
  *n      = w->n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_wild_bootstrap_test(double observed, const double* fitted_null, size_t n_fitted,
                                                     const double* residuals, size_t n_residuals, size_t draws,
                                                     datamunge_stats_SampleStatistic statistic,
                                                     void* statistic_userdata, datamunge_random_Source* rng,
                                                     datamunge_stats_WildBootstrapWeight weight,
                                                     datamunge_stats_Alternative          alternative,
                                                     datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  bd_wild                              w;
  int                                  rademacher;
  double                               root5;
  datamunge_status                     s;
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(fitted_null, n_fitted, 1));
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(residuals, n_residuals, 1));
  if (n_fitted != n_residuals)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wild bootstrap: unequal lengths for fitted values and residuals");
  if (weight != DATAMUNGE_STATS_WILD_RADEMACHER && weight != DATAMUNGE_STATS_WILD_MAMMEN)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "wild bootstrap: invalid multiplier distribution");
  rademacher        = weight == DATAMUNGE_STATS_WILD_RADEMACHER;
  root5             = sqrt(5.0);
  w.fitted          = fitted_null;
  w.residuals       = residuals;
  w.n               = n_fitted;
  w.low             = rademacher ? -1 : (1 - root5) / 2;
  w.high            = rademacher ? 1 : (1 + root5) / 2;
  w.probability_low = rademacher ? .5 : w.high / root5;
  w.response        = (double*)datamunge_alloc(n_fitted * sizeof(double));
  if (!w.response) return datamunge_error(DATAMUNGE_NO_MEMORY, "wild bootstrap: out of memory");
  s = datamunge_stats_parametric_bootstrap_test(observed, draws, bd_wild_simulate, &w, statistic, statistic_userdata,
                                                rng, alternative, &result);
  datamunge_free(w.response);
  if (s == DATAMUNGE_OK)
    s = datamunge_stats_HypothesisTestResult_set_method(
        &result, datamunge_text_of(rademacher ? "Wild bootstrap test (Rademacher weights)"
                                              : "Wild bootstrap test (Mammen weights)"));
  if (s != DATAMUNGE_OK) {
    datamunge_stats_HypothesisTestResult_clear(&result);
    return s;
  }
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_bayesian_bootstrap(size_t observations, size_t draws,
                                                    datamunge_stats_SampleStatistic functional, void* userdata,
                                                    datamunge_random_Source* rng, double** out) {
  double *         posterior, *concentration, *weights;
  size_t           i;
  datamunge_status s = DATAMUNGE_OK;
  *out               = NULL;
  if (observations == 0 || draws == 0 || !functional)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Bayesian bootstrap: need observations, posterior draws, and a functional");
  if (draws > SIZE_MAX / sizeof(double) || observations > SIZE_MAX / 2 / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Bayesian bootstrap: out of memory");
  posterior     = (double*)datamunge_alloc(draws * sizeof(double));
  concentration = (double*)datamunge_alloc(2 * observations * sizeof(double));
  if (!posterior || !concentration) {
    datamunge_free(posterior);
    datamunge_free(concentration);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Bayesian bootstrap: out of memory");
  }
  weights = concentration + observations;
  for (i = 0; i < observations; ++i) concentration[i] = 1;
  for (i = 0; i < draws; ++i) {
    double estimate = 0;
    s               = datamunge_random_dirichlet_sample(rng, concentration, observations, weights);
    if (s != DATAMUNGE_OK) break;
    s = functional(weights, observations, &estimate, userdata);
    if (s != DATAMUNGE_OK) break;
    if (!isfinite(estimate)) {
      s = datamunge_error(DATAMUNGE_DOMAIN_ERROR, "Bayesian bootstrap: functional must return a finite value");
      break;
    }
    posterior[i] = estimate;
  }
  datamunge_free(concentration);
  if (s != DATAMUNGE_OK) {
    datamunge_free(posterior);
    return s;
  }
  *out = posterior;
  return DATAMUNGE_OK;
}
