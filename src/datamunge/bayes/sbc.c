/** @file sbc.c
 *  @brief Rank computation, binned chi-squared and ECDF uniformity tests for simulation-based
 *         calibration (C port of sbc.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/sbc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

#define SBC_OOM() datamunge_error(DATAMUNGE_NO_MEMORY, "simulation_based_calibration: out of memory")

/* max_k |#(r <= k)/N - (k + 1)/(L + 1)| over k = 0..L-1; counts is scratch of L + 1 entries. */
static double ecdf_deviation(const size_t* ranks, size_t count, size_t draws, size_t* counts) {
  for (size_t k = 0; k <= draws; ++k) counts[k] = 0;
  for (size_t i = 0; i < count; ++i) ++counts[ranks[i]];
  const double n = (double)count, m = (double)(draws + 1);
  double cum = 0, worst = 0;
  for (size_t k = 0; k < draws; ++k) {
    cum += (double)counts[k];
    const double v = fabs(cum / n - (double)(k + 1) / m);
    worst = worst < v ? v : worst;
  }
  return worst;
}

void datamunge_bayes_SbcResult_free(datamunge_bayes_SbcResult* r) {
  if (!r) return;
  for (size_t j = 0; j < r->parameter_count; ++j) {
    datamunge_free(r->parameters[j].ranks);
    datamunge_free(r->parameters[j].histogram);
  }
  datamunge_free(r->parameters);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_bayes_simulation_based_calibration(datamunge_bayes_SbcPriorDraw prior,
                                                              datamunge_bayes_SbcSimulator simulate,
                                                              datamunge_bayes_SbcFit fit, void* user,
                                                              const datamunge_bayes_SbcOptions* options,
                                                              datamunge_bayes_SbcResult* out) {
  const datamunge_bayes_SbcOptions o = options ? *options : datamunge_bayes_SbcOptions_default();
  if (o.replications < 2 || o.bins < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "simulation_based_calibration: need at least two replications and bins");
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, o.seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  datamunge_status s = DATAMUNGE_OK;
  datamunge_bayes_SbcResult res;
  memset(&res, 0, sizeof res);
  size_t dim = 0, succ = 0, cap = 0;
  size_t* ranks = NULL; /* succ x dim, row-major */
  size_t *counts = NULL, *sim = NULL;
  double *expected = NULL, *null_dev = NULL;
  for (size_t rep = 0; rep < o.replications; ++rep) {
    const double* theta = NULL;
    size_t tdim = 0;
    if ((s = prior(&rng, user, &theta, &tdim)) != DATAMUNGE_OK) goto done;
    if (tdim == 0 || (dim != 0 && tdim != dim)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                          "simulation_based_calibration: prior draws must share a nonzero dimension");
      goto done;
    }
    const double* data = NULL;
    size_t dsize = 0;
    if ((s = simulate(theta, tdim, &rng, user, &data, &dsize)) != DATAMUNGE_OK) goto done;
    const double* const* rows = NULL;
    const size_t* row_sizes = NULL;
    size_t count = 0;
    bool failed = false;
    if ((s = fit(data, dsize, &rng, user, &rows, &row_sizes, &count, &failed)) != DATAMUNGE_OK) goto done;
    if (failed) {
      ++res.failures;
      continue;
    }
    if (count == 0 || (res.posterior_draws != 0 && count != res.posterior_draws)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                          "simulation_based_calibration: every fit must return the same number of draws");
      goto done;
    }
    for (size_t k = 0; k < count; ++k)
      if (row_sizes[k] != tdim) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                            "simulation_based_calibration: draw dimension differs from the prior");
        goto done;
      }
    if (dim == 0) {
      dim = tdim;
      res.posterior_draws = count;
    }
    if (succ + 1 > cap) {
      size_t c = cap ? 2 * cap : 16;
      if (c > SIZE_MAX / sizeof(size_t) / dim) goto oom;
      size_t* q = (size_t*)datamunge_realloc(ranks, c * dim * sizeof(size_t));
      if (!q) goto oom;
      ranks = q;
      cap = c;
    }
    for (size_t j = 0; j < dim; ++j) {
      size_t below = 0, equal = 0;
      for (size_t k = 0; k < count; ++k) {
        below += rows[k][j] < theta[j];
        equal += rows[k][j] == theta[j];
      }
      size_t extra = 0;
      if (equal) {
        double u = 0;
        if ((s = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
        const size_t pick = (size_t)(u * (double)(equal + 1));
        extra = pick < equal ? pick : equal;
      }
      ranks[succ * dim + j] = below + extra;
    }
    ++succ;
  }
  if (dim == 0 || succ < 2) {
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "simulation_based_calibration: too few successful fits");
    goto done;
  }
  {
    const size_t l = res.posterior_draws, n = succ;
    const size_t bins = o.bins < l + 1 ? o.bins : l + 1;
    expected = (double*)datamunge_calloc(bins, sizeof(double));
    counts = (size_t*)datamunge_alloc((l + 1) * sizeof(size_t));
    sim = (size_t*)datamunge_alloc(n * sizeof(size_t));
    null_dev = (double*)datamunge_alloc(o.ecdf_simulations * sizeof(double) + 1);
    res.parameters = (datamunge_bayes_SbcParameter*)datamunge_calloc(dim, sizeof(datamunge_bayes_SbcParameter));
    if (!expected || !counts || !sim || !null_dev || !res.parameters) goto oom;
    res.parameter_count = dim;
    for (size_t r = 0; r <= l; ++r) expected[r * bins / (l + 1)] += (double)n / (double)(l + 1);
    for (size_t q = 0; q < o.ecdf_simulations; ++q) {
      for (size_t i = 0; i < n; ++i) {
        double u = 0;
        if ((s = datamunge_random_uniform01(&rng, &u)) != DATAMUNGE_OK) goto done;
        const size_t v = (size_t)(u * (double)(l + 1));
        sim[i] = l < v ? l : v;
      }
      null_dev[q] = ecdf_deviation(sim, n, l, counts);
    }
    for (size_t j = 0; j < dim; ++j) {
      datamunge_bayes_SbcParameter* p = &res.parameters[j];
      p->ranks = (size_t*)datamunge_alloc(n * sizeof(size_t));
      p->histogram = (size_t*)datamunge_calloc(bins, sizeof(size_t));
      if (!p->ranks || !p->histogram) goto oom;
      p->rank_count = n;
      p->bins = bins;
      double mean = 0;
      for (size_t i = 0; i < n; ++i) {
        const size_t r = ranks[i * dim + j];
        p->ranks[i] = r;
        ++p->histogram[r * bins / (l + 1)];
        mean += (double)r / (double)l / (double)n;
      }
      p->mean_rank_fraction = mean;
      for (size_t b = 0; b < bins; ++b) {
        const double diff = (double)p->histogram[b] - expected[b];
        p->chi_squared += diff * diff / expected[b];
      }
      double cdf = 0;
      if ((s = datamunge_random_chi_squared_cdf(p->chi_squared, (double)(bins - 1), &cdf)) != DATAMUNGE_OK) goto done;
      p->chi_squared_p_value = 1 - cdf;
      p->ecdf_max_deviation = ecdf_deviation(p->ranks, n, l, counts);
      size_t exceed = 0;
      for (size_t q = 0; q < o.ecdf_simulations; ++q) exceed += null_dev[q] >= p->ecdf_max_deviation - 1e-12;
      p->ecdf_p_value = (1.0 + (double)exceed) / (1.0 + (double)o.ecdf_simulations);
    }
  }
  *out = res;
  memset(&res, 0, sizeof res);
  goto done;
oom:
  s = SBC_OOM();
done:
  datamunge_bayes_SbcResult_free(&res);
  datamunge_free(ranks);
  datamunge_free(counts);
  datamunge_free(sim);
  datamunge_free(expected);
  datamunge_free(null_dev);
  return s;
}

void datamunge_bayes_EcdfBand_free(datamunge_bayes_EcdfBand* b) {
  if (!b) return;
  datamunge_free(b->z);
  datamunge_free(b->lower);
  datamunge_free(b->upper);
  memset(b, 0, sizeof *b);
}

/* Stable merge sort of doubles ascending (no NaN). */
static void sort_doubles(double* v, double* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof(double));
    if (width > SIZE_MAX / 2) break;
  }
}

static datamunge_status tail(size_t count, size_t n, double z, double* out) {
  double below = 0, above = 1.0;
  DATAMUNGE_TRY(datamunge_random_binomial_cdf(count, n, z, &below));
  if (count != 0) {
    double c = 0;
    DATAMUNGE_TRY(datamunge_random_binomial_cdf(count - 1, n, z, &c));
    above = 1.0 - c;
  }
  const double m = above < below ? above : below;
  const double t = 2 * m;
  *out = t < 1.0 ? t : 1.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_uniform_ecdf_band(size_t n, size_t points, double alpha, size_t simulations,
                                                   uint64_t seed, datamunge_bayes_EcdfBand* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_ecdf_band: need at least one value");
  if (!(alpha > 0 && alpha < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_ecdf_band: alpha must be in (0, 1)");
  if (simulations < 10) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "uniform_ecdf_band: need at least 10 simulations");
  const size_t k = points == 0 ? (n < 100 ? n : 100) : points;
  datamunge_status s = DATAMUNGE_OK;
  datamunge_bayes_EcdfBand band;
  memset(&band, 0, sizeof band);
  double *u = NULL, *gammas = NULL, *tmp = NULL;
  const size_t big = n > simulations ? n : simulations;
  if (k > SIZE_MAX / sizeof(double) || big > SIZE_MAX / sizeof(double)) goto oom;
  band.z = (double*)datamunge_alloc(k * sizeof(double));
  band.lower = (double*)datamunge_alloc(k * sizeof(double));
  band.upper = (double*)datamunge_alloc(k * sizeof(double));
  u = (double*)datamunge_alloc(n * sizeof(double));
  gammas = (double*)datamunge_alloc(simulations * sizeof(double));
  tmp = (double*)datamunge_alloc(big * sizeof(double));
  if (!band.z || !band.lower || !band.upper || !u || !gammas || !tmp) goto oom;
  band.count = k;
  for (size_t i = 1; i <= k; ++i) band.z[i - 1] = (double)i / (double)(k + 1);
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
  for (size_t m = 0; m < simulations; ++m) {
    for (size_t i = 0; i < n; ++i)
      if ((s = datamunge_random_uniform01(&rng, &u[i])) != DATAMUNGE_OK) goto done;
    sort_doubles(u, tmp, n);
    double g = 1.0;
    size_t c = 0;
    for (size_t i = 0; i < k; ++i) {
      const double z = band.z[i];
      while (c < n && u[c] <= z) ++c;
      double t = 0;
      if ((s = tail(c, n, z, &t)) != DATAMUNGE_OK) goto done;
      g = t < g ? t : g;
    }
    gammas[m] = g;
  }
  sort_doubles(gammas, tmp, simulations);
  {
    const size_t idx = (size_t)(alpha * (double)simulations);
    band.gamma = gammas[simulations - 1 < idx ? simulations - 1 : idx];
  }
  for (size_t i = 0; i < k; ++i) {
    const double z = band.z[i];
    size_t lo = 0, hi = 0;
    if ((s = datamunge_random_binomial_quantile(band.gamma / 2, n, z, &lo)) != DATAMUNGE_OK ||
        (s = datamunge_random_binomial_quantile(1 - band.gamma / 2, n, z, &hi)) != DATAMUNGE_OK)
      goto done;
    band.lower[i] = (double)lo / (double)n - z;
    band.upper[i] = (double)hi / (double)n - z;
  }
  *out = band;
  memset(&band, 0, sizeof band);
  goto done;
oom:
  s = datamunge_error(DATAMUNGE_NO_MEMORY, "uniform_ecdf_band: out of memory");
done:
  datamunge_bayes_EcdfBand_free(&band);
  datamunge_free(u);
  datamunge_free(gammas);
  datamunge_free(tmp);
  return s;
}
