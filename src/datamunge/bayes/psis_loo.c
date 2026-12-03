/** @file psis_loo.c
 *  @brief Generalized Pareto tail fitting, PSIS weights, PSIS-LOO and paired model comparison. */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/psis_loo.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief log(sum(exp(v))) shifted by the first maximum; a nonfinite maximum is returned as is. */
static double log_sum_exp(const double* v, size_t n) {
  size_t largest = 0;
  for (size_t i = 1; i < n; ++i)
    if (v[largest] < v[i]) largest = i;
  const double m = v[largest];
  if (!isfinite(m)) return m;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += exp(v[i] - m);
  return m + log(s);
}

/** @brief Buffers for one PSIS call on up to @p capacity draws. */
typedef struct workspace {
  size_t* order;   /* capacity */
  size_t* tmp;     /* capacity */
  double* excess;  /* capacity */
  double* theta;   /* capacity + 31 */
  double* l_theta; /* capacity + 31 */
} workspace;

static void workspace_free(workspace* w) {
  datamunge_free(w->order);
  datamunge_free(w->tmp);
  datamunge_free(w->excess);
  datamunge_free(w->theta);
  datamunge_free(w->l_theta);
}

static datamunge_status workspace_init(workspace* w, size_t capacity) {
  memset(w, 0, sizeof *w);
  if (capacity > SIZE_MAX / sizeof(double) - 31) return datamunge_error(DATAMUNGE_NO_MEMORY, "psis: out of memory");
  w->order = (size_t*)datamunge_alloc(capacity * sizeof(size_t));
  w->tmp = (size_t*)datamunge_alloc(capacity * sizeof(size_t));
  w->excess = (double*)datamunge_alloc(capacity * sizeof(double));
  w->theta = (double*)datamunge_alloc((capacity + 31) * sizeof(double));
  w->l_theta = (double*)datamunge_alloc((capacity + 31) * sizeof(double));
  if (!w->order || !w->tmp || !w->excess || !w->theta || !w->l_theta) {
    workspace_free(w);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "psis: out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Mean of log1p(-t x) over the excesses (the profile shape). */
static double profile_k(const double* x, size_t n, double t) {
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += log1p(-t * x[i]);
  return s / (double)n;
}

/** @brief Zhang-Stephens empirical Bayes generalized Pareto fit (loo::gpdfit) of ascending
 *         positive excesses; writes the adjusted shape and the scale. */
static void gpd_fit(const double* x, size_t n, workspace* w, double* k_out, double* sigma_out) {
  const double prior = 3;
  const size_t m = 30 + (size_t)floor(sqrt((double)n));
  const double xstar = x[(size_t)floor(n / 4.0 + 0.5) - 1];
  for (size_t j = 0; j < m; ++j) {
    w->theta[j] = 1 / x[n - 1] + (1 - sqrt((double)m / ((double)j + 0.5))) / prior / xstar;
    const double k = profile_k(x, n, w->theta[j]);
    w->l_theta[j] = (double)n * (log(-w->theta[j] / k) - k - 1);
  }
  const double norm = log_sum_exp(w->l_theta, m);
  double theta_hat = 0;
  for (size_t j = 0; j < m; ++j) theta_hat += w->theta[j] * exp(w->l_theta[j] - norm);
  double k = profile_k(x, n, theta_hat);
  const double sigma = -k / theta_hat;
  const double a = 10, nd = (double)n;
  k = k * nd / (nd + a) + a * 0.5 / (nd + a);
  if (isnan(k)) k = INFINITY;
  *k_out = k;
  *sigma_out = sigma;
}

/** @brief Stable merge sort of indices by ascending lw. */
static void sort_indices(size_t* a, size_t* tmp, size_t n, const double* lw) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = n - lo > width ? lo + width : n;
      const size_t hi = n - lo > 2 * width ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = lw[a[j]] < lw[a[i]] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
    if (width > SIZE_MAX / 4) break;
  }
}

/** @brief Validates the PSIS inputs. */
static datamunge_status psis_check(const double* log_ratios, size_t s, double relative_efficiency) {
  if (s < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pareto_smoothed_importance_sampling: need at least two draws");
  if (!(relative_efficiency > 0) || !isfinite(relative_efficiency))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pareto_smoothed_importance_sampling: r_eff must be positive");
  for (size_t i = 0; i < s; ++i)
    if (!isfinite(log_ratios[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pareto_smoothed_importance_sampling: log ratios must be finite");
  return DATAMUNGE_OK;
}

/** @brief PSIS into the caller buffer @p lw (s entries); @p out's log_weights is not touched. */
static datamunge_status psis(const double* log_ratios, size_t s, double relative_efficiency, double* lw,
                             workspace* w, datamunge_bayes_ParetoSmoothedWeights* out) {
  DATAMUNGE_TRY(psis_check(log_ratios, s, relative_efficiency));
  size_t largest = 0;
  for (size_t i = 1; i < s; ++i)
    if (log_ratios[largest] < log_ratios[i]) largest = i;
  const double top = log_ratios[largest];
  for (size_t i = 0; i < s; ++i) lw[i] = log_ratios[i] - top;
  out->pareto_k = INFINITY;
  out->pareto_sigma = NAN;
  out->tail_cutoff = NAN;
  out->tail_length = 0;
  const double sd = (double)s;
  const double a = 0.2 * sd, b = 3 * sqrt(sd / relative_efficiency);
  const size_t tail = (size_t)ceil(b < a ? b : a);
  if (tail >= 5 && tail < s) {
    for (size_t i = 0; i < s; ++i) w->order[i] = i;
    sort_indices(w->order, w->tmp, s, lw);
    const size_t first = s - tail;
    const double lo = lw[w->order[first]], hi = lw[w->order[s - 1]];
    if (fabs(hi - lo) >= DBL_EPSILON / 100) {
      const double exp_cutoff = exp(lw[w->order[first - 1]]);
      for (size_t j = 0; j < tail; ++j) w->excess[j] = exp(lw[w->order[first + j]]) - exp_cutoff;
      double k, sigma;
      gpd_fit(w->excess, tail, w, &k, &sigma);
      out->pareto_k = k;
      if (isfinite(k) && sigma > 0) {
        for (size_t j = 0; j < tail; ++j) {
          const double p = ((double)j + 0.5) / (double)tail;
          const double q = sigma * expm1(-k * log1p(-p)) / k;
          lw[w->order[first + j]] = log(q + exp_cutoff);
        }
        out->tail_length = tail;
        out->pareto_sigma = sigma;
        out->tail_cutoff = exp_cutoff;
      }
    }
  }
  for (size_t i = 0; i < s; ++i) lw[i] = 0.0 < lw[i] ? 0.0 : lw[i];
  const double norm = log_sum_exp(lw, s);
  double ss = 0;
  for (size_t i = 0; i < s; ++i) {
    lw[i] -= norm;
    ss += exp(2 * lw[i]);
  }
  out->size = s;
  out->effective_sample_size = relative_efficiency / ss;
  return DATAMUNGE_OK;
}

void datamunge_bayes_ParetoSmoothedWeights_free(datamunge_bayes_ParetoSmoothedWeights* weights) {
  if (!weights) return;
  datamunge_free(weights->log_weights);
  memset(weights, 0, sizeof *weights);
}

datamunge_status datamunge_bayes_pareto_smoothed_importance_sampling(const double* log_ratios, size_t size,
                                                                     double relative_efficiency,
                                                                     datamunge_bayes_ParetoSmoothedWeights* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(psis_check(log_ratios, size, relative_efficiency));
  workspace w;
  datamunge_bayes_ParetoSmoothedWeights r;
  memset(&r, 0, sizeof r);
  datamunge_status status;
  if (size > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "psis: out of memory");
  double* lw = (double*)datamunge_alloc(size * sizeof(double));
  if (!lw) return datamunge_error(DATAMUNGE_NO_MEMORY, "psis: out of memory");
  if ((status = workspace_init(&w, size)) != DATAMUNGE_OK) {
    datamunge_free(lw);
    return status;
  }
  status = psis(log_ratios, size, relative_efficiency, lw, &w, &r);
  workspace_free(&w);
  if (status != DATAMUNGE_OK) {
    datamunge_free(lw);
    return status;
  }
  r.log_weights = lw;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_pareto_k_threshold(size_t draws, double* out) {
  if (draws < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pareto_k_threshold: need at least two draws");
  const double t = 1 - 1 / log10((double)draws);
  *out = 0.7 < t ? 0.7 : t;
  return DATAMUNGE_OK;
}

void datamunge_bayes_PsisLooResult_free(datamunge_bayes_PsisLooResult* result) {
  if (!result) return;
  datamunge_free(result->pointwise);
  memset(result, 0, sizeof *result);
}

/** @brief sqrt(n) times the sample SD of the pointwise elpd (which = 0) or effective parameters
 *         (which = 1); NaN when n < 2. */
static double pointwise_se(const datamunge_bayes_PsisLooPoint* p, size_t n, int which) {
  if (n < 2) return NAN;
  double mean = 0, ss = 0;
  for (size_t i = 0; i < n; ++i) mean += (which ? p[i].effective_parameters : p[i].elpd) / (double)n;
  for (size_t i = 0; i < n; ++i) {
    const double v = which ? p[i].effective_parameters : p[i].elpd;
    ss += (v - mean) * (v - mean);
  }
  return sqrt((double)n * ss / (double)(n - 1));
}

datamunge_status datamunge_bayes_psis_loo(const double* const* log_likelihood, const size_t* sizes, size_t draws,
                                          const double* relative_efficiency, size_t relative_efficiency_size,
                                          datamunge_bayes_PsisLooResult* out) {
  memset(out, 0, sizeof *out);
  const size_t s = draws;
  if (s < 2 || sizes[0] == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "psis_loo: need at least two draws and one observation");
  const size_t n = sizes[0];
  for (size_t d = 0; d < s; ++d) {
    if (sizes[d] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "psis_loo: ragged log-likelihood rows");
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(log_likelihood[d][i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "psis_loo: log likelihoods must be finite");
  }
  if (relative_efficiency_size != 0 && relative_efficiency_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "psis_loo: one r_eff per observation is required");
  datamunge_bayes_PsisLooResult r;
  memset(&r, 0, sizeof r);
  DATAMUNGE_TRY(datamunge_bayes_pareto_k_threshold(s, &r.k_threshold));
  if (s > SIZE_MAX / sizeof(double) / 4 || n > SIZE_MAX / sizeof(datamunge_bayes_PsisLooPoint))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "psis_loo: out of memory");
  double* buffer = (double*)datamunge_alloc(4 * s * sizeof(double));
  r.pointwise = (datamunge_bayes_PsisLooPoint*)datamunge_alloc(n * sizeof(datamunge_bayes_PsisLooPoint));
  workspace w;
  datamunge_status status = DATAMUNGE_OK;
  if (!buffer || !r.pointwise) {
    datamunge_free(buffer);
    datamunge_free(r.pointwise);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "psis_loo: out of memory");
  }
  if ((status = workspace_init(&w, s)) != DATAMUNGE_OK) {
    datamunge_free(buffer);
    datamunge_free(r.pointwise);
    return status;
  }
  double* ll = buffer;
  double* ratio = ll + s;
  double* terms = ratio + s;
  double* lw = terms + s;
  for (size_t i = 0; i < n; ++i) {
    for (size_t d = 0; d < s; ++d) {
      ll[d] = log_likelihood[d][i];
      ratio[d] = -ll[d];
    }
    datamunge_bayes_ParetoSmoothedWeights weights;
    status = psis(ratio, s, relative_efficiency_size == 0 ? 1.0 : relative_efficiency[i], lw, &w, &weights);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t d = 0; d < s; ++d) terms[d] = ll[d] + lw[d];
    datamunge_bayes_PsisLooPoint p;
    p.elpd = log_sum_exp(terms, s);
    const double lpd = log_sum_exp(ll, s) - log((double)s);
    p.effective_parameters = lpd - p.elpd;
    p.pareto_k = weights.pareto_k;
    p.effective_sample_size = weights.effective_sample_size;
    r.lpd += lpd;
    r.elpd_loo += p.elpd;
    r.p_loo += p.effective_parameters;
    r.high_k += p.pareto_k > r.k_threshold;
    r.pointwise[i] = p;
  }
  r.pointwise_size = n;
  r.se_elpd_loo = pointwise_se(r.pointwise, n, 0);
  r.se_p_loo = pointwise_se(r.pointwise, n, 1);
  r.looic = -2 * r.elpd_loo;
  r.se_looic = 2 * r.se_elpd_loo;
done:
  workspace_free(&w);
  datamunge_free(buffer);
  if (status != DATAMUNGE_OK) {
    datamunge_free(r.pointwise);
    return status;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_loo_compare(const datamunge_bayes_PsisLooPoint* first, size_t first_size,
                                             const datamunge_bayes_PsisLooPoint* second, size_t second_size,
                                             datamunge_bayes_LooComparison* out) {
  const size_t n = first_size;
  if (n != second_size || n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loo_compare: fits must score the same (at least two) observations");
  double mean = 0;
  for (size_t i = 0; i < n; ++i) mean += (second[i].elpd - first[i].elpd) / (double)n;
  double ss = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = second[i].elpd - first[i].elpd;
    ss += (d - mean) * (d - mean);
  }
  out->elpd_diff = mean * (double)n;
  out->se_diff = sqrt((double)n * ss / (double)(n - 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_loo_pit(const double* const* log_likelihood, const size_t* sizes, size_t draws,
                                         const double* const* predictive_cdf, const size_t* cdf_sizes,
                                         size_t cdf_draws, const double* relative_efficiency,
                                         size_t relative_efficiency_size, double** pit, size_t* pit_size) {
  *pit = NULL;
  *pit_size = 0;
  const size_t s = draws;
  if (s < 2 || cdf_draws != s) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loo_pit: need matching draws (at least 2)");
  const size_t n = sizes[0];
  for (size_t d = 0; d < s; ++d)
    if (sizes[d] != n || cdf_sizes[d] != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loo_pit: rows differ in length");
  if (relative_efficiency_size != 0 && relative_efficiency_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "loo_pit: one relative efficiency per observation");
  if (n == 0) return DATAMUNGE_OK;
  if (s > SIZE_MAX / sizeof(double) / 2 || n > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "loo_pit: out of memory");
  double* result = (double*)datamunge_alloc(n * sizeof(double));
  double* buffer = (double*)datamunge_alloc(2 * s * sizeof(double));
  workspace w;
  datamunge_status status = DATAMUNGE_OK;
  if (!result || !buffer) {
    datamunge_free(result);
    datamunge_free(buffer);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "loo_pit: out of memory");
  }
  if ((status = workspace_init(&w, s)) != DATAMUNGE_OK) {
    datamunge_free(result);
    datamunge_free(buffer);
    return status;
  }
  double* ratios = buffer;
  double* lw = buffer + s;
  for (size_t i = 0; i < n; ++i) {
    for (size_t d = 0; d < s; ++d) ratios[d] = -log_likelihood[d][i];
    datamunge_bayes_ParetoSmoothedWeights weights;
    status = psis(ratios, s, relative_efficiency_size == 0 ? 1.0 : relative_efficiency[i], lw, &w, &weights);
    if (status != DATAMUNGE_OK) break;
    double v = 0;
    for (size_t d = 0; d < s; ++d) v += exp(lw[d]) * predictive_cdf[d][i];
    result[i] = v < 0.0 ? 0.0 : (1.0 < v ? 1.0 : v);
  }
  workspace_free(&w);
  datamunge_free(buffer);
  if (status != DATAMUNGE_OK) {
    datamunge_free(result);
    return status;
  }
  *pit = result;
  *pit_size = n;
  return DATAMUNGE_OK;
}
