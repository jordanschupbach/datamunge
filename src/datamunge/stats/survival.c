/** @file survival.c
 *  @brief Kaplan-Meier, Prentice-Wilcoxon and Cox calculations on common tied-time risk sets
 *         (C port of survival.cpp).
 */
#include <datamunge/stats/survival.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ risk sets */

/** @brief Validates records and returns their indices stably sorted by ascending time.
 *  @param order Receives n indices (datamunge_alloc). */
static datamunge_status risk_order(const datamunge_stats_SurvivalObservation* data, size_t n, size_t** order) {
  size_t *idx, *tmp, i, width;
  *order = NULL;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival: no observations");
  for (i = 0; i < n; ++i)
    if (!isfinite(data[i].time) || data[i].time < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival: times must be finite and nonnegative");
  idx = (size_t*)datamunge_alloc(n * sizeof *idx);
  tmp = (size_t*)datamunge_alloc(n * sizeof *tmp);
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "survival: out of memory");
  }
  for (i = 0; i < n; ++i) idx[i] = i;
  /* Bottom-up stable merge sort by time. */
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = data[idx[b]].time < data[idx[a]].time ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
  datamunge_free(tmp);
  *order = idx;
  return DATAMUNGE_OK;
}

/** @brief End of the tied-time group starting at @p start; counts its events. */
static size_t group_end(const datamunge_stats_SurvivalObservation* data, size_t n, const size_t* order, size_t start,
                        size_t* events) {
  const double time = data[order[start]].time;
  size_t end = start;
  *events = 0;
  while (end < n && data[order[end]].time == time) *events += data[order[end++]].event;
  return end;
}

/* ------------------------------------------------------------------ Kaplan-Meier */

void datamunge_stats_KaplanMeierEstimate_clear(datamunge_stats_KaplanMeierEstimate* e) {
  if (!e) return;
  datamunge_free(e->points);
  memset(e, 0, sizeof *e);
}

datamunge_status datamunge_stats_kaplan_meier(const datamunge_stats_SurvivalObservation* data, size_t n,
                                             datamunge_stats_KaplanMeierEstimate* out) {
  size_t* order;
  size_t start, events;
  long double survival = 1, greenwood = 0;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(risk_order(data, n, &order));
  out->points = (datamunge_stats_KaplanMeierPoint*)datamunge_alloc(n * sizeof *out->points);
  if (!out->points) {
    datamunge_free(order);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "survival: out of memory");
  }
  for (start = 0; start < n;) {
    const size_t end = group_end(data, n, order, start, &events), risk = n - start;
    datamunge_stats_KaplanMeierPoint* p = &out->points[out->n_points++];
    const double time = data[order[start]].time;
    survival *= (long double)(risk - events) / risk;
    if (events < risk) greenwood += (long double)events / risk / (risk - events);
    p->time = time;
    p->at_risk = risk;
    p->events = events;
    p->censored = (end - start) - events;
    p->survival = (double)survival;
    p->standard_error = (double)(survival * sqrtl(greenwood));
    if (!out->has_median && survival <= 0.5L) out->has_median = true, out->median_time = time;
    start = end;
  }
  datamunge_free(order);
  return DATAMUNGE_OK;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = 1.0;
  return c;
}

datamunge_status datamunge_stats_kaplan_meier_plot(datamunge_plot_PlotBuilder* p,
                                                  const datamunge_stats_KaplanMeierEstimate* estimates, size_t n,
                                                  const datamunge_text* labels, size_t n_labels) {
  datamunge_plot_RGB colors[4];
  size_t i, j;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0 || (n_labels != 0 && n_labels != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival plot: empty estimates or label count mismatch");
  colors[0] = rgb(36, 105, 172), colors[1] = rgb(182, 83, 29), colors[2] = rgb(35, 125, 89), colors[3] = rgb(122, 73, 154);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Kaplan\xE2\x80\x93Meier survival estimates")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Follow-up time")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Survival probability")));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.17));
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    const datamunge_stats_KaplanMeierEstimate* e = &estimates[i];
    const size_t m = e->n_points, len = 1 + 2 * m;
    double *buf, *x, *y, *cx, *cy;
    size_t nc = 0;
    char group[48];
    datamunge_text label;
    const datamunge_plot_RGB color = colors[i % 4];
    if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival plot: empty curve");
    buf = (double*)datamunge_alloc((2 * len + 2 * m) * sizeof *buf);
    if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "survival plot: out of memory");
    x = buf, y = x + len, cx = y + len, cy = cx + m;
    x[0] = 0, y[0] = 1;
    for (j = 0; j < m; ++j) {
      const datamunge_stats_KaplanMeierPoint* pt = &e->points[j];
      x[1 + 2 * j] = pt->time, x[2 + 2 * j] = pt->time;
      y[1 + 2 * j] = y[2 * j], y[2 + 2 * j] = pt->survival;
      if (pt->censored > 0) cx[nc] = pt->time, cy[nc] = pt->survival, ++nc;
    }
    if (n_labels) {
      label = labels[i];
    } else {
      datamunge_text_snprintf(group, sizeof group, "Group %zu", i + 1);
      label = datamunge_text_of(group);
    }
    st = datamunge_plot_line(p, x, len, y, len, label, color, 2.0);
    if (st == DATAMUNGE_OK && nc) st = datamunge_plot_points(p, cx, nc, cy, nc, datamunge_text_n(NULL, 0), color, 3);
    datamunge_free(buf);
  }
  return st;
}

/* ------------------------------------------------------------------ Prentice-Wilcoxon */

datamunge_status datamunge_stats_prentice_wilcoxon_scores(const datamunge_stats_SurvivalObservation* data, size_t n,
                                                         double* scores) {
  size_t* order;
  size_t start, events, q;
  long double weight = 1, cumulative = 0;
  DATAMUNGE_TRY(risk_order(data, n, &order));
  for (start = 0; start < n;) {
    const size_t end = group_end(data, n, order, start, &events), risk = n - start;
    weight *= risk / ((long double)risk + events);
    cumulative += weight * events / risk;
    for (q = start; q < end; ++q)
      scores[order[q]] = (double)(cumulative - (data[order[q]].event ? weight : 0));
    start = end;
  }
  datamunge_free(order);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_prentice_wilcoxon_test(const datamunge_stats_SurvivalObservation* x, size_t nx,
                                                       const datamunge_stats_SurvivalObservation* y, size_t ny,
                                                       datamunge_stats_Alternative alternative,
                                                       datamunge_stats_HypothesisTestResult* out) {
  datamunge_stats_SurvivalObservation* pooled;
  double* scores;
  datamunge_stats_TestMoments mom;
  long double observed = 0.L, sd;
  size_t i;
  double p = 0;
  datamunge_status st;
  *out = datamunge_stats_HypothesisTestResult_init();
  DATAMUNGE_TRY(datamunge_stats_detail_check_alternative(alternative));
  if (nx == 0 || ny == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Prentice-Wilcoxon: both groups are required");
  pooled = (datamunge_stats_SurvivalObservation*)datamunge_alloc((nx + ny) * sizeof *pooled);
  scores = (double*)datamunge_alloc((nx + ny) * sizeof *scores);
  if (!pooled || !scores) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "Prentice-Wilcoxon: out of memory");
    goto done;
  }
  memcpy(pooled, x, nx * sizeof *pooled);
  memcpy(pooled + nx, y, ny * sizeof *pooled);
  st = datamunge_stats_prentice_wilcoxon_scores(pooled, nx + ny, scores);
  if (st != DATAMUNGE_OK) goto done;
  st = datamunge_stats_detail_test_moments(scores, nx + ny, &mom);
  if (st != DATAMUNGE_OK) goto done;
  if (!(mom.variance > 0)) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Prentice-Wilcoxon: no pooled score variation");
    goto done;
  }
  for (i = 0; i < nx; ++i) observed += scores[i];
  sd = sqrtl(mom.variance * nx * ny / (nx + ny));
  st = datamunge_stats_detail_normal_test_p((double)((observed - nx * mom.mean) / sd), alternative, &p);
  if (st != DATAMUNGE_OK) goto done;
  out->statistic = (double)observed;
  out->parameter1 = (double)nx;
  out->parameter2 = (double)ny;
  out->alternative = alternative;
  out->p_value = p;
  st = datamunge_stats_HypothesisTestResult_set_method(
      out, datamunge_text_of("Prentice-Wilcoxon survival test (normal approximation)"));
  if (st != DATAMUNGE_OK) datamunge_stats_HypothesisTestResult_clear(out);
done:
  datamunge_free(pooled);
  datamunge_free(scores);
  return st;
}

/* ------------------------------------------------------------------ Cox */

/** @brief Risk-set sums of weights and their first and second covariate moments. */
typedef struct CoxMoments {
  double total;   /**< Sum of weights. */
  double* first;  /**< Weighted covariate sums (p). */
  double* second; /**< Weighted outer-product sums, lower triangle (p x p row-major). */
} CoxMoments;

/** @brief Zeroes the moments. */
static void moments_zero(CoxMoments* m, size_t p) {
  size_t j;
  m->total = 0;
  for (j = 0; j < p; ++j) m->first[j] = 0;
  for (j = 0; j < p * p; ++j) m->second[j] = 0;
}

/** @brief Adds one standardized row at the given weight. */
static void moments_add(CoxMoments* m, size_t p, const double* x, double weight) {
  size_t j, k;
  m->total += weight;
  for (j = 0; j < p; ++j) {
    const double weighted = weight * x[j];
    m->first[j] += weighted;
    for (k = 0; k <= j; ++k) m->second[j * p + k] += weighted * x[k];
  }
}

/** @brief Rescales all moments by @p multiplier. */
static void moments_rescale(CoxMoments* m, size_t p, double multiplier) {
  size_t j, k;
  m->total *= multiplier;
  for (j = 0; j < p; ++j) {
    m->first[j] *= multiplier;
    for (k = 0; k <= j; ++k) m->second[j * p + k] *= multiplier;
  }
}

/** @brief Adds the deaths' moments into the risk set. */
static void moments_merge(CoxMoments* m, size_t p, const CoxMoments* d) {
  size_t j, k;
  m->total += d->total;
  for (j = 0; j < p; ++j) {
    m->first[j] += d->first[j];
    for (k = 0; k <= j; ++k) m->second[j * p + k] += d->second[j * p + k];
  }
}

/** @brief Partial log likelihood and derivatives at one coefficient vector. */
typedef struct CoxEvaluation {
  double likelihood;     /**< Partial log likelihood. */
  double* score;         /**< p first derivatives. */
  double* information;   /**< p x p negative second derivative, lower triangle. */
  double* increments;    /**< Baseline log hazard increments (one per event time). */
  size_t n_increments;   /**< Number of increments. */
} CoxEvaluation;

/** @brief Shared inputs and scratch of one Cox fit. */
typedef struct CoxProblem {
  const datamunge_stats_SurvivalObservation* obs; /**< Records. */
  size_t n;                                       /**< Number of records. */
  const size_t* order;                            /**< Indices sorted by time. */
  const size_t* starts;                           /**< Group starts in order (n_groups + 1). */
  size_t n_groups;                                /**< Number of distinct times. */
  const double* x;                                /**< Standardized rows (n x p). */
  size_t p;                                       /**< Covariates. */
  datamunge_stats_CoxTies ties;                   /**< Tie approximation. */
  CoxMoments risk, deaths;                        /**< Scratch moments. */
  double* eta;                                    /**< Scratch linear predictors (n). */
  double* means;                                  /**< Scratch means (p). */
} CoxProblem;

/** @brief log(exp(a) + exp(b)) for nonnegative quantities on the log scale. */
static double cox_log_add(double a, double b) {
  const double largest = a < b ? b : a;
  if (largest == -INFINITY) return largest;
  return largest + log1p(exp((b < a ? b : a) - largest));
}

/** @brief Sweeps risk sets once in descending time with locally scaled weights. */
static void evaluate_cox(CoxProblem* P, const double* beta, int baseline, CoxEvaluation* r) {
  const size_t p = P->p;
  size_t i, j, q, g;
  double reference = -INFINITY;
  r->likelihood = 0;
  r->n_increments = 0;
  for (j = 0; j < p; ++j) r->score[j] = 0;
  for (j = 0; j < p * p; ++j) r->information[j] = 0;
  moments_zero(&P->risk, p);
  moments_zero(&P->deaths, p);
  for (i = 0; i < P->n; ++i) {
    double s = 0.0;
    for (j = 0; j < p; ++j) s = s + P->x[i * p + j] * beta[j];
    P->eta[i] = s;
  }
  for (i = 0; i < P->n; ++i)
    if (!isfinite(P->eta[i])) {
      r->likelihood = -INFINITY;
      return;
    }
  for (g = P->n_groups; g-- > 0;) {
    const size_t* first = P->order + P->starts[g];
    const size_t count = P->starts[g + 1] - P->starts[g];
    double next_reference = reference, increment = -INFINITY, multiplicity;
    size_t event_count = 0, terms, k;
    for (q = 0; q < count; ++q) next_reference = next_reference < P->eta[first[q]] ? P->eta[first[q]] : next_reference;
    if (next_reference != reference) moments_rescale(&P->risk, p, exp(reference - next_reference));
    reference = next_reference;
    moments_rescale(&P->deaths, p, 0);
    for (q = 0; q < count; ++q) {
      const size_t idx = first[q];
      const double weight = exp(P->eta[idx] - reference);
      if (P->obs[idx].event) {
        moments_add(&P->deaths, p, P->x + idx * p, weight);
        r->likelihood += P->eta[idx] - reference;
        for (j = 0; j < p; ++j) r->score[j] += P->x[idx * p + j];
        ++event_count;
      } else {
        moments_add(&P->risk, p, P->x + idx * p, weight);
      }
    }
    terms = P->ties == DATAMUNGE_STATS_COX_TIES_BRESLOW && event_count ? 1 : event_count;
    multiplicity = P->ties == DATAMUNGE_STATS_COX_TIES_BRESLOW ? (double)event_count : 1.0;
    for (k = 0; k < terms; ++k) {
      const double fraction = (double)(event_count - k) / (double)event_count;
      const double denominator = P->risk.total + fraction * P->deaths.total;
      const double log_denominator = log(denominator);
      r->likelihood -= multiplicity * log_denominator;
      if (baseline) increment = cox_log_add(increment, log(multiplicity) - log_denominator - reference);
      for (j = 0; j < p; ++j) {
        P->means[j] = (P->risk.first[j] + fraction * P->deaths.first[j]) / denominator;
        r->score[j] -= multiplicity * P->means[j];
        for (q = 0; q <= j; ++q) {
          const double second = (P->risk.second[j * p + q] + fraction * P->deaths.second[j * p + q]) / denominator;
          r->information[j * p + q] += multiplicity * (second - P->means[j] * P->means[q]);
        }
      }
    }
    if (baseline && event_count) r->increments[r->n_increments++] = increment;
    moments_merge(&P->risk, p, &P->deaths);
  }
  for (i = 0, j = r->n_increments; i + 1 < j; ++i, --j) {
    const double t = r->increments[i];
    r->increments[i] = r->increments[j - 1];
    r->increments[j - 1] = t;
  }
}

void datamunge_stats_CoxPHFit_clear(datamunge_stats_CoxPHFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->reference);
  datamunge_free(fit->event_times);
  datamunge_free(fit->log_baseline_cumulative_hazard);
  memset(fit, 0, sizeof *fit);
}

/** @brief Whether all n values are finite. */
static int all_finite(const double* v, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (!isfinite(v[i])) return 0;
  return 1;
}

/** @brief The Newton iteration of cox_ph() after setup. */
static datamunge_status cox_newton(CoxProblem* P, const long double* scales, CoxEvaluation* cur, CoxEvaluation* prop,
                                   double* work, datamunge_stats_CoxPHFit* fit) {
  const size_t p = P->p;
  double *beta = work, *trial = beta + p, *initial_pivots = trial + p, *step = initial_pivots + p, *unit = step + p,
         *sol = unit + p, *L = sol + p;
  size_t j, i;
  for (j = 0; j < p; ++j) beta[j] = 0;
  evaluate_cox(P, beta, 0, cur);
  fit->null_log_likelihood = cur->likelihood;
  for (j = 0; j < p; ++j) initial_pivots[j] = 0;
  for (;;) {
    int ok = 0, accepted = 0;
    double max_step = 0.0, fraction;
    const datamunge_cmat_f64 Lv = datamunge_cmat_f64_of(L, p, p);
    for (j = 0; j < p * p; ++j) L[j] = 0;
    DATAMUNGE_TRY(datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cur->information, p, p),
                                                datamunge_mat_f64_of(L, p, p), &ok));
    if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: singular information matrix");
    for (j = 0; j < p; ++j) {
      const double pivot = L[j * p + j];
      if (fit->iterations == 0) initial_pivots[j] = sqrt(cur->information[j * p + j]);
      if (!isfinite(pivot) || pivot <= 1e-7 * initial_pivots[j])
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: singular information or monotone likelihood");
    }
    DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, ok, datamunge_cvec_f64_of(cur->score, p),
                                                                   datamunge_vec_f64_of(step, p)));
    if (!all_finite(step, p)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: Newton step is not finite");
    for (j = 0; j < p; ++j) {
      const double a = fabs(step[j]);
      max_step = max_step < a ? a : max_step;
    }
    if (max_step <= 1e-8) {
      for (j = 0; j < p; ++j) unit[j] = 0;
      for (j = 0; j < p; ++j) {
        unit[j] = 1;
        fit->coefficients[j] = (double)(beta[j] / scales[j]);
        DATAMUNGE_TRY(datamunge_linalg_CholeskyDecomposition_solve_f64(Lv, ok, datamunge_cvec_f64_of(unit, p),
                                                                       datamunge_vec_f64_of(sol, p)));
        fit->standard_errors[j] = (double)(sqrt(sol[j]) / scales[j]);
        unit[j] = 0;
        if (!isfinite(fit->coefficients[j]) || !isfinite(fit->standard_errors[j]))
          return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: estimates exceed the original scale's numeric range");
      }
      fit->log_likelihood = cur->likelihood;
      evaluate_cox(P, beta, 1, prop);
      for (i = 0; i < prop->n_increments; ++i) fit->log_baseline_cumulative_hazard[i] = prop->increments[i];
      for (i = 1; i < prop->n_increments; ++i)
        fit->log_baseline_cumulative_hazard[i] =
            cox_log_add(fit->log_baseline_cumulative_hazard[i - 1], fit->log_baseline_cumulative_hazard[i]);
      return DATAMUNGE_OK;
    }
    if (fit->iterations == 50) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: Newton iteration did not converge");
    for (j = 0; j < p; ++j) trial[j] = beta[j];
    for (fraction = 1; fraction >= 1.0 / 1048576; fraction *= 0.5) {
      for (j = 0; j < p; ++j) trial[j] = beta[j] + fraction * step[j];
      if (!all_finite(trial, p)) continue;
      evaluate_cox(P, trial, 0, prop);
      if (isfinite(prop->likelihood) &&
          prop->likelihood >= cur->likelihood - 8 * DBL_EPSILON * (1 + fabs(cur->likelihood))) {
        CoxEvaluation t = *cur;
        for (j = 0; j < p; ++j) beta[j] = trial[j];
        *cur = *prop;
        *prop = t;
        accepted = 1;
        break;
      }
    }
    if (!accepted) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: Newton step failed to improve the likelihood");
    ++fit->iterations;
  }
}

datamunge_status datamunge_stats_cox_ph(const datamunge_stats_SurvivalObservation* obs, size_t n,
                                       const datamunge_cvec_f64* covariates, size_t n_rows,
                                       datamunge_stats_CoxTies ties, datamunge_stats_CoxPHFit* out) {
  datamunge_stats_CoxPHFit fit;
  CoxProblem P;
  CoxEvaluation ev[2];
  size_t *order = NULL, *starts = NULL, p, i, j, start, events, n_groups = 0;
  long double *means = NULL, *scales = NULL;
  double *minima = NULL, *maxima = NULL, *x = NULL, *scratch = NULL;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (n_rows != n || n_rows == 0 || covariates[0].size == 0 ||
      (ties != DATAMUNGE_STATS_COX_TIES_EFRON && ties != DATAMUNGE_STATS_COX_TIES_BRESLOW))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "cox_ph: supply one covariate row per observation and a valid tie method");
  p = covariates[0].size;
  memset(&fit, 0, sizeof fit);
  fit.ties = ties;
  fit.p = p;
  DATAMUNGE_TRY(risk_order(obs, n, &order));
#define NOMEM()                                                         \
  do {                                                                  \
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "cox_ph: out of memory"); \
    goto done;                                                          \
  } while (0)
  starts = (size_t*)datamunge_alloc((n + 1) * sizeof *starts);
  fit.event_times = (double*)datamunge_alloc(n * sizeof(double));
  if (!starts || !fit.event_times) NOMEM();
  for (start = 0; start < n;) {
    const size_t end = group_end(obs, n, order, start, &events);
    starts[n_groups++] = start;
    if (events) fit.event_times[fit.n_event_times++] = obs[order[start]].time;
    start = end;
  }
  starts[n_groups] = n;
  if (fit.n_event_times == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cox_ph: at least one event is required");
    goto done;
  }
  means = (long double*)datamunge_calloc(p, sizeof *means);
  scales = (long double*)datamunge_calloc(p, sizeof *scales);
  minima = (double*)datamunge_alloc(p * sizeof *minima);
  maxima = (double*)datamunge_alloc(p * sizeof *maxima);
  x = (double*)datamunge_alloc(n * p * sizeof *x);
  fit.coefficients = (double*)datamunge_alloc(p * sizeof(double));
  fit.standard_errors = (double*)datamunge_alloc(p * sizeof(double));
  fit.reference = (double*)datamunge_alloc(p * sizeof(double));
  fit.log_baseline_cumulative_hazard = (double*)datamunge_alloc(fit.n_event_times * sizeof(double));
  if (!means || !scales || !minima || !maxima || !x || !fit.coefficients || !fit.standard_errors || !fit.reference ||
      !fit.log_baseline_cumulative_hazard)
    NOMEM();
  for (j = 0; j < p; ++j) minima[j] = maxima[j] = covariates[0].data[(ptrdiff_t)j * covariates[0].stride];
  for (i = 0; i < n; ++i) {
    const datamunge_cvec_f64 row = covariates[i];
    int ok = row.size == p;
    for (j = 0; ok && j < p; ++j) ok = isfinite(row.data[(ptrdiff_t)j * row.stride]);
    if (!ok) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cox_ph: covariate rows must have matching widths and finite values");
      goto done;
    }
    for (j = 0; j < p; ++j) {
      const double v = row.data[(ptrdiff_t)j * row.stride];
      means[j] += (long double)v / n;
      minima[j] = v < minima[j] ? v : minima[j];
      maxima[j] = maxima[j] < v ? v : maxima[j];
      x[i * p + j] = v;
    }
  }
  for (j = 0; j < p; ++j) fit.reference[j] = (double)means[j];
  for (i = 0; i < n; ++i)
    for (j = 0; j < p; ++j) {
      const long double a = fabsl((long double)x[i * p + j] - fit.reference[j]);
      scales[j] = scales[j] < a ? a : scales[j];
    }
  for (j = 0; j < p; ++j) {
    if (minima[j] == maxima[j] || !isfinite(scales[j])) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cox_ph: a covariate is constant or cannot be scaled");
      goto done;
    }
    for (i = 0; i < n; ++i) x[i * p + j] = (double)(((long double)x[i * p + j] - fit.reference[j]) / scales[j]);
  }
  /* Scratch: risk and deaths moments, eta, means, two evaluations, Newton work. */
  {
    const size_t mom = 1 + p + p * p, evs = p + p * p + n_groups, work = 6 * p + p * p;
    scratch = (double*)datamunge_alloc((2 * mom + n + p + 2 * evs + work) * sizeof *scratch);
    if (!scratch) NOMEM();
    P.risk.first = scratch, P.risk.second = P.risk.first + p;
    P.deaths.first = P.risk.second + p * p, P.deaths.second = P.deaths.first + p;
    P.eta = P.deaths.second + p * p + 2;
    P.means = P.eta + n;
    for (i = 0; i < 2; ++i) {
      ev[i].score = P.means + p + i * evs;
      ev[i].information = ev[i].score + p;
      ev[i].increments = ev[i].information + p * p;
      ev[i].n_increments = 0;
      ev[i].likelihood = 0;
    }
  }
  P.obs = obs, P.n = n, P.order = order, P.starts = starts, P.n_groups = n_groups, P.x = x, P.p = p, P.ties = ties;
  st = cox_newton(&P, scales, &ev[0], &ev[1], ev[1].increments + n_groups, &fit);
#undef NOMEM
done:
  datamunge_free(order);
  datamunge_free(starts);
  datamunge_free(means);
  datamunge_free(scales);
  datamunge_free(minima);
  datamunge_free(maxima);
  datamunge_free(x);
  datamunge_free(scratch);
  if (st == DATAMUNGE_OK)
    *out = fit;
  else
    datamunge_stats_CoxPHFit_clear(&fit);
  return st;
}

datamunge_status datamunge_stats_CoxPHFit_predict_survival(const datamunge_stats_CoxPHFit* fit, double time,
                                                          const double* covariates, size_t n, double* out) {
  size_t lo = 0, len = fit->n_event_times, j;
  long double log_hazard;
  if (!isfinite(time) || time < 0 || n != fit->p || !all_finite(covariates, n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "cox_ph: supply a finite nonnegative time and one finite value per covariate");
  /* upper_bound: first event time greater than time. */
  while (len > 0) {
    const size_t half = len / 2;
    if (time < fit->event_times[lo + half]) {
      len = half;
    } else {
      lo += half + 1;
      len -= half + 1;
    }
  }
  if (lo == 0) {
    *out = 1;
    return DATAMUNGE_OK;
  }
  log_hazard = fit->log_baseline_cumulative_hazard[lo - 1];
  for (j = 0; j < fit->p; ++j)
    log_hazard += (long double)fit->coefficients[j] * ((long double)covariates[j] - fit->reference[j]);
  *out = (double)expl(-expl(log_hazard));
  return DATAMUNGE_OK;
}
