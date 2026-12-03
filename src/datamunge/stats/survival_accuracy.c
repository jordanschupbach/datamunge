/** @file survival_accuracy.c
 *  @brief Censoring Kaplan-Meier weights, weighted pair counting and Brier scores. */

#include <datamunge/stats/survival_accuracy.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/** @brief A right-continuous step function (Kaplan-Meier estimate). */
typedef struct Step {
  double* times;  /**< Jump times, increasing. */
  double* values; /**< Value just after each time. */
  size_t size;    /**< Number of jumps. */
} Step;

/** @brief Index of the first element > t (upper bound). */
static size_t upper_bound(const double* v, size_t n, double t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (!(t < v[mid])) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Index of the first element >= t (lower bound). */
static size_t lower_bound(const double* v, size_t n, double t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Value at t. */
static double step_at(const Step* g, double t) {
  const size_t k = upper_bound(g->times, g->size, t);
  return k == 0 ? 1.0 : g->values[k - 1];
}

/** @brief Value just before t. */
static double step_before(const Step* g, double t) {
  const size_t k = lower_bound(g->times, g->size, t);
  return k == 0 ? 1.0 : g->values[k - 1];
}

/** @brief Bottom-up stable merge sort of record indices by time (tmp holds n entries). */
static void sort_by_time(const datamunge_stats_SurvivalObservation* obs, size_t* v, size_t* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = obs[v[b]].time < obs[v[a]].time ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Bottom-up merge sort of doubles (tmp holds n entries). */
static void sort_doubles(double* v, double* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Releases a step function. */
static void step_free(Step* g) {
  datamunge_free(g->times);
  g->times = g->values = NULL;
  g->size = 0;
}

/** @brief Validates observations, sorts them by time into @p order (n entries) and builds the
 *         censoring (censor = 1, event = 0) or event Kaplan-Meier estimate. */
static datamunge_status sorted_km(const datamunge_stats_SurvivalObservation* obs, size_t n, int censoring,
                                  const size_t* order, Step* out) {
  double s = 1, at_risk = (double)n;
  size_t k;
  out->size = 0;
  out->times = (double*)datamunge_alloc(2 * (n ? n : 1) * sizeof(double));
  if (!out->times) return datamunge_error(DATAMUNGE_NO_MEMORY, "survival accuracy: out of memory");
  out->values = out->times + n;
  for (k = 0; k < n;) {
    size_t end = k;
    if (censoring) {
      double censored = 0, failed = 0;
      while (end < n && obs[order[end]].time == obs[order[k]].time) {
        if (obs[order[end]].event) failed += 1;
        else censored += 1;
        ++end;
      }
      at_risk -= failed;
      if (censored > 0) {
        s *= 1 - censored / at_risk;
        out->times[out->size] = obs[order[k]].time;
        out->values[out->size++] = s;
      }
      at_risk -= censored;
    } else {
      double events = 0;
      while (end < n && obs[order[end]].time == obs[order[k]].time) events += obs[order[end++]].event;
      if (events > 0) {
        s *= 1 - events / at_risk;
        out->times[out->size] = obs[order[k]].time;
        out->values[out->size++] = s;
      }
      at_risk -= (double)(end - k);
    }
    k = end;
  }
  return DATAMUNGE_OK;
}

/** @brief Validates observations and returns their indices sorted by time (n entries, plus n of
 *         scratch). */
static datamunge_status validate_and_order(const datamunge_stats_SurvivalObservation* obs, size_t n,
                                           const char* caller, size_t** order) {
  size_t i;
  *order = NULL;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need observations", caller);
  for (i = 0; i < n; ++i)
    if (!isfinite(obs[i].time) || obs[i].time < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: times must be finite and nonnegative", caller);
  *order = (size_t*)datamunge_alloc(2 * n * sizeof **order);
  if (!*order) return datamunge_error(DATAMUNGE_NO_MEMORY, "survival accuracy: out of memory");
  for (i = 0; i < n; ++i) (*order)[i] = i;
  sort_by_time(obs, *order, *order + n, n);
  return DATAMUNGE_OK;
}

/** @brief Checks the evaluation grid and the matrix shape. */
static datamunge_status check_grid(size_t n, datamunge_cmat_f64 mat, const double* times, size_t m, const Step* g,
                                   const char* caller) {
  size_t i, k;
  if (m == 0 || mat.rows != n || mat.cols != m)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "%s: need one prediction column per time and one row per observation", caller);
  for (k = 0; k < m; ++k) {
    if (!isfinite(times[k]) || times[k] < 0 || (k > 0 && !(times[k] > times[k - 1])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: times must be finite, nonnegative and increasing",
                             caller);
    if (!(step_at(g, times[k]) > 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "%s: time beyond the support of the censoring distribution", caller);
  }
  for (i = 0; i < n; ++i)
    for (k = 0; k < m; ++k)
      if (!isfinite(datamunge_cmat_f64_get(mat, i, k)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: predictions must be finite", caller);
  return DATAMUNGE_OK;
}

/** @brief Left-step integral of values over the grid divided by its length. */
static double step_average(const double* times, const double* values, size_t m) {
  double area = 0;
  size_t k;
  if (m == 1) return values[0];
  for (k = 0; k + 1 < m; ++k) area += values[k] * (times[k + 1] - times[k]);
  return area / (times[m - 1] - times[0]);
}

datamunge_status datamunge_stats_time_dependent_auc(const datamunge_stats_SurvivalObservation* observations, size_t n,
                                                   datamunge_cmat_f64 risk, const double* times, size_t m, double* auc,
                                                   size_t* cases_out, size_t* controls_out) {
  static const char caller[] = "time_dependent_auc";
  Step g = {NULL, NULL, 0};
  size_t* order;
  double* controls;
  size_t i, k;
  datamunge_status st = validate_and_order(observations, n, caller, &order);
  if (st != DATAMUNGE_OK) return st;
  st = sorted_km(observations, n, 1, order, &g);
  datamunge_free(order);
  if (st != DATAMUNGE_OK) return st;
  st = check_grid(n, risk, times, m, &g, caller);
  if (st != DATAMUNGE_OK) {
    step_free(&g);
    return st;
  }
  controls = (double*)datamunge_alloc(2 * n * sizeof *controls);
  if (!controls) {
    step_free(&g);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "survival accuracy: out of memory");
  }
  for (k = 0; k < m; ++k) {
    const double t = times[k];
    /* Controls sorted by risk; each case adds the count below plus half the ties. */
    size_t n_controls = 0, cases = 0;
    double case_weight = 0, pairs = 0;
    for (i = 0; i < n; ++i)
      if (observations[i].time > t) controls[n_controls++] = datamunge_cmat_f64_get(risk, i, k);
    sort_doubles(controls, controls + n, n_controls);
    for (i = 0; i < n; ++i) {
      double w, r;
      size_t lower, upper;
      if (!(observations[i].event && observations[i].time <= t)) continue;
      ++cases;
      w = 1 / step_before(&g, observations[i].time);
      r = datamunge_cmat_f64_get(risk, i, k);
      lower = lower_bound(controls, n_controls, r);
      upper = upper_bound(controls, n_controls, r);
      case_weight += w;
      pairs += w * ((double)lower + 0.5 * (double)(upper - lower));
    }
    if (cases == 0 || n_controls == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "time_dependent_auc: every time needs cases and controls");
      break;
    }
    /* Control weights 1/G(t) are common to all controls and cancel. */
    auc[k] = pairs / (case_weight * (double)n_controls);
    cases_out[k] = cases;
    controls_out[k] = n_controls;
  }
  datamunge_free(controls);
  step_free(&g);
  return st;
}

datamunge_status datamunge_stats_brier_score(const datamunge_stats_SurvivalObservation* observations, size_t n,
                                            datamunge_cmat_f64 survival, const double* times, size_t m, double* brier,
                                            double* null_brier, datamunge_stats_BrierSummary* summary) {
  static const char caller[] = "brier_score";
  Step g = {NULL, NULL, 0}, km = {NULL, NULL, 0};
  size_t* order;
  size_t i, k;
  datamunge_status st = validate_and_order(observations, n, caller, &order);
  if (st != DATAMUNGE_OK) return st;
  st = sorted_km(observations, n, 1, order, &g);
  if (st == DATAMUNGE_OK) st = check_grid(n, survival, times, m, &g, caller);
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i)
    for (k = 0; k < m; ++k) {
      const double s = datamunge_cmat_f64_get(survival, i, k);
      if (s < 0 || s > 1) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "brier_score: predicted survival must lie in [0, 1]");
        break;
      }
    }
  /* Pooled Kaplan-Meier prediction for the benchmark. */
  if (st == DATAMUNGE_OK) st = sorted_km(observations, n, 0, order, &km);
  datamunge_free(order);
  if (st != DATAMUNGE_OK) {
    step_free(&g);
    step_free(&km);
    return st;
  }
  for (k = 0; k < m; ++k) {
    const double t = times[k], gt = step_at(&g, t), s0 = step_at(&km, t);
    double model = 0, null = 0;
    for (i = 0; i < n; ++i) {
      const datamunge_stats_SurvivalObservation* o = &observations[i];
      const double s = datamunge_cmat_f64_get(survival, i, k);
      if (o->time > t) {
        model += (1 - s) * (1 - s) / gt;
        null += (1 - s0) * (1 - s0) / gt;
      } else if (o->event) {
        const double w = 1 / step_before(&g, o->time);
        model += s * s * w;
        null += s0 * s0 * w;
      }
    }
    brier[k] = model / (double)n;
    null_brier[k] = null / (double)n;
  }
  summary->integrated = step_average(times, brier, m);
  summary->null_integrated = step_average(times, null_brier, m);
  summary->explained = summary->null_integrated > 0 ? 1 - summary->integrated / summary->null_integrated : 0.0;
  step_free(&g);
  step_free(&km);
  return DATAMUNGE_OK;
}
