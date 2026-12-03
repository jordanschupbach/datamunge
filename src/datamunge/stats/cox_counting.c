/** @file cox_counting.c
 *  @brief Sweep-based risk-set sums for the counting-process partial likelihood and Newton fitting. */

#include <datamunge/stats/cox_counting.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <string.h>

/* ------------------------------------------------------------------ small helpers */

/** @brief Allocates @p count elements of @p size bytes (at least one element). */
static void* alloc_n(size_t count, size_t size) { return datamunge_alloc((count ? count : 1) * size); }

/** @brief Allocates zeroed doubles (at least one). */
static double* zeros(size_t count) {
  double* p = (double*)alloc_n(count, sizeof(double));
  size_t i;
  if (p)
    for (i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

/** @brief The out-of-memory error. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "cox_counting: out of memory"); }

/** @brief Bottom-up merge sort of ints (tmp holds n entries). */
static void sort_ints(int* v, int* tmp, size_t n) {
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

/** @brief Stable merge sort of indices by key: decreasing (descending != 0) or increasing. */
static void sort_indices(const double* key, int descending, size_t* v, size_t* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) {
        const int take_b = descending ? key[v[b]] > key[v[a]] : key[v[b]] < key[v[a]];
        tmp[k++] = take_b ? v[b++] : v[a++];
      }
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Index of the first element >= t. */
static size_t lower_bound_d(const double* v, size_t n, double t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Index of the first element > t. */
static size_t upper_bound_d(const double* v, size_t n, double t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (!(t < v[mid])) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Index of the first element >= t among ints. */
static size_t lower_bound_i(const int* v, size_t n, int t) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Sorted distinct copy of @p labels (or a single 0 when @p labels is NULL).
 *  @param out Receives the distinct labels (datamunge_alloc).  @param count Their number. */
static datamunge_status distinct_labels(const int* labels, size_t n, int** out, size_t* count) {
  int *v, *tmp;
  size_t i, m = 0;
  *out = NULL;
  *count = 0;
  v = (int*)alloc_n(n, sizeof *v);
  tmp = (int*)alloc_n(n, sizeof *tmp);
  if (!v || !tmp) {
    datamunge_free(v);
    datamunge_free(tmp);
    return no_memory();
  }
  for (i = 0; i < n; ++i) v[i] = labels ? labels[i] : 0;
  sort_ints(v, tmp, n);
  datamunge_free(tmp);
  for (i = 0; i < n; ++i)
    if (m == 0 || v[m - 1] != v[i]) v[m++] = v[i];
  *out = v;
  *count = m;
  return DATAMUNGE_OK;
}

/** @brief Chi-square test from a statistic. */
static datamunge_stats_ChiSquareTest chi_square(double statistic, size_t df) {
  datamunge_stats_ChiSquareTest t;
  t.statistic = statistic;
  t.degrees_of_freedom = df;
  t.p_value = datamunge_stats_detail_chi_squared_test_survival(statistic < 0.0 ? 0.0 : statistic, (double)df);
  return t;
}

/** @brief Quadratic form v' A v (A is p x p row-major). */
static double quadratic(const double* a, const double* v, size_t p) {
  double s = 0;
  size_t i, j;
  for (i = 0; i < p; ++i)
    for (j = 0; j < p; ++j) s += v[i] * a[i * p + j] * v[j];
  return s;
}

/** @brief Cholesky factor of a p x p matrix into L (p x p); *ok is 0 if not positive definite. */
static datamunge_status cholesky(const double* a, size_t p, double* L, int* ok) {
  return datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, p, p), datamunge_mat_f64_of(L, p, p), ok);
}

/** @brief Solves L L' x = b. */
static datamunge_status cholesky_solve(const double* L, size_t p, const double* b, double* x) {
  return datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), 1,
                                                          datamunge_cvec_f64_of(b, p), datamunge_vec_f64_of(x, p));
}

/** @brief Inverts a symmetric positive definite p x p matrix into @p inverse.
 *  @return DATAMUNGE_RUNTIME_ERROR ("fit_cox_counting: information matrix is singular") if not SPD. */
static datamunge_status spd_inverse(const double* a, size_t p, double* inverse) {
  double *L = (double*)alloc_n(p * p, sizeof(double)), *unit = zeros(p), *column = zeros(p);
  datamunge_status st = DATAMUNGE_OK;
  size_t i, j;
  int ok = 0;
  if (!L || !unit || !column) st = no_memory();
  if (st == DATAMUNGE_OK) st = cholesky(a, p, L, &ok);
  if (st == DATAMUNGE_OK && !ok)
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_cox_counting: information matrix is singular");
  for (j = 0; j < p && st == DATAMUNGE_OK; ++j) {
    for (i = 0; i < p; ++i) unit[i] = 0.0;
    unit[j] = 1;
    st = cholesky_solve(L, p, unit, column);
    for (i = 0; i < p && st == DATAMUNGE_OK; ++i) inverse[i * p + j] = column[i];
  }
  datamunge_free(L);
  datamunge_free(unit);
  datamunge_free(column);
  return st;
}

/* ------------------------------------------------------------------ layout */

/** @brief Sorted views of one stratum's records. */
typedef struct Stratum {
  int label;            /**< Stratum label. */
  size_t m;             /**< Number of records. */
  size_t* by_stop;      /**< Record indices by decreasing stop. */
  size_t* by_start;     /**< Record indices by decreasing start. */
  size_t n_times;       /**< Distinct event times. */
  double* times;        /**< Distinct event times, decreasing. */
  size_t* death_offset; /**< n_times + 1 offsets into deaths. */
  size_t* deaths;       /**< Records with an event, grouped by time. */
  size_t time_offset;   /**< Index of the stratum's first event time over all strata. */
  size_t n_deaths;      /**< Number of events. */
} Stratum;

/** @brief Data shared by every likelihood evaluation. */
typedef struct Layout {
  size_t n;          /**< Number of records. */
  size_t p;          /**< Number of covariates. */
  double* x;         /**< n x p covariates centered at their column means. */
  double* start;     /**< Interval starts. */
  double* stop;      /**< Interval stops. */
  size_t n_strata;   /**< Number of strata. */
  Stratum* strata;   /**< Per-stratum sweeps, by increasing label. */
  size_t n_times;    /**< Event times over all strata. */
  size_t* index;     /**< Storage of the index arrays. */
  double* times;     /**< Storage of the event times. */
} Layout;

/** @brief Releases a layout. */
static void layout_free(Layout* d) {
  datamunge_free(d->x);
  datamunge_free(d->start);
  datamunge_free(d->strata);
  datamunge_free(d->index);
  datamunge_free(d->times);
  memset(d, 0, sizeof *d);
}

/** @brief X(i, a) of the covariate view. */
#define COV(m, i, a) datamunge_cmat_f64_get((m), (i), (a))

/** @brief Validates the data and builds centered covariates and per-stratum sorted sweeps.
 *  @param reference Receives the p covariate column means (caller buffer).
 *  @param events Receives the number of events. */
static datamunge_status make_layout(const datamunge_stats_CountingRecord* records, size_t n,
                                    datamunge_cmat_f64 covariates, const int* strata, double* reference,
                                    size_t* events, const char* caller, Layout* d) {
  const size_t p = covariates.cols;
  int* distinct = NULL;
  size_t i, a, s, n_distinct = 0, cursor;
  size_t *scratch = NULL, *fill = NULL;
  datamunge_status st;
  memset(d, 0, sizeof *d);
  d->n = n;
  d->p = p;
  for (a = 0; a < p; ++a) reference[a] = 0.0;
  *events = 0;
  d->x = (double*)alloc_n(n * p, sizeof(double));
  d->start = (double*)alloc_n(2 * n, sizeof(double));
  if (!d->x || !d->start) {
    layout_free(d);
    return no_memory();
  }
  d->stop = d->start + n;
  for (i = 0; i < n; ++i) {
    const datamunge_stats_CountingRecord* r = &records[i];
    if (!isfinite(r->start) || !isfinite(r->stop) || !(r->start < r->stop)) {
      layout_free(d);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: intervals need finite start < stop", caller);
    }
    d->start[i] = r->start;
    d->stop[i] = r->stop;
    for (a = 0; a < p; ++a) {
      const double v = COV(covariates, i, a);
      d->x[i * p + a] = v;
      if (!isfinite(v)) {
        layout_free(d);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: covariates must be finite", caller);
      }
      reference[a] += v / (double)n;
    }
  }
  for (i = 0; i < n; ++i)
    for (a = 0; a < p; ++a) d->x[i * p + a] -= reference[a];
  st = distinct_labels(strata, n, &distinct, &n_distinct);
  if (st != DATAMUNGE_OK) {
    layout_free(d);
    return st;
  }
  d->n_strata = n_distinct;
  d->strata = (Stratum*)alloc_n(n_distinct, sizeof(Stratum));
  /* by_stop (n), by_start (n), deaths (n), death offsets (n + strata). */
  d->index = (size_t*)alloc_n(4 * n + n_distinct, sizeof(size_t));
  d->times = (double*)alloc_n(n, sizeof(double));
  scratch = (size_t*)alloc_n(n, sizeof(size_t));
  fill = (size_t*)alloc_n(n_distinct, sizeof(size_t));
  if (!d->strata || !d->index || !d->times || !scratch || !fill) {
    datamunge_free(distinct);
    datamunge_free(scratch);
    datamunge_free(fill);
    layout_free(d);
    return no_memory();
  }
  memset(d->strata, 0, n_distinct * sizeof(Stratum));
  for (s = 0; s < n_distinct; ++s) d->strata[s].label = distinct[s];
  for (i = 0; i < n; ++i) d->strata[lower_bound_i(distinct, n_distinct, strata ? strata[i] : 0)].m++;
  cursor = 0;
  for (s = 0; s < n_distinct; ++s) {
    Stratum* t = &d->strata[s];
    t->by_stop = d->index + cursor;
    t->by_start = d->index + n + cursor;
    t->deaths = d->index + 2 * n + cursor;
    t->death_offset = d->index + 3 * n + cursor + s;
    t->times = d->times + cursor;
    fill[s] = 0;
    cursor += t->m;
  }
  for (i = 0; i < n; ++i) {
    Stratum* t = &d->strata[lower_bound_i(distinct, n_distinct, strata ? strata[i] : 0)];
    t->by_stop[fill[t - d->strata]] = i;
    t->by_start[fill[t - d->strata]++] = i;
  }
  datamunge_free(distinct);
  datamunge_free(fill);
  cursor = 0;
  for (s = 0; s < n_distinct; ++s) {
    Stratum* t = &d->strata[s];
    size_t k, n_dead = 0;
    sort_indices(d->stop, 1, t->by_stop, scratch, t->m);
    sort_indices(d->start, 1, t->by_start, scratch, t->m);
    t->n_times = 0;
    t->time_offset = cursor;
    for (k = 0; k < t->m; ++k) {
      const size_t r = t->by_stop[k];
      if (!records[r].event) continue;
      ++*events;
      if (t->n_times == 0 || t->times[t->n_times - 1] != d->stop[r]) {
        t->times[t->n_times] = d->stop[r];
        t->death_offset[t->n_times++] = n_dead;
      }
      t->deaths[n_dead++] = r;
    }
    t->death_offset[t->n_times] = n_dead;
    t->n_deaths = n_dead;
    cursor += t->n_times;
  }
  d->n_times = cursor;
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ evaluation */

/** @brief Risk-set moments at one event time, kept for residuals and diagnostics. */
typedef struct Moment {
  size_t stratum;           /**< Index into Layout::strata. */
  double time;              /**< Event time. */
  const size_t* deaths;     /**< Records failing at the time. */
  size_t n_deaths;          /**< Their number. */
  double* mean;             /**< Average over tie fractions of the weighted mean covariates (p). */
  double* variance;         /**< Sum over tie fractions of the weighted covariance (p x p). */
  double hazard;            /**< Sum_k 1/S0k over tie fractions. */
  double* hazard_mean;      /**< Sum_k xbar_k/S0k (p). */
  double dead_hazard;       /**< Sum_k (1 - f_k)/S0k. */
  double* dead_hazard_mean; /**< Sum_k (1 - f_k) xbar_k/S0k (p). */
} Moment;

/** @brief Log partial likelihood, score, information and baseline increments. */
typedef struct Evaluation {
  double log_likelihood; /**< Log partial likelihood. */
  double* score;         /**< Gradient (p). */
  double* information;   /**< Negative Hessian (p x p). */
  double* increments;    /**< Hazard increments per event time (stratum order, decreasing time). */
  Moment* moments;       /**< Per event time, if requested. */
  double* moment_data;   /**< Storage of the moment arrays. */
  double shift;          /**< Linear-predictor shift used in the risk weights. */
} Evaluation;

/** @brief Releases an evaluation. */
static void evaluation_free(Evaluation* e) {
  datamunge_free(e->score);
  datamunge_free(e->information);
  datamunge_free(e->increments);
  datamunge_free(e->moments);
  datamunge_free(e->moment_data);
  memset(e, 0, sizeof *e);
}

/** @brief Running weighted sums over a risk set. */
typedef struct Sums {
  double s0;  /**< Sum of weights. */
  double* s1; /**< Weighted covariate sums (p). */
  double* s2; /**< Weighted outer-product sums (p x p, lower triangle used). */
} Sums;

/** @brief Zeroes the sums. */
static void sums_zero(Sums* s, size_t p) {
  size_t a;
  s->s0 = 0;
  for (a = 0; a < p; ++a) s->s1[a] = 0.0;
  for (a = 0; a < p * p; ++a) s->s2[a] = 0.0;
}

/** @brief Adds (or with a negative weight removes) one record. */
static void sums_add(Sums* s, const double* x, size_t p, size_t i, double w) {
  size_t a, b;
  s->s0 += w;
  for (a = 0; a < p; ++a) {
    s->s1[a] += w * x[i * p + a];
    for (b = 0; b <= a; ++b) s->s2[a * p + b] += w * x[i * p + a] * x[i * p + b];
  }
}

/** @brief Evaluates the partial likelihood at beta by sweeping event times downward. */
static datamunge_status evaluate(const Layout* d, const double* beta, datamunge_stats_CoxTies ties, int keep_moments,
                                 Evaluation* e) {
  const size_t n = d->n, p = d->p;
  double *eta = zeros(n), *w = (double*)alloc_n(n, sizeof(double)), *sums = zeros(2 * (p + p * p)),
         *s1 = zeros(p);
  char* active = (char*)alloc_n(n, 1);
  Sums risk, dead;
  double shift;
  size_t i, a, b, si, mi = 0;
  memset(e, 0, sizeof *e);
  e->score = zeros(p);
  e->information = zeros(p * p);
  e->increments = (double*)alloc_n(d->n_times, sizeof(double));
  if (keep_moments) {
    e->moments = (Moment*)alloc_n(d->n_times, sizeof(Moment));
    e->moment_data = zeros(d->n_times * (3 * p + p * p));
  }
  if (!eta || !w || !sums || !s1 || !active || !e->score || !e->information || !e->increments ||
      (keep_moments && (!e->moments || !e->moment_data))) {
    datamunge_free(eta);
    datamunge_free(w);
    datamunge_free(sums);
    datamunge_free(s1);
    datamunge_free(active);
    evaluation_free(e);
    return no_memory();
  }
  memset(active, 0, n);
  risk.s1 = sums;
  risk.s2 = sums + p;
  dead.s1 = sums + p + p * p;
  dead.s2 = sums + 2 * p + p * p;
  for (i = 0; i < n; ++i)
    for (a = 0; a < p; ++a) eta[i] += d->x[i * p + a] * beta[a];
  shift = eta[0];
  for (i = 1; i < n; ++i)
    if (shift < eta[i]) shift = eta[i];
  for (i = 0; i < n; ++i) w[i] = exp(eta[i] - shift);
  e->log_likelihood = 0;
  for (si = 0; si < d->n_strata; ++si) {
    const Stratum* stratum = &d->strata[si];
    const size_t m = stratum->m;
    double peak = 0;
    size_t next_stop = 0, next_start = 0, k;
    sums_zero(&risk, p);
    for (k = 0; k < stratum->n_times; ++k) {
      const double t = stratum->times[k];
      const size_t* deaths = stratum->deaths + stratum->death_offset[k];
      const size_t n_dead = stratum->death_offset[k + 1] - stratum->death_offset[k];
      const double dd = (double)n_dead;
      double increment = 0;
      int removed = 0;
      size_t j;
      Moment* moment = keep_moments ? &e->moments[mi] : NULL;
      for (; next_stop < m && d->stop[stratum->by_stop[next_stop]] >= t; ++next_stop) {
        const size_t r = stratum->by_stop[next_stop];
        active[r] = 1;
        sums_add(&risk, d->x, p, r, w[r]);
      }
      for (; next_start < m && d->start[stratum->by_start[next_start]] >= t; ++next_start) {
        const size_t r = stratum->by_start[next_start];
        if (active[r]) {
          active[r] = 0;
          sums_add(&risk, d->x, p, r, -w[r]);
          removed = 1;
        }
      }
      peak = peak < risk.s0 ? risk.s0 : peak;
      if (removed && risk.s0 < 1e-6 * peak) {
        size_t q;
        sums_zero(&risk, p);
        for (q = 0; q < m; ++q)
          if (active[stratum->by_stop[q]]) sums_add(&risk, d->x, p, stratum->by_stop[q], w[stratum->by_stop[q]]);
        peak = risk.s0;
      }
      sums_zero(&dead, p);
      for (j = 0; j < n_dead; ++j) {
        const size_t r = deaths[j];
        sums_add(&dead, d->x, p, r, w[r]);
        e->log_likelihood += eta[r] - shift;
        for (a = 0; a < p; ++a) e->score[a] += d->x[r * p + a];
      }
      if (moment) {
        double* base = e->moment_data + mi * (3 * p + p * p);
        moment->stratum = si;
        moment->time = t;
        moment->deaths = deaths;
        moment->n_deaths = n_dead;
        moment->mean = base;
        moment->variance = base + p;
        moment->hazard_mean = base + p + p * p;
        moment->dead_hazard_mean = base + 2 * p + p * p;
        moment->hazard = 0;
        moment->dead_hazard = 0;
      }
      for (j = 0; j < n_dead; ++j) {
        const double f = ties == DATAMUNGE_STATS_COX_TIES_EFRON ? (double)j / dd : 0.0;
        const double s0 = risk.s0 - f * dead.s0;
        e->log_likelihood -= log(s0);
        increment += 1 / s0;
        for (a = 0; a < p; ++a) {
          s1[a] = (risk.s1[a] - f * dead.s1[a]) / s0;
          e->score[a] -= s1[a];
        }
        for (a = 0; a < p; ++a)
          for (b = 0; b <= a; ++b) {
            const double v = (risk.s2[a * p + b] - f * dead.s2[a * p + b]) / s0 - s1[a] * s1[b];
            e->information[a * p + b] += v;
            if (moment) {
              moment->variance[a * p + b] += v;
              moment->variance[b * p + a] = moment->variance[a * p + b];
            }
          }
        if (moment) {
          moment->hazard += 1 / s0;
          moment->dead_hazard += (1 - f) / s0;
          for (a = 0; a < p; ++a) {
            moment->mean[a] += s1[a] / dd;
            moment->hazard_mean[a] += s1[a] / s0;
            moment->dead_hazard_mean[a] += (1 - f) * s1[a] / s0;
          }
        }
      }
      e->increments[stratum->time_offset + k] = increment * exp(-shift);
      ++mi;
    }
  }
  for (a = 0; a < p; ++a)
    for (b = 0; b < a; ++b) e->information[b * p + a] = e->information[a * p + b];
  e->shift = shift;
  datamunge_free(eta);
  datamunge_free(w);
  datamunge_free(sums);
  datamunge_free(s1);
  datamunge_free(active);
  return DATAMUNGE_OK;
}

/** @brief Score residuals of every record (Efron fractions as survival's `coxscore`).
 *  @param r Receives n x p residuals (zeroed by the caller). */
static datamunge_status score_residuals(const Layout* d, const double* beta, const Evaluation* e, double* r) {
  const size_t n = d->n, p = d->p, T = d->n_times;
  double *w = (double*)alloc_n(n, sizeof(double)), *times = (double*)alloc_n(T, sizeof(double)),
         *cum_h = (double*)alloc_n(T, sizeof(double)), *cum_hx = (double*)alloc_n(T * p, sizeof(double));
  size_t i, a, s, k;
  if (!w || !times || !cum_h || !cum_hx) {
    datamunge_free(w);
    datamunge_free(times);
    datamunge_free(cum_h);
    datamunge_free(cum_hx);
    return no_memory();
  }
  for (i = 0; i < n; ++i) {
    double eta = 0;
    for (a = 0; a < p; ++a) eta += d->x[i * p + a] * beta[a];
    w[i] = exp(eta - e->shift);
  }
  /* Per stratum, cumulative hazard sums in increasing time for interval differences. */
  for (s = 0; s < d->n_strata; ++s) {
    const Stratum* t = &d->strata[s];
    const size_t off = t->time_offset, m = t->n_times;
    for (k = 0; k < m; ++k) {
      const Moment* mo = &e->moments[off + m - 1 - k];
      times[off + k] = mo->time;
      cum_h[off + k] = mo->hazard;
      for (a = 0; a < p; ++a) cum_hx[(off + k) * p + a] = mo->hazard_mean[a];
    }
    for (k = 1; k < m; ++k) {
      cum_h[off + k] += cum_h[off + k - 1];
      for (a = 0; a < p; ++a) cum_hx[(off + k) * p + a] += cum_hx[(off + k - 1) * p + a];
    }
  }
  for (s = 0; s < d->n_strata; ++s) {
    const Stratum* t = &d->strata[s];
    const size_t off = t->time_offset, m = t->n_times;
    for (k = 0; k < t->m; ++k) {
      /* Event times in (start, stop]: indices [lo, hi). */
      const size_t q = t->by_stop[k];
      const size_t lo = upper_bound_d(times + off, m, d->start[q]);
      const size_t hi = upper_bound_d(times + off, m, d->stop[q]);
      double h;
      if (hi <= lo) continue;
      h = cum_h[off + hi - 1] - (lo ? cum_h[off + lo - 1] : 0.0);
      for (a = 0; a < p; ++a) {
        const double hx = cum_hx[(off + hi - 1) * p + a] - (lo ? cum_hx[(off + lo - 1) * p + a] : 0.0);
        r[q * p + a] -= w[q] * (d->x[q * p + a] * h - hx);
      }
    }
  }
  for (k = 0; k < T; ++k) {
    const Moment* mo = &e->moments[k];
    size_t j;
    for (j = 0; j < mo->n_deaths; ++j) {
      const size_t q = mo->deaths[j];
      for (a = 0; a < p; ++a)
        r[q * p + a] += d->x[q * p + a] - mo->mean[a] +
                        w[q] * ((d->x[q * p + a] * mo->hazard - mo->hazard_mean[a]) -
                                (d->x[q * p + a] * mo->dead_hazard - mo->dead_hazard_mean[a]));
    }
  }
  datamunge_free(w);
  datamunge_free(times);
  datamunge_free(cum_h);
  datamunge_free(cum_hx);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ public API */

datamunge_stats_CoxCountingOptions datamunge_stats_CoxCountingOptions_init(void) {
  datamunge_stats_CoxCountingOptions o;
  o.ties = DATAMUNGE_STATS_COX_TIES_EFRON;
  o.max_iterations = 30;
  o.tolerance = 1e-9;
  o.strata = NULL;
  o.n_strata = 0;
  o.clusters = NULL;
  o.n_clusters = 0;
  return o;
}

void datamunge_stats_CoxCountingFit_clear(datamunge_stats_CoxCountingFit* fit) {
  size_t s;
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->covariance);
  datamunge_free(fit->reference);
  if (fit->baselines)
    for (s = 0; s < fit->n_baselines; ++s) datamunge_free(fit->baselines[s].event_times);
  datamunge_free(fit->baselines);
  datamunge_free(fit->robust_covariance);
  datamunge_free(fit->robust_standard_errors);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_CoxCountingFit_predict_survival(const datamunge_stats_CoxCountingFit* fit,
                                                                double time, const double* covariates, size_t n,
                                                                int stratum, double* out) {
  const datamunge_stats_CoxBaseline* baseline = NULL;
  double h = 0, eta = 0;
  size_t s, k, a;
  if (!(time >= 0) || n != fit->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CoxCountingFit::predict_survival: invalid time or covariates");
  for (s = 0; s < fit->n_baselines; ++s)
    if (fit->baselines[s].stratum == stratum) {
      baseline = &fit->baselines[s];
      break;
    }
  if (!baseline) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CoxCountingFit::predict_survival: unknown stratum");
  for (k = 0; k < baseline->n_event_times && baseline->event_times[k] <= time; ++k) h = baseline->cumulative_hazard[k];
  for (a = 0; a < fit->p; ++a) eta += (covariates[a] - fit->reference[a]) * fit->coefficients[a];
  *out = exp(-h * exp(eta));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_cox_counting(const datamunge_stats_CountingRecord* records, size_t n,
                                                 datamunge_cmat_f64 covariates,
                                                 const datamunge_stats_CoxCountingOptions* options,
                                                 datamunge_stats_CoxCountingFit* out) {
  const datamunge_stats_CoxCountingOptions defaults = datamunge_stats_CoxCountingOptions_init();
  const datamunge_stats_CoxCountingOptions* o = options ? options : &defaults;
  const size_t p = covariates.cols;
  datamunge_stats_CoxCountingFit fit;
  Layout data;
  Evaluation current, trial;
  double *beta = NULL, *candidate = NULL, *step = NULL, *L = NULL, *inverse = NULL;
  size_t a, b, i, s;
  datamunge_status st = DATAMUNGE_OK;
  int ok = 0;
  memset(out, 0, sizeof *out);
  if (n == 0 || covariates.rows != n || p == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_cox_counting: need one nonempty covariate row per record");
  if (o->n_strata != 0 && o->n_strata != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_cox_counting: need one stratum label per record");
  if (o->n_clusters != 0 && o->n_clusters != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_cox_counting: need one cluster label per record");
  if (o->ties != DATAMUNGE_STATS_COX_TIES_EFRON && o->ties != DATAMUNGE_STATS_COX_TIES_BRESLOW)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_cox_counting: unknown tie method");
  memset(&fit, 0, sizeof fit);
  memset(&current, 0, sizeof current);
  memset(&trial, 0, sizeof trial);
  fit.p = p;
  fit.robust_wald.p_value = 1;
  fit.reference = (double*)alloc_n(p, sizeof(double));
  if (!fit.reference) return no_memory();
  st = make_layout(records, n, covariates, o->n_strata ? o->strata : NULL, fit.reference, &fit.events,
                   "fit_cox_counting", &data);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_CoxCountingFit_clear(&fit);
    return st;
  }
  if (fit.events == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_cox_counting: no events");
    goto done;
  }
#define CC_TRY(expr)                    \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
#define CC_ALLOC(ptr, count)                   \
  do {                                         \
    (ptr) = zeros(count);                      \
    if (!(ptr)) CC_TRY(no_memory());           \
  } while (0)
  CC_ALLOC(beta, p);
  CC_ALLOC(candidate, p);
  CC_ALLOC(step, p);
  CC_ALLOC(L, p * p);
  CC_ALLOC(inverse, p * p);
  CC_TRY(evaluate(&data, beta, o->ties, 0, &current));
  fit.null_log_likelihood = current.log_likelihood;
  CC_TRY(spd_inverse(current.information, p, inverse));
  fit.score = chi_square(quadratic(inverse, current.score, p), p);
  while (fit.iterations < o->max_iterations) {
    double scale = 1, change;
    int halving;
    CC_TRY(cholesky(current.information, p, L, &ok));
    if (!ok) CC_TRY(datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_cox_counting: information matrix is singular"));
    CC_TRY(cholesky_solve(L, p, current.score, step));
    for (halving = 0;; ++halving) {
      for (a = 0; a < p; ++a) candidate[a] = beta[a] + scale * step[a];
      evaluation_free(&trial);
      CC_TRY(evaluate(&data, candidate, o->ties, 0, &trial));
      if (isfinite(trial.log_likelihood) &&
          trial.log_likelihood >= current.log_likelihood - 1e-12 * fabs(current.log_likelihood))
        break;
      if (halving == 30) CC_TRY(datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_cox_counting: step halving failed"));
      scale /= 2;
    }
    change = fabs(1 - current.log_likelihood / trial.log_likelihood);
    memcpy(beta, candidate, p * sizeof *beta);
    evaluation_free(&current);
    current = trial;
    memset(&trial, 0, sizeof trial);
    ++fit.iterations;
    if (change <= o->tolerance) {
      fit.converged = true;
      break;
    }
  }
  fit.coefficients = beta;
  beta = NULL;
  fit.log_likelihood = current.log_likelihood;
  CC_ALLOC(fit.covariance, p * p);
  CC_TRY(spd_inverse(current.information, p, fit.covariance));
  CC_ALLOC(fit.standard_errors, p);
  for (a = 0; a < p; ++a) fit.standard_errors[a] = sqrt(fit.covariance[a * p + a]);
  fit.likelihood_ratio = chi_square(2 * (fit.log_likelihood - fit.null_log_likelihood), p);
  fit.wald = chi_square(quadratic(current.information, fit.coefficients, p), p);
  if (o->n_clusters != 0) {
    Evaluation with_moments;
    double *residuals = NULL, *dfbeta = NULL;
    int* labels = NULL;
    size_t n_labels = 0, c;
    st = evaluate(&data, fit.coefficients, o->ties, 1, &with_moments);
    if (st != DATAMUNGE_OK) goto done;
    residuals = zeros(n * p);
    st = residuals ? score_residuals(&data, fit.coefficients, &with_moments, residuals) : no_memory();
    evaluation_free(&with_moments);
    if (st == DATAMUNGE_OK) st = distinct_labels(o->clusters, n, &labels, &n_labels);
    if (st == DATAMUNGE_OK) {
      fit.clusters = n_labels;
      dfbeta = zeros(n_labels * p);
      fit.robust_covariance = zeros(p * p);
      fit.robust_standard_errors = zeros(p);
      if (!dfbeta || !fit.robust_covariance || !fit.robust_standard_errors) st = no_memory();
    }
    if (st == DATAMUNGE_OK) {
      for (i = 0; i < n; ++i) {
        c = lower_bound_i(labels, n_labels, o->clusters[i]);
        for (a = 0; a < p; ++a)
          for (b = 0; b < p; ++b) dfbeta[c * p + a] += residuals[i * p + b] * fit.covariance[b * p + a];
      }
      for (c = 0; c < n_labels; ++c)
        for (a = 0; a < p; ++a)
          for (b = 0; b < p; ++b) fit.robust_covariance[a * p + b] += dfbeta[c * p + a] * dfbeta[c * p + b];
      for (a = 0; a < p; ++a) fit.robust_standard_errors[a] = sqrt(fit.robust_covariance[a * p + a]);
      st = spd_inverse(fit.robust_covariance, p, inverse);
      if (st == DATAMUNGE_OK) fit.robust_wald = chi_square(quadratic(inverse, fit.coefficients, p), p);
    }
    datamunge_free(residuals);
    datamunge_free(dfbeta);
    datamunge_free(labels);
    if (st != DATAMUNGE_OK) goto done;
  }
  fit.baselines = (datamunge_stats_CoxBaseline*)alloc_n(data.n_strata, sizeof(datamunge_stats_CoxBaseline));
  if (!fit.baselines) CC_TRY(no_memory());
  memset(fit.baselines, 0, data.n_strata * sizeof(datamunge_stats_CoxBaseline));
  fit.n_baselines = data.n_strata;
  for (s = 0; s < data.n_strata; ++s) {
    const Stratum* t = &data.strata[s];
    datamunge_stats_CoxBaseline* base = &fit.baselines[s];
    const size_t m = t->n_times;
    double h = 0;
    size_t k;
    base->stratum = t->label;
    base->event_times = (double*)alloc_n(2 * m, sizeof(double));
    if (!base->event_times) CC_TRY(no_memory());
    base->cumulative_hazard = base->event_times + m;
    base->n_event_times = m;
    for (k = 0; k < m; ++k) {
      base->event_times[k] = t->times[m - 1 - k];
      base->cumulative_hazard[k] = h += current.increments[t->time_offset + m - 1 - k];
    }
  }
#undef CC_ALLOC
#undef CC_TRY
done:
  layout_free(&data);
  evaluation_free(&current);
  evaluation_free(&trial);
  datamunge_free(beta);
  datamunge_free(candidate);
  datamunge_free(step);
  datamunge_free(L);
  datamunge_free(inverse);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_CoxCountingFit_clear(&fit);
    return st;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

void datamunge_stats_ProportionalHazardsTest_clear(datamunge_stats_ProportionalHazardsTest* t) {
  if (!t) return;
  datamunge_free(t->terms);
  datamunge_free(t->event_records);
  datamunge_free(t->event_strata);
  datamunge_free(t->event_times);
  datamunge_free(t->transformed_times);
  datamunge_free(t->schoenfeld);
  datamunge_free(t->scaled_schoenfeld);
  memset(t, 0, sizeof *t);
}

/** @brief One Schoenfeld residual row before sorting. */
typedef struct Row {
  size_t stratum;  /**< Stratum index. */
  size_t record;   /**< Record index. */
  double time;     /**< Event time. */
  double* residual; /**< p residuals. */
} Row;

/** @brief Order by stratum, time and record. */
static int row_less(const Row* a, const Row* b) {
  if (a->stratum != b->stratum) return a->stratum < b->stratum;
  if (a->time != b->time) return a->time < b->time;
  return a->record < b->record;
}

/** @brief Bottom-up merge sort of rows (tmp holds n entries). */
static void sort_rows(Row* v, Row* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = row_less(&v[b], &v[a]) ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Quadratic form u_K' I_KK^{-1} u_K over the index set @p keep of the joint information. */
static datamunge_status quadratic_solve(const double* imat, const double* u, size_t p2, const size_t* keep, size_t m,
                                        double* q) {
  double *sub = (double*)alloc_n(m * m, sizeof(double)), *v = (double*)alloc_n(m, sizeof(double)),
         *L = (double*)alloc_n(m * m, sizeof(double)), *solution = (double*)alloc_n(m, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  size_t a, b;
  int ok = 0;
  if (!sub || !v || !L || !solution) st = no_memory();
  if (st == DATAMUNGE_OK) {
    for (a = 0; a < m; ++a) {
      v[a] = u[keep[a]];
      for (b = 0; b < m; ++b) sub[a * m + b] = imat[keep[a] * p2 + keep[b]];
    }
    st = cholesky(sub, m, L, &ok);
  }
  if (st == DATAMUNGE_OK && !ok)
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test_proportional_hazards: joint information is singular");
  if (st == DATAMUNGE_OK) st = cholesky_solve(L, m, v, solution);
  if (st == DATAMUNGE_OK) {
    *q = 0;
    for (a = 0; a < m; ++a) *q += solution[a] * v[a];
  }
  datamunge_free(sub);
  datamunge_free(v);
  datamunge_free(L);
  datamunge_free(solution);
  return st;
}

/** @brief Transformed stop time g of every record (before centering). */
static datamunge_status transform_times(const datamunge_stats_CountingRecord* records, const Layout* data,
                                        datamunge_stats_TimeTransform transform, double* g) {
  const size_t n = data->n;
  size_t i;
  switch (transform) {
  case DATAMUNGE_STATS_TIME_TRANSFORM_IDENTITY:
    memcpy(g, data->stop, n * sizeof *g);
    return DATAMUNGE_OK;
  case DATAMUNGE_STATS_TIME_TRANSFORM_LOG:
    for (i = 0; i < n; ++i) {
      if (!(data->stop[i] > 0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_proportional_hazards: log transform needs positive times");
      g[i] = log(data->stop[i]);
    }
    return DATAMUNGE_OK;
  case DATAMUNGE_STATS_TIME_TRANSFORM_RANK: {
    size_t* order = (size_t*)alloc_n(2 * n, sizeof(size_t));
    if (!order) return no_memory();
    for (i = 0; i < n; ++i) order[i] = i;
    sort_indices(data->stop, 0, order, order + n, n);
    for (i = 0; i < n;) {
      size_t j = i, k;
      while (j < n && data->stop[order[j]] == data->stop[order[i]]) ++j;
      for (k = i; k < j; ++k) g[order[k]] = ((double)(i + j) + 1) / 2;
      i = j;
    }
    datamunge_free(order);
    return DATAMUNGE_OK;
  }
  case DATAMUNGE_STATS_TIME_TRANSFORM_KM: {
    /* Pooled counting-process Kaplan-Meier, then 1 - S(t-) at each stop time. */
    double* buf = (double*)alloc_n(7 * n, sizeof(double));
    double *stops, *starts, *event_times, *times, *survival, *tmp, s = 1;
    size_t n_events = 0, n_times = 0;
    if (!buf) return no_memory();
    stops = buf;
    starts = buf + n;
    event_times = buf + 2 * n;
    times = buf + 3 * n;
    survival = buf + 4 * n;
    tmp = buf + 5 * n;
    memcpy(stops, data->stop, n * sizeof *stops);
    memcpy(starts, data->start, n * sizeof *starts);
    sort_doubles(stops, tmp, n);
    sort_doubles(starts, tmp, n);
    for (i = 0; i < n; ++i)
      if (records[i].event) event_times[n_events++] = data->stop[i];
    sort_doubles(event_times, tmp, n_events);
    for (i = 0; i < n_events;) {
      const double t = event_times[i];
      size_t j = i;
      double exited, entered, at_risk;
      while (j < n_events && event_times[j] == t) ++j;
      exited = (double)lower_bound_d(stops, n, t);
      entered = (double)lower_bound_d(starts, n, t);
      at_risk = entered - exited;
      s *= 1 - (double)(j - i) / at_risk;
      times[n_times] = t;
      survival[n_times++] = s;
      i = j;
    }
    for (i = 0; i < n; ++i) {
      const size_t before = lower_bound_d(times, n_times, data->stop[i]);
      g[i] = 1 - (before == 0 ? 1.0 : survival[before - 1]);
    }
    datamunge_free(buf);
    return DATAMUNGE_OK;
  }
  default:
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_proportional_hazards: unknown transform");
  }
}

datamunge_status datamunge_stats_test_proportional_hazards(const datamunge_stats_CountingRecord* records, size_t n,
                                                          datamunge_cmat_f64 covariates, const double* coefficients,
                                                          size_t n_coefficients,
                                                          const datamunge_stats_CoxCountingOptions* options,
                                                          datamunge_stats_TimeTransform transform,
                                                          datamunge_stats_ProportionalHazardsTest* out) {
  const datamunge_stats_CoxCountingOptions defaults = datamunge_stats_CoxCountingOptions_init();
  const datamunge_stats_CoxCountingOptions* o = options ? options : &defaults;
  const size_t p = covariates.cols, p2 = 2 * p;
  datamunge_stats_ProportionalHazardsTest result;
  Layout data;
  Evaluation e;
  double *reference = NULL, *g = NULL, *imat = NULL, *u = NULL, *residuals = NULL, *used = NULL, *vmean = NULL;
  double *factors = NULL, g_mean = 0;
  size_t *keep = NULL, *active = NULL, *n_active = NULL;
  Row *rows = NULL, *row_tmp = NULL;
  size_t events = 0, i, a, b, k, s, n_rows = 0, strata;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&result, 0, sizeof result);
  memset(&e, 0, sizeof e);
  if (n == 0 || covariates.rows != n || p == 0 || n_coefficients != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_proportional_hazards: data do not match the fit");
  if (o->n_strata != 0 && o->n_strata != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_proportional_hazards: need one stratum label per record");
  reference = (double*)alloc_n(p, sizeof(double));
  if (!reference) return no_memory();
  st = make_layout(records, n, covariates, o->n_strata ? o->strata : NULL, reference, &events,
                   "test_proportional_hazards", &data);
  datamunge_free(reference);
  if (st != DATAMUNGE_OK) return st;
#define PH_TRY(expr)                    \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
#define PH_ALLOC(ptr, count, type)                        \
  do {                                                    \
    (ptr) = (type*)alloc_n((count), sizeof(type));        \
    if (!(ptr)) PH_TRY(no_memory());                      \
  } while (0)
  if (events == 0) PH_TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "test_proportional_hazards: no events"));

  /* Transformed time of every record's stop time, centered over event records. */
  PH_ALLOC(g, n, double);
  PH_TRY(transform_times(records, &data, transform, g));
  for (i = 0; i < n; ++i)
    if (records[i].event) g_mean += g[i] / (double)events;

  PH_TRY(evaluate(&data, coefficients, o->ties, 1, &e));
  imat = zeros(p2 * p2);
  u = zeros(p2);
  if (!imat || !u) PH_TRY(no_memory());
  PH_ALLOC(rows, events, Row);
  PH_ALLOC(row_tmp, events, Row);
  PH_ALLOC(residuals, events * p, double);
  for (k = 0; k < data.n_times; ++k) {
    const Moment* m = &e.moments[k];
    const double gk = g[m->deaths[0]] - g_mean;
    size_t j;
    for (a = 0; a < p; ++a)
      for (b = 0; b < p; ++b) {
        const double v = m->variance[a * p + b];
        imat[a * p2 + b] += v;
        imat[a * p2 + b + p] += gk * v;
        imat[(a + p) * p2 + b] += gk * v;
        imat[(a + p) * p2 + b + p] += gk * gk * v;
      }
    for (j = 0; j < m->n_deaths; ++j) {
      const size_t r = m->deaths[j];
      Row* row = &rows[n_rows];
      row->stratum = m->stratum;
      row->record = r;
      row->time = m->time;
      row->residual = residuals + n_rows * p;
      for (a = 0; a < p; ++a) {
        row->residual[a] = data.x[r * p + a] - m->mean[a];
        u[a + p] += gk * row->residual[a];
      }
      ++n_rows;
    }
  }
  PH_ALLOC(keep, p2, size_t);
  PH_ALLOC(result.terms, p, datamunge_stats_ChiSquareTest);
  result.p = p;
  for (a = 0; a < p; ++a) {
    double q = 0;
    for (b = 0; b < p; ++b) keep[b] = b;
    keep[p] = p + a;
    PH_TRY(quadratic_solve(imat, u, p2, keep, p + 1, &q));
    result.terms[a] = chi_square(q, 1);
  }
  {
    double q = 0;
    for (b = 0; b < p2; ++b) keep[b] = b;
    PH_TRY(quadratic_solve(imat, u, p2, keep, p2, &q));
    result.global = chi_square(q, p);
  }

  /* Scaling: events per stratum for columns that vary within it. */
  strata = data.n_strata;
  used = zeros(strata * p);
  if (!used) PH_TRY(no_memory());
  for (s = 0; s < strata; ++s) {
    const Stratum* t = &data.strata[s];
    const double deaths = (double)t->n_deaths;
    for (a = 0; a < p; ++a)
      for (k = 0; k < t->m; ++k)
        if (data.x[t->by_stop[k] * p + a] != data.x[t->by_stop[0] * p + a]) {
          used[s * p + a] = deaths;
          break;
        }
  }
  PH_ALLOC(vmean, p * p, double);
  for (a = 0; a < p; ++a)
    for (b = 0; b < p; ++b) {
      double w = 0;
      for (s = 0; s < strata; ++s) {
        const double ua = used[s * p + a], ub = used[s * p + b];
        w += ub < ua ? ub : ua;
      }
      vmean[a * p + b] = imat[a * p2 + b] / (w == 0 ? 1.0 : w);
    }
  sort_rows(rows, row_tmp, n_rows);
  result.n_events = n_rows;
  PH_ALLOC(result.event_records, n_rows, size_t);
  PH_ALLOC(result.event_strata, n_rows, int);
  PH_ALLOC(result.event_times, n_rows, double);
  PH_ALLOC(result.transformed_times, n_rows, double);
  PH_ALLOC(result.schoenfeld, n_rows * p, double);
  PH_ALLOC(result.scaled_schoenfeld, n_rows * p, double);
  for (i = 0; i < n_rows * p; ++i) {
    result.schoenfeld[i] = 0.0;
    result.scaled_schoenfeld[i] = NAN;
  }
  /* Per stratum, the active columns and the Cholesky factor of their scaling block. */
  PH_ALLOC(factors, strata * p * p, double);
  PH_ALLOC(active, strata * p, size_t);
  PH_ALLOC(n_active, strata, size_t);
  for (s = 0; s < strata; ++s) {
    size_t m = 0;
    int ok = 0;
    double* sub;
    for (a = 0; a < p; ++a)
      if (used[s * p + a] > 0) active[s * p + m++] = a;
    n_active[s] = m;
    if (m == 0) continue;
    PH_ALLOC(sub, m * m, double);
    for (a = 0; a < m; ++a)
      for (b = 0; b < m; ++b) sub[a * m + b] = vmean[active[s * p + a] * p + active[s * p + b]];
    st = cholesky(sub, m, factors + s * p * p, &ok);
    datamunge_free(sub);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok)
      PH_TRY(datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test_proportional_hazards: residual scaling matrix is singular"));
  }
  {
    double *v = NULL, *scaled = NULL;
    PH_ALLOC(v, p, double);
    scaled = (double*)alloc_n(p, sizeof(double));
    if (!scaled) {
      datamunge_free(v);
      PH_TRY(no_memory());
    }
    for (k = 0; k < n_rows && st == DATAMUNGE_OK; ++k) {
      const Row* row = &rows[k];
      const size_t m = n_active[row->stratum];
      result.event_records[k] = row->record;
      result.event_strata[k] = data.strata[row->stratum].label;
      result.event_times[k] = row->time;
      result.transformed_times[k] = g[row->record];
      for (a = 0; a < p; ++a) result.schoenfeld[k * p + a] = row->residual[a];
      if (m == 0) continue;
      for (a = 0; a < m; ++a) v[a] = row->residual[active[row->stratum * p + a]];
      st = cholesky_solve(factors + row->stratum * p * p, m, v, scaled);
      if (st != DATAMUNGE_OK) break;
      for (a = 0; a < m; ++a) {
        const size_t col = active[row->stratum * p + a];
        result.scaled_schoenfeld[k * p + col] = scaled[a] + coefficients[col];
      }
    }
    datamunge_free(v);
    datamunge_free(scaled);
  }
#undef PH_ALLOC
#undef PH_TRY
done:
  layout_free(&data);
  evaluation_free(&e);
  datamunge_free(g);
  datamunge_free(imat);
  datamunge_free(u);
  datamunge_free(residuals);
  datamunge_free(used);
  datamunge_free(vmean);
  datamunge_free(factors);
  datamunge_free(keep);
  datamunge_free(active);
  datamunge_free(n_active);
  datamunge_free(rows);
  datamunge_free(row_tmp);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_ProportionalHazardsTest_clear(&result);
    return st;
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_cox_residuals(const datamunge_stats_CountingRecord* records, size_t n,
                                              datamunge_cmat_f64 covariates, const datamunge_stats_CoxCountingFit* fit,
                                              const datamunge_stats_CoxCountingOptions* options, double* martingale,
                                              double* deviance) {
  const size_t p = fit->p;
  const size_t n_strata = options ? options->n_strata : 0;
  size_t i, j;
  if (covariates.rows != n || covariates.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cox_residuals: records, covariates and fit do not match");
  if (n_strata != 0 && n_strata != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cox_residuals: one stratum label per record");
  for (i = 0; i < n; ++i) {
    const int stratum = n_strata == 0 ? 0 : options->strata[i];
    double eta = 0, s_stop, s_start, expected, d, m, inner, dev2;
    /* Baseline cumulative hazard at the reference covariates: H0(t) = -log S0(t). */
    for (j = 0; j < p; ++j) eta += (COV(covariates, i, j) - fit->reference[j]) * fit->coefficients[j];
    DATAMUNGE_TRY(datamunge_stats_CoxCountingFit_predict_survival(fit, records[i].stop, fit->reference, p, stratum,
                                                                  &s_stop));
    DATAMUNGE_TRY(datamunge_stats_CoxCountingFit_predict_survival(fit, records[i].start, fit->reference, p, stratum,
                                                                  &s_start));
    expected = exp(eta) * (-log(s_stop) - -log(s_start));
    d = records[i].event ? 1.0 : 0.0;
    m = d - expected;
    martingale[i] = m;
    inner = m + (d > 0 ? d * log(d - m) : 0.0);
    dev2 = -2 * inner;
    deviance[i] = (m >= 0 ? 1.0 : -1.0) * sqrt(0.0 < dev2 ? dev2 : 0.0);
  }
  return DATAMUNGE_OK;
}
