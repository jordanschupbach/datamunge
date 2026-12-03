/** @file fine_gray.c
 *  @brief IPCW-weighted partial likelihood, Newton fitting and the Fine-Gray sandwich variance.
 */
#include <datamunge/stats/fine_gray.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/* Data sorted by time with failure codes, censoring weights and covariates (row-major matrices). */
typedef struct fg_data {
  size_t n, p, groups;
  double* t;           /* sorted times (n) */
  int* code;           /* 1 cause of interest, 2 other cause, 0 censored */
  size_t* group;       /* censoring group index */
  double* x;           /* n x p */
  double* G;           /* groups x n: censoring survival G_g(t_i-) */
  size_t* fail_start;  /* first sorted index of each distinct failure time */
  size_t n_fail_start;
} fg_data;

#define X(d, i, a) ((d)->x[(i) * (d)->p + (a)])
#define GG(d, g, i) ((d)->G[(g) * (d)->n + (i)])

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void* zalloc(size_t count, size_t size) {
  void* p;
  if (count == 0) count = 1;
  if (count > SIZE_MAX / size) return NULL;
  p = datamunge_alloc(count * size);
  if (p) memset(p, 0, count * size);
  return p;
}

/* Weight of observation j in the subdistribution risk set at failure index i (e = exp(eta_j)). */
static double risk_weight(const fg_data* d, size_t j, size_t i, double e) {
  if (d->t[j] >= d->t[i]) return e;
  if (d->code[j] == 2) return e * GG(d, d->group[j], i) / GG(d, d->group[j], j);
  return 0;
}

/* exp(x beta) */
static void risk_scores(const fg_data* d, const double* beta, double* e) {
  size_t i, a;
  for (i = 0; i < d->n; ++i) {
    double eta = 0;
    for (a = 0; a < d->p; ++a) eta += X(d, i, a) * beta[a];
    e[i] = exp(eta);
  }
}

/* Weighted log partial likelihood, score and information (port of crrfsv).
 * work: n + p + p*p doubles. */
static void evaluate(const fg_data* d, const double* beta, double* value, double* score, double* information,
                     double* work) {
  const size_t p = d->p;
  double* e = work;
  double* s1 = e + d->n;
  double* s2 = s1 + p;
  size_t f, j, a, b;
  risk_scores(d, beta, e);
  *value = 0;
  for (a = 0; a < p; ++a) score[a] = 0;
  for (a = 0; a < p * p; ++a) information[a] = 0;
  for (f = 0; f < d->n_fail_start; ++f) {
    const size_t i = d->fail_start[f];
    double s0 = 0, deaths = 0;
    for (a = 0; a < p; ++a) s1[a] = 0;
    for (a = 0; a < p * p; ++a) s2[a] = 0;
    for (j = 0; j < d->n; ++j) {
      const double w = risk_weight(d, j, i, e[j]);
      if (w == 0) continue;
      s0 += w;
      for (a = 0; a < p; ++a) {
        s1[a] += w * X(d, j, a);
        for (b = 0; b <= a; ++b) s2[a * p + b] += w * X(d, j, a) * X(d, j, b);
      }
    }
    for (j = i; j < d->n && d->t[j] == d->t[i]; ++j)
      if (d->code[j] == 1) {
        deaths += 1;
        *value += log(e[j]);
        for (a = 0; a < p; ++a) score[a] += X(d, j, a);
      }
    *value -= deaths * log(s0);
    for (a = 0; a < p; ++a) {
      score[a] -= deaths * s1[a] / s0;
      for (b = 0; b <= a; ++b) information[a * p + b] += deaths * (s2[a * p + b] / s0 - s1[a] * s1[b] / (s0 * s0));
    }
  }
  for (a = 0; a < p; ++a)
    for (b = 0; b < a; ++b) information[b * p + a] = information[a * p + b];
}

/* Inverse of a symmetric positive definite matrix by Cholesky, column by column. */
static datamunge_status spd_inverse(const double* a, size_t p, double* inverse) {
  double *L = (double*)zalloc(p * p, sizeof(double)), *unit = (double*)zalloc(p, sizeof(double)),
         *column = (double*)zalloc(p, sizeof(double));
  int ok = 0;
  size_t i, j;
  datamunge_status st;
  if (!L || !unit || !column) {
    st = oom();
    goto done;
  }
  st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, p, p), datamunge_mat_f64_of(L, p, p), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_fine_gray: information matrix is singular");
    goto done;
  }
  for (j = 0; j < p; ++j) {
    for (i = 0; i < p; ++i) unit[i] = 0.0;
    unit[j] = 1;
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                          datamunge_cvec_f64_of(unit, p),
                                                          datamunge_vec_f64_of(column, p));
    if (st != DATAMUNGE_OK) goto done;
    for (i = 0; i < p; ++i) inverse[i * p + j] = column[i];
  }
done:
  datamunge_free(L);
  datamunge_free(unit);
  datamunge_free(column);
  return st;
}

/* Sum of outer products of score residuals with the censoring correction (port of crrvv). */
static datamunge_status meat(const fg_data* d, const double* beta, double* meat_matrix) {
  const size_t n = d->n, p = d->p, ng = d->groups;
  double *e, *s0, *s1, *a1, *st, *B, *C, *A4, *icrsk, *A3, *qu, *ss2, *s;
  size_t *failures, nf = 0, f, i, j, a, b, g, prefix, lc;
  datamunge_status status = DATAMUNGE_OK;
  e = (double*)zalloc(n, sizeof(double));
  s0 = (double*)zalloc(n, sizeof(double));
  s1 = (double*)zalloc(n * p, sizeof(double));
  a1 = (double*)zalloc(p, sizeof(double));
  st = (double*)zalloc(n * p, sizeof(double));
  B = (double*)zalloc((n + 1) * ng, sizeof(double));
  C = (n + 1) * p <= SIZE_MAX / (ng ? ng : 1) ? (double*)zalloc(ng * (n + 1) * p, sizeof(double)) : NULL;
  A4 = (double*)zalloc(ng, sizeof(double));
  icrsk = (double*)zalloc(ng, sizeof(double));
  A3 = (double*)zalloc(ng * p, sizeof(double));
  qu = (double*)zalloc(ng * p, sizeof(double));
  ss2 = (double*)zalloc(ng * p, sizeof(double));
  s = (double*)zalloc(p, sizeof(double));
  failures = (size_t*)zalloc(n, sizeof(size_t));
  if (!e || !s0 || !s1 || !a1 || !st || !B || !C || !A4 || !icrsk || !A3 || !qu || !ss2 || !s || !failures) {
    status = oom();
    goto done;
  }
  risk_scores(d, beta, e);
  /* Risk-set sums at every failure (identical within ties). */
  for (f = 0; f < d->n_fail_start; ++f) {
    const size_t fi = d->fail_start[f];
    double a0 = 0;
    for (a = 0; a < p; ++a) a1[a] = 0.0;
    for (j = 0; j < n; ++j) {
      const double w = risk_weight(d, j, fi, e[j]);
      a0 += w;
      for (a = 0; a < p; ++a) a1[a] += w * X(d, j, a);
    }
    for (j = fi; j < n && d->t[j] == d->t[fi]; ++j) {
      s0[j] = a0;
      for (a = 0; a < p; ++a) s1[j * p + a] = a1[a];
    }
  }
  for (i = 0; i < n; ++i)
    if (d->code[i] == 1) failures[nf++] = i;
  /* Score residuals. */
  for (i = 0; i < n; ++i) {
    for (f = 0; f < nf; ++f) {
      const size_t fj = failures[f];
      const double w = risk_weight(d, i, fj, e[i]);
      if (w == 0) continue;
      for (a = 0; a < p; ++a) st[i * p + a] -= (X(d, i, a) - s1[fj * p + a] / s0[fj]) * w / s0[fj];
    }
    if (d->code[i] == 1)
      for (a = 0; a < p; ++a) st[i * p + a] += X(d, i, a) - s1[i * p + a] / s0[i];
  }
  /* Censoring correction: suffix sums B_g, C_g over failures at or after each index; prefix sums
   * A4_g, A3_g over other-cause failures before the current block. */
#define CG(g, i, a) C[((g) * (n + 1) + (i)) * p + (a)]
  for (i = n; i-- > 0;) {
    for (g = 0; g < ng; ++g) {
      B[i * ng + g] = B[(i + 1) * ng + g];
      for (a = 0; a < p; ++a) CG(g, i, a) = CG(g, i + 1, a);
    }
    if (d->code[i] == 1) {
      const size_t gi = d->group[i];
      const double w = GG(d, gi, i) / s0[i];
      B[i * ng + gi] += w;
      for (a = 0; a < p; ++a) CG(gi, i, a) += w * s1[i * p + a] / s0[i];
    }
  }
  for (i = 0; i < n; ++i) icrsk[d->group[i]] += 1;
  prefix = 0;
  for (a = 0; a < p * p; ++a) meat_matrix[a] = 0;
  for (lc = 0; lc < n;) {
    size_t end = lc;
    int censored = 0;
    while (end < n && d->t[end] == d->t[lc]) ++end;
    for (; prefix < lc; ++prefix)
      if (d->code[prefix] == 2) {
        const size_t gp = d->group[prefix];
        const double w = e[prefix] / GG(d, gp, prefix);
        A4[gp] += w;
        for (a = 0; a < p; ++a) A3[gp * p + a] += w * X(d, prefix, a);
      }
    for (j = lc; j < end; ++j) censored = censored || d->code[j] == 0;
    if (censored) {
      for (g = 0; g < ng; ++g)
        for (a = 0; a < p; ++a) qu[g * p + a] = A3[g * p + a] * B[lc * ng + g] - A4[g] * CG(g, lc, a);
      for (j = lc; j < end; ++j)
        if (d->code[j] == 0) {
          const size_t gj = d->group[j];
          for (a = 0; a < p; ++a) ss2[gj * p + a] -= qu[gj * p + a] / (icrsk[gj] * icrsk[gj]);
        }
    }
    for (i = lc; i < end; ++i) {
      const size_t gi = d->group[i];
      for (a = 0; a < p; ++a) {
        s[a] = st[i * p + a] + ss2[gi * p + a];
        if (d->code[i] == 0) s[a] += qu[gi * p + a] / icrsk[gi];
      }
      for (a = 0; a < p; ++a)
        for (b = 0; b < p; ++b) meat_matrix[a * p + b] += s[a] * s[b];
    }
    for (j = lc; j < end; ++j) icrsk[d->group[j]] -= 1;
    lc = end;
  }
#undef CG
done:
  datamunge_free(e);
  datamunge_free(s0);
  datamunge_free(s1);
  datamunge_free(a1);
  datamunge_free(st);
  datamunge_free(B);
  datamunge_free(C);
  datamunge_free(A4);
  datamunge_free(icrsk);
  datamunge_free(A3);
  datamunge_free(qu);
  datamunge_free(ss2);
  datamunge_free(s);
  datamunge_free(failures);
  return status;
}

datamunge_stats_FineGrayOptions datamunge_stats_FineGrayOptions_default(void) {
  datamunge_stats_FineGrayOptions o;
  o.cause = 1;
  o.censoring_groups = NULL;
  o.n_censoring_groups = 0;
  o.confidence = 0.95;
  o.max_iterations = 50;
  o.tolerance = 1e-10;
  return o;
}

void datamunge_stats_FineGrayFit_clear(datamunge_stats_FineGrayFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->standard_errors);
  datamunge_free(fit->covariance);
  datamunge_free(fit->information);
  datamunge_free(fit->hazard_ratios);
  datamunge_free(fit->hazard_ratio_lower);
  datamunge_free(fit->hazard_ratio_upper);
  datamunge_free(fit->p_values);
  datamunge_free(fit->event_times);
  datamunge_free(fit->baseline_cumulative_hazard);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_FineGrayFit_predict_incidence(const datamunge_stats_FineGrayFit* fit, double time,
                                                               const double* covariates, size_t n_covariates,
                                                               double* out) {
  double eta = 0, h = 0;
  size_t a, k;
  if (n_covariates != fit->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FineGrayFit::predict_incidence: wrong covariate length");
  for (a = 0; a < fit->p; ++a) eta += covariates[a] * fit->coefficients[a];
  for (k = 0; k < fit->n_events && fit->event_times[k] <= time; ++k) h = fit->baseline_cumulative_hazard[k];
  *out = 1 - exp(-h * exp(eta));
  return DATAMUNGE_OK;
}

/* Stable merge sort of indices by observation time (comparison: a.time < b.time). */
static void sort_order(size_t* v, size_t* tmp, size_t n, const datamunge_stats_CompetingRiskObservation* o) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = o[v[j]].time < o[v[i]].time ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/* Ascending sort of ints (insertion into a merge-sorted copy). */
static void sort_ints(int* v, int* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/* First index in sorted v[0..n) with v[k] >= key (doubles or ints by macro use). */
static size_t lower_bound_d(const double* v, size_t n, double key) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

static size_t lower_bound_i(const int* v, size_t n, int key) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (v[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

datamunge_status datamunge_stats_fit_fine_gray(const datamunge_stats_CompetingRiskObservation* observations, size_t n,
                                               datamunge_cmat_f64 covariates,
                                               const datamunge_stats_FineGrayOptions* options,
                                               datamunge_stats_FineGrayFit* out) {
  const size_t p = covariates.cols;
  fg_data d;
  datamunge_stats_FineGrayFit fit;
  size_t *order = NULL, *otmp = NULL, ndistinct = 0, failures = 0, k, a, b, c, g, f;
  int *labels = NULL, *distinct = NULL, *itmp = NULL;
  double *times = NULL, *values = NULL, *beta = NULL, *candidate = NULL, *work = NULL, *L = NULL, *step = NULL;
  double *cur_score = NULL, *cur_info = NULL, *trial_score = NULL, *trial_info = NULL, *inverse = NULL,
         *middle = NULL, *e = NULL;
  double cur_value, trial_value, z;
  datamunge_status st = DATAMUNGE_OK;

  memset(&d, 0, sizeof d);
  memset(&fit, 0, sizeof fit);
  if (n == 0 || covariates.rows != n || p == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: need one nonempty covariate row per observation");
  if (options->n_censoring_groups != 0 && options->n_censoring_groups != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: need one censoring group per observation");
  if (!(options->confidence > 0 && options->confidence < 1) || options->cause <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: invalid confidence or cause");

  order = (size_t*)zalloc(n, sizeof(size_t));
  otmp = (size_t*)zalloc(n, sizeof(size_t));
  labels = (int*)zalloc(n, sizeof(int));
  distinct = (int*)zalloc(n, sizeof(int));
  itmp = (int*)zalloc(n, sizeof(int));
  d.t = (double*)zalloc(n, sizeof(double));
  d.code = (int*)zalloc(n, sizeof(int));
  d.group = (size_t*)zalloc(n, sizeof(size_t));
  d.x = (double*)zalloc(n * p, sizeof(double));
  d.fail_start = (size_t*)zalloc(n, sizeof(size_t));
  times = (double*)zalloc(n, sizeof(double));
  values = (double*)zalloc(n, sizeof(double));
  if (!order || !otmp || !labels || !distinct || !itmp || !d.t || !d.code || !d.group || !d.x || !d.fail_start ||
      !times || !values)
    goto nomem;
  for (k = 0; k < n; ++k) order[k] = k;
  sort_order(order, otmp, n, observations);
  for (k = 0; k < n; ++k) labels[k] = options->n_censoring_groups ? options->censoring_groups[k] : 0;
  memcpy(distinct, labels, n * sizeof(int));
  sort_ints(distinct, itmp, n);
  ndistinct = 0;
  for (k = 0; k < n; ++k)
    if (ndistinct == 0 || distinct[ndistinct - 1] != distinct[k]) distinct[ndistinct++] = distinct[k];
  d.n = n;
  d.p = p;
  d.groups = ndistinct;
  for (k = 0; k < n; ++k) {
    const datamunge_stats_CompetingRiskObservation o = observations[order[k]];
    if (!isfinite(o.time) || o.time < 0 || o.cause < 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: invalid time or cause");
      goto done;
    }
    d.t[k] = o.time;
    d.code[k] = o.cause == 0 ? 0 : o.cause == options->cause ? 1 : 2;
    failures += d.code[k] == 1;
    d.group[k] = lower_bound_i(distinct, ndistinct, labels[order[k]]);
    for (a = 0; a < p; ++a) {
      const double v = covariates.data[(ptrdiff_t)order[k] * covariates.row_stride + (ptrdiff_t)a * covariates.col_stride];
      if (!isfinite(v)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: covariates must be finite");
        goto done;
      }
      X(&d, k, a) = v;
    }
  }
  if (failures == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_fine_gray: no failures from the cause");
    goto done;
  }
  /* Kaplan-Meier of censoring within each group, evaluated just before each time. */
  d.G = (double*)zalloc(d.groups * n, sizeof(double));
  if (!d.G) goto nomem;
  for (k = 0; k < d.groups * n; ++k) d.G[k] = 1.0;
  for (g = 0; g < d.groups; ++g) {
    size_t nt = 0, at_risk = 0;
    double s = 1;
    for (k = 0; k < n; ++k) at_risk += d.group[k] == g;
    for (k = 0; k < n;) {
      size_t end = k;
      double censored = 0, members = 0;
      while (end < n && d.t[end] == d.t[k]) {
        if (d.group[end] == g) {
          members += 1;
          censored += d.code[end] == 0;
        }
        ++end;
      }
      if (censored > 0) {
        s *= 1 - censored / (double)at_risk;
        times[nt] = d.t[k];
        values[nt] = s;
        ++nt;
      }
      at_risk -= (size_t)members;
      k = end;
    }
    for (k = 0; k < n; ++k) {
      const size_t before = lower_bound_d(times, nt, d.t[k]);
      GG(&d, g, k) = before == 0 ? 1.0 : values[before - 1];
    }
  }
  for (k = 0; k < n; ++k)
    if (d.code[k] == 1 && (d.n_fail_start == 0 || d.t[d.fail_start[d.n_fail_start - 1]] != d.t[k]))
      d.fail_start[d.n_fail_start++] = k;

  beta = (double*)zalloc(p, sizeof(double));
  candidate = (double*)zalloc(p, sizeof(double));
  step = (double*)zalloc(p, sizeof(double));
  work = (double*)zalloc(n + p + p * p, sizeof(double));
  L = (double*)zalloc(p * p, sizeof(double));
  cur_score = (double*)zalloc(p, sizeof(double));
  cur_info = (double*)zalloc(p * p, sizeof(double));
  trial_score = (double*)zalloc(p, sizeof(double));
  trial_info = (double*)zalloc(p * p, sizeof(double));
  inverse = (double*)zalloc(p * p, sizeof(double));
  middle = (double*)zalloc(p * p, sizeof(double));
  e = (double*)zalloc(n, sizeof(double));
  fit.coefficients = (double*)zalloc(p, sizeof(double));
  fit.standard_errors = (double*)zalloc(p, sizeof(double));
  fit.covariance = (double*)zalloc(p * p, sizeof(double));
  fit.information = (double*)zalloc(p * p, sizeof(double));
  fit.hazard_ratios = (double*)zalloc(p, sizeof(double));
  fit.hazard_ratio_lower = (double*)zalloc(p, sizeof(double));
  fit.hazard_ratio_upper = (double*)zalloc(p, sizeof(double));
  fit.p_values = (double*)zalloc(p, sizeof(double));
  fit.event_times = (double*)zalloc(d.n_fail_start, sizeof(double));
  fit.baseline_cumulative_hazard = (double*)zalloc(d.n_fail_start, sizeof(double));
  if (!beta || !candidate || !step || !work || !L || !cur_score || !cur_info || !trial_score || !trial_info ||
      !inverse || !middle || !e || !fit.coefficients || !fit.standard_errors || !fit.covariance || !fit.information ||
      !fit.hazard_ratios || !fit.hazard_ratio_lower || !fit.hazard_ratio_upper || !fit.p_values || !fit.event_times ||
      !fit.baseline_cumulative_hazard)
    goto nomem;
  fit.p = p;

  evaluate(&d, beta, &cur_value, cur_score, cur_info, work);
  fit.null_log_likelihood = cur_value;
  while (fit.iterations < options->max_iterations) {
    int ok = 0, halving;
    double scale = 1, change, *swap;
    st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(cur_info, p, p), datamunge_mat_f64_of(L, p, p), &ok);
    if (st != DATAMUNGE_OK) goto done;
    if (!ok) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_fine_gray: information matrix is singular");
      goto done;
    }
    st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, p, p), ok,
                                                          datamunge_cvec_f64_of(cur_score, p),
                                                          datamunge_vec_f64_of(step, p));
    if (st != DATAMUNGE_OK) goto done;
    for (halving = 0;; ++halving) {
      for (a = 0; a < p; ++a) candidate[a] = beta[a] + scale * step[a];
      evaluate(&d, candidate, &trial_value, trial_score, trial_info, work);
      if (isfinite(trial_value) && trial_value >= cur_value - 1e-12 * fabs(cur_value)) break;
      if (halving == 30) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fit_fine_gray: step halving failed");
        goto done;
      }
      scale /= 2;
    }
    change = fabs(trial_value - cur_value) / (fabs(trial_value) + 1e-10);
    memcpy(beta, candidate, p * sizeof(double));
    cur_value = trial_value;
    swap = cur_score;
    cur_score = trial_score;
    trial_score = swap;
    swap = cur_info;
    cur_info = trial_info;
    trial_info = swap;
    ++fit.iterations;
    if (change <= options->tolerance) {
      fit.converged = 1;
      break;
    }
  }
  memcpy(fit.coefficients, beta, p * sizeof(double));
  fit.log_likelihood = cur_value;
  memcpy(fit.information, cur_info, p * p * sizeof(double));
  st = spd_inverse(cur_info, p, inverse);
  if (st == DATAMUNGE_OK) st = meat(&d, beta, middle);
  if (st != DATAMUNGE_OK) goto done;
  for (a = 0; a < p; ++a)
    for (b = 0; b < p; ++b) {
      double v = 0;
      for (c = 0; c < p; ++c)
        for (k = 0; k < p; ++k) v += inverse[a * p + c] * middle[c * p + k] * inverse[k * p + b];
      fit.covariance[a * p + b] = v;
    }
  st = datamunge_random_normal_quantile(.5 + options->confidence / 2, 0.0, 1.0, &z);
  if (st != DATAMUNGE_OK) goto done;
  for (a = 0; a < p; ++a) {
    const double se = sqrt(fit.covariance[a * p + a]);
    double cdf;
    fit.standard_errors[a] = se;
    fit.hazard_ratios[a] = exp(beta[a]);
    fit.hazard_ratio_lower[a] = exp(beta[a] - z * se);
    fit.hazard_ratio_upper[a] = exp(beta[a] + z * se);
    st = datamunge_random_normal_cdf(-fabs(beta[a]) / se, 0.0, 1.0, &cdf);
    if (st != DATAMUNGE_OK) goto done;
    fit.p_values[a] = 2 * cdf;
  }
  /* Baseline jumps at covariates zero (port of crrfit). */
  risk_scores(&d, beta, e);
  {
    double h = 0;
    for (f = 0; f < d.n_fail_start; ++f) {
      const size_t i = d.fail_start[f];
      double s0 = 0, deaths = 0;
      size_t j;
      for (j = 0; j < n; ++j) s0 += risk_weight(&d, j, i, e[j]);
      for (j = i; j < n && d.t[j] == d.t[i]; ++j) deaths += d.code[j] == 1;
      h += deaths / s0;
      fit.event_times[f] = d.t[i];
      fit.baseline_cumulative_hazard[f] = h;
    }
    fit.n_events = d.n_fail_start;
  }
  *out = fit;
  memset(&fit, 0, sizeof fit);
  goto done;
nomem:
  st = oom();
done:
  datamunge_stats_FineGrayFit_clear(&fit);
  datamunge_free(order);
  datamunge_free(otmp);
  datamunge_free(labels);
  datamunge_free(distinct);
  datamunge_free(itmp);
  datamunge_free(d.t);
  datamunge_free(d.code);
  datamunge_free(d.group);
  datamunge_free(d.x);
  datamunge_free(d.G);
  datamunge_free(d.fail_start);
  datamunge_free(times);
  datamunge_free(values);
  datamunge_free(beta);
  datamunge_free(candidate);
  datamunge_free(step);
  datamunge_free(work);
  datamunge_free(L);
  datamunge_free(cur_score);
  datamunge_free(cur_info);
  datamunge_free(trial_score);
  datamunge_free(trial_info);
  datamunge_free(inverse);
  datamunge_free(middle);
  datamunge_free(e);
  return st;
}
