/** @file panel_fixed_effects.c
 *  @brief Matrix-free absorption and clustered inference for additive panel models
 *         (datamunge/stats/panel_fixed_effects.h).
 */
#include <datamunge/stats/panel_fixed_effects.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/stats/cluster_covariance.h>
#include <datamunge/stats/detail/test_common.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Unit-by-period incidence and constraints for fixed-effect absorption. */
typedef struct pfe_Incidence {
  size_t n;                      /**< Observations. */
  size_t units;                  /**< Number of units. */
  size_t periods;                /**< Number of periods. */
  const size_t* unit;            /**< Unit index per row. */
  const size_t* time;            /**< Period index per row. */
  size_t* count;                 /**< Observations per unit. */
  size_t* first;                 /**< First observation per unit. */
  long double* inverse_diagonal; /**< Schur-complement preconditioner, zero at anchored periods. */
  size_t components;             /**< Connected bipartite components. */
} pfe_Incidence;

/** @brief Scratch buffers shared by the projections. */
typedef struct pfe_Work {
  long double* mean;      /**< units values. */
  long double* expanded;  /**< n values. */
  long double* centered;  /**< n values. */
  long double* residual;  /**< periods values. */
  long double* direction; /**< periods values. */
  long double* scaled;    /**< periods values. */
  long double* applied;   /**< periods values. */
  long double* sums;      /**< periods values. */
} pfe_Work;

/** @brief Out-of-memory status. */
static datamunge_status pfe_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "panel fixed effects: out of memory");
}

/** @brief Allocates count zeroed elements of @p size bytes (at least one), or NULL. */
static void* pfe_zeros(size_t count, size_t size) {
  void* p;
  if (count > SIZE_MAX / size) return NULL;
  p = datamunge_alloc((count ? count : 1) * size);
  if (p) memset(p, 0, (count ? count : 1) * size);
  return p;
}

/** @brief Compressed representative of an observed incidence component (path halving). */
static size_t pfe_root(size_t* parents, size_t i) {
  while (parents[i] != i) {
    parents[i] = parents[parents[i]];
    i = parents[i];
  }
  return i;
}

/** @brief Ascending int64 comparison for qsort. */
static int pfe_compare_i64(const void* a, const void* b) {
  const int64_t x = *(const int64_t*)a, y = *(const int64_t*)b;
  return (x > y) - (x < y);
}

/** @brief Lexicographic (unit, period) comparison for qsort over pairs of size_t. */
static int pfe_compare_cell(const void* a, const void* b) {
  const size_t* x = (const size_t*)a;
  const size_t* y = (const size_t*)b;
  if (x[0] != y[0]) return (x[0] > y[0]) - (x[0] < y[0]);
  return (x[1] > y[1]) - (x[1] < y[1]);
}

/** @brief Sorted distinct labels and each observation's dense level index. */
static datamunge_status pfe_encode(const int64_t* labels, size_t n, int64_t** levels_out, size_t* nlevels,
                                   size_t* index) {
  int64_t* levels = (int64_t*)pfe_zeros(n, sizeof(int64_t));
  size_t i, m = 0;
  if (!levels) return pfe_no_memory();
  if (n) memcpy(levels, labels, n * sizeof(int64_t));
  qsort(levels, n, sizeof(int64_t), pfe_compare_i64);
  for (i = 0; i < n; ++i)
    if (m == 0 || levels[m - 1] != levels[i]) levels[m++] = levels[i];
  for (i = 0; i < n; ++i) {
    size_t lo = 0, hi = m;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (levels[mid] < labels[i])
        lo = mid + 1;
      else
        hi = mid;
    }
    index[i] = lo;
  }
  *levels_out = levels;
  *nlevels = m;
  return DATAMUNGE_OK;
}

/** @brief Builds incidence counts, graph components and the diagonal preconditioner. */
static datamunge_status pfe_incidence(pfe_Incidence* panel) {
  const size_t units = panel->units, periods = panel->periods, n = panel->n;
  size_t *parents = NULL, *sizes = NULL, *cells = NULL;
  unsigned char* anchored = NULL;
  size_t i, t;
  if (units > (size_t)PTRDIFF_MAX / sizeof(size_t) - periods)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "panel fixed effects: incidence exceeds storage capacity");
  panel->count = (size_t*)pfe_zeros(units, sizeof(size_t));
  panel->first = (size_t*)pfe_zeros(units, sizeof(size_t));
  panel->inverse_diagonal = (long double*)pfe_zeros(periods, sizeof(long double));
  parents = (size_t*)pfe_zeros(units + periods, sizeof(size_t));
  sizes = (size_t*)pfe_zeros(units + periods, sizeof(size_t));
  cells = n > SIZE_MAX / 2 ? NULL : (size_t*)pfe_zeros(2 * n, sizeof(size_t));
  anchored = (unsigned char*)pfe_zeros(units + periods, 1);
  if (!panel->count || !panel->first || !panel->inverse_diagonal || !parents || !sizes || !cells || !anchored) {
    datamunge_free(parents);
    datamunge_free(sizes);
    datamunge_free(cells);
    datamunge_free(anchored);
    return pfe_no_memory();
  }
  panel->components = 0;
  for (i = 0; i < units + periods; ++i) {
    parents[i] = i;
    sizes[i] = 1;
  }
  for (i = 0; i < n; ++i) {
    const size_t u = panel->unit[i], tt = panel->time[i];
    size_t a, b;
    if (panel->count[u]++ == 0) panel->first[u] = i;
    cells[2 * i] = u;
    cells[2 * i + 1] = tt;
    a = pfe_root(parents, u);
    b = pfe_root(parents, units + tt);
    if (a == b) continue;
    if (sizes[a] < sizes[b]) {
      const size_t s = a;
      a = b;
      b = s;
    }
    parents[b] = a;
    sizes[a] += sizes[b];
  }
  /* Cells in ascending (unit, period) order, as the C++ ordered map visited them. */
  qsort(cells, n, 2 * sizeof(size_t), pfe_compare_cell);
  for (i = 0; i < n;) {
    const size_t u = cells[2 * i], tt = cells[2 * i + 1];
    size_t count = 0;
    while (i < n && cells[2 * i] == u && cells[2 * i + 1] == tt) {
      ++count;
      ++i;
    }
    panel->inverse_diagonal[tt] += (long double)count * (panel->count[u] - count) / panel->count[u];
  }
  for (t = 0; t < periods; ++t) {
    const size_t component = pfe_root(parents, units + t);
    if (anchored[component]) {
      panel->inverse_diagonal[t] = 1 / panel->inverse_diagonal[t];
    } else {
      anchored[component] = 1;
      panel->inverse_diagonal[t] = 0;
      ++panel->components;
    }
  }
  datamunge_free(parents);
  datamunge_free(sizes);
  datamunge_free(cells);
  datamunge_free(anchored);
  return DATAMUNGE_OK;
}

/** @brief Centers a column within units using a unit-local reference value (@p out may not alias). */
static void pfe_center_unit(const pfe_Incidence* panel, pfe_Work* w, const long double* column, long double* out) {
  size_t i, u;
  for (u = 0; u < panel->units; ++u) w->mean[u] = 0;
  for (i = 0; i < panel->n; ++i) {
    const size_t uu = panel->unit[i];
    out[i] = column[i] - column[panel->first[uu]];
    w->mean[uu] += out[i];
  }
  for (u = 0; u < panel->units; ++u) w->mean[u] /= panel->count[u];
  for (i = 0; i < panel->n; ++i) out[i] -= w->mean[panel->unit[i]];
}

/** @brief Sums a unit-centered column into the free period coordinates. */
static void pfe_period_sums(const pfe_Incidence* panel, const long double* column, long double* sums) {
  size_t i, t;
  for (t = 0; t < panel->periods; ++t) sums[t] = 0;
  for (i = 0; i < panel->n; ++i) sums[panel->time[i]] += column[i];
  for (t = 0; t < panel->periods; ++t)
    if (panel->inverse_diagonal[t] == 0) sums[t] = 0;
}

/** @brief Expands period coefficients into observations and projects out unit effects (into w->centered). */
static void pfe_centered_periods(const pfe_Incidence* panel, pfe_Work* w, const long double* effects) {
  size_t i;
  for (i = 0; i < panel->n; ++i) w->expanded[i] = effects[panel->time[i]];
  pfe_center_unit(panel, w, w->expanded, w->centered);
}

/** @brief Applies the period Schur complement: period_sums(centered_periods(v)) into @p out. */
static void pfe_apply(const pfe_Incidence* panel, pfe_Work* w, const long double* v, long double* out) {
  pfe_centered_periods(panel, w, v);
  pfe_period_sums(panel, w->centered, out);
}

/** @brief Inner product of period vectors. */
static long double pfe_dot(const long double* a, const long double* b, size_t m) {
  long double s = 0;
  size_t i;
  for (i = 0; i < m; ++i) s = s + a[i] * b[i];
  return s;
}

/** @brief Wide-precision infinity norm. */
static long double pfe_norm(const long double* v, size_t m) {
  long double maximum = 0;
  size_t i;
  for (i = 0; i < m; ++i) {
    const long double a = fabsl(v[i]);
    maximum = maximum < a ? a : maximum;
  }
  return maximum;
}

/** @brief Solves the anchored period Schur complement with preconditioned conjugate gradients. */
static datamunge_status pfe_solve_time(const pfe_Incidence* panel, pfe_Work* w, const long double* right,
                                       long double tolerance, size_t limit, long double* effects) {
  const size_t m = panel->periods;
  const long double threshold = tolerance * pfe_norm(right, m), dimension = (long double)m;
  long double previous = 0;
  int restart = 1;
  size_t iteration, j;
  for (j = 0; j < m; ++j) {
    effects[j] = 0;
    w->residual[j] = right[j];
    w->direction[j] = 0;
  }
  for (iteration = 0;; ++iteration) {
    long double energy, mixing, curvature, step;
    if (pfe_norm(w->residual, m) <= threshold) {
      long double roundoff;
      pfe_apply(panel, w, effects, w->applied);
      for (j = 0; j < m; ++j) w->residual[j] = right[j] - w->applied[j];
      /* A wide-precision roundoff bound permits long panels whose effects accumulate over time. */
      roundoff = 8 * LDBL_EPSILON * sqrtl(dimension) * (pfe_norm(w->applied, m) + pfe_norm(right, m));
      if (pfe_norm(w->residual, m) <= threshold + roundoff) return DATAMUNGE_OK;
      restart = 1;
    }
    if (iteration == limit) break;
    for (j = 0; j < m; ++j) w->scaled[j] = panel->inverse_diagonal[j] * w->residual[j];
    energy = pfe_dot(w->residual, w->scaled, m);
    if (!(energy > 0) || !isfinite(energy)) break;
    mixing = restart ? 0 : energy / previous;
    for (j = 0; j < m; ++j) w->direction[j] = w->scaled[j] + mixing * w->direction[j];
    pfe_apply(panel, w, w->direction, w->applied);
    curvature = pfe_dot(w->direction, w->applied, m);
    if (!(curvature > 0) || !isfinite(curvature)) break;
    step = energy / curvature;
    for (j = 0; j < m; ++j) {
      effects[j] += step * w->direction[j];
      w->residual[j] -= step * w->applied[j];
    }
    previous = energy;
    restart = 0;
  }
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "panel fixed effects: period absorption did not converge");
}

/** @brief Removes period effects from a unit-centered column in place; @p effects receives the period
 *         coefficients. */
static datamunge_status pfe_absorb_periods(const pfe_Incidence* panel, pfe_Work* w, long double* centered,
                                           const datamunge_stats_PanelFixedEffectsOptions* options,
                                           long double* effects) {
  const size_t limit = options->max_iterations ? options->max_iterations
                                               : (1000 < panel->periods ? panel->periods : (size_t)1000);
  size_t i;
  pfe_period_sums(panel, centered, w->sums);
  DATAMUNGE_TRY(pfe_solve_time(panel, w, w->sums, options->tolerance, limit, effects));
  pfe_centered_periods(panel, w, effects);
  for (i = 0; i < panel->n; ++i) centered[i] -= w->centered[i];
  return DATAMUNGE_OK;
}

/** @brief Checks finite output when converting from working precision. */
static datamunge_status pfe_output(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "panel fixed effects: result exceeds the finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_stats_PanelFixedEffectsOptions datamunge_stats_PanelFixedEffectsOptions_default(void) {
  datamunge_stats_PanelFixedEffectsOptions o;
  o.clustering = DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT;
  o.finite_sample_adjustment = 1;
  o.tolerance = 1e-13;
  o.max_iterations = 0;
  return o;
}

void datamunge_stats_PanelFixedEffectsFit_free(datamunge_stats_PanelFixedEffectsFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->covariance);
  datamunge_free(fit->fitted);
  datamunge_free(fit->residuals);
  datamunge_free(fit->unit_levels);
  datamunge_free(fit->time_levels);
  datamunge_free(fit->unit_effects);
  datamunge_free(fit->time_effects);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_PanelFixedEffectsFit_test_contrast(const double* coefficients, size_t p,
                                                                   const double* covariance, size_t rows, size_t cols,
                                                                   size_t cluster_df, const double* weights,
                                                                   size_t nweights, double null_value,
                                                                   datamunge_stats_PanelContrastResult* out) {
  long double estimate = 0, variance = 0, se;
  datamunge_stats_PanelContrastResult r;
  int finite = 1;
  size_t j, k;
  if (p != 0 && nweights == p && rows == p && cols == p) {
    for (j = 0; j < p; ++j)
      if (!isfinite(weights[j]) || !isfinite(coefficients[j])) finite = 0;
    for (j = 0; j < p * p; ++j)
      if (!isfinite(covariance[j])) finite = 0;
  }
  if (p == 0 || nweights != p || cluster_df == 0 || rows != p || cols != p || !isfinite(null_value) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: invalid contrast or fitted model");
  for (j = 0; j < p; ++j) {
    estimate += (long double)weights[j] * coefficients[j];
    for (k = 0; k < p; ++k) variance += (long double)weights[j] * covariance[j * p + k] * weights[k];
  }
  if (!(variance > 0))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "panel fixed effects: contrast variance must be positive");
  se = sqrtl(variance);
  r.t_statistic = (double)((estimate - null_value) / se);
  DATAMUNGE_TRY(pfe_output(estimate, &r.estimate));
  DATAMUNGE_TRY(pfe_output(se, &r.standard_error));
  r.df = cluster_df;
  DATAMUNGE_TRY(datamunge_stats_detail_student_test_p(r.t_statistic, (double)cluster_df,
                                                      DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r.p_value));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_two_way_fixed_effects(const double* predictors, size_t n, size_t p,
                                                          const double* response, const int64_t* unit,
                                                          const int64_t* time,
                                                          datamunge_stats_PanelFixedEffectsOptions options,
                                                          datamunge_stats_PanelFixedEffectsFit* out) {
  datamunge_stats_PanelFixedEffectsFit result;
  datamunge_stats_ClusterCovarianceResult cc;
  pfe_Incidence panel;
  pfe_Work w;
  size_t *unit_index = NULL, *time_index = NULL;
  long double *raw = NULL, *x_scale = NULL, *x = NULL, *time_design = NULL, *centered = NULL, *effects = NULL;
  long double *U = NULL, *s = NULL, *V = NULL, *beta = NULL, *fitted_within = NULL, *y_effects = NULL;
  long double *influence = NULL, *scores = NULL, *period_adjustment = NULL, *unit_total = NULL;
  const int64_t* labels[2];
  size_t ndims = 0, groups = 0, units, periods, fixed_rank, residual_df, i, j, k, t, u;
  long double cutoff, y_scale;
  datamunge_linalg_SVDInfo info;
  datamunge_status st = DATAMUNGE_OK;
  int finite = 1;

  memset(&result, 0, sizeof result);
  memset(&cc, 0, sizeof cc);
  memset(&panel, 0, sizeof panel);
  memset(&w, 0, sizeof w);
  for (i = 0; i < n * p && finite; ++i)
    if (!isfinite(predictors[i])) finite = 0;
  for (i = 0; i < n && finite; ++i)
    if (!isfinite(response[i])) finite = 0;
  if (p == 0 || n <= p || !(options.tolerance > 0 && options.tolerance < 1) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: invalid data or solver controls");
  if (n > (size_t)PTRDIFF_MAX / sizeof(long double) / p)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "panel fixed effects: slope design exceeds storage capacity");
  unit_index = (size_t*)pfe_zeros(n, sizeof(size_t));
  time_index = (size_t*)pfe_zeros(n, sizeof(size_t));
  if (!unit_index || !time_index) {
    st = pfe_no_memory();
    goto cleanup;
  }
  if ((st = pfe_encode(unit, n, &result.unit_levels, &result.nunits, unit_index)) != DATAMUNGE_OK) goto cleanup;
  if ((st = pfe_encode(time, n, &result.time_levels, &result.nperiods, time_index)) != DATAMUNGE_OK) goto cleanup;
  units = result.nunits;
  periods = result.nperiods;
  switch (options.clustering) {
    case DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT:
      labels[0] = unit;
      ndims = 1;
      groups = units;
      break;
    case DATAMUNGE_STATS_PANEL_CLUSTERING_TIME:
      labels[0] = time;
      ndims = 1;
      groups = periods;
      break;
    case DATAMUNGE_STATS_PANEL_CLUSTERING_UNIT_AND_TIME:
      labels[0] = unit;
      labels[1] = time;
      ndims = 2;
      groups = periods < units ? periods : units;
      break;
    default:
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: unknown clustering option");
      goto cleanup;
  }
  if (groups < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: at least two clusters per dimension are required");
    goto cleanup;
  }
  panel.n = n;
  panel.units = units;
  panel.periods = periods;
  panel.unit = unit_index;
  panel.time = time_index;
  if ((st = pfe_incidence(&panel)) != DATAMUNGE_OK) goto cleanup;
  fixed_rank = units + periods - panel.components;
  if (fixed_rank >= n - p) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: insufficient residual degrees of freedom");
    goto cleanup;
  }
  residual_df = n - p - fixed_rank;

  w.mean = (long double*)pfe_zeros(units, sizeof(long double));
  w.expanded = (long double*)pfe_zeros(n, sizeof(long double));
  w.centered = (long double*)pfe_zeros(n, sizeof(long double));
  w.residual = (long double*)pfe_zeros(periods, sizeof(long double));
  w.direction = (long double*)pfe_zeros(periods, sizeof(long double));
  w.scaled = (long double*)pfe_zeros(periods, sizeof(long double));
  w.applied = (long double*)pfe_zeros(periods, sizeof(long double));
  w.sums = (long double*)pfe_zeros(periods, sizeof(long double));
  raw = (long double*)pfe_zeros(n, sizeof(long double));
  x_scale = (long double*)pfe_zeros(p, sizeof(long double));
  x = (long double*)pfe_zeros(n * p, sizeof(long double));
  time_design = periods > SIZE_MAX / p ? NULL : (long double*)pfe_zeros(periods * p, sizeof(long double));
  centered = (long double*)pfe_zeros(n, sizeof(long double));
  effects = (long double*)pfe_zeros(periods, sizeof(long double));
  y_effects = (long double*)pfe_zeros(periods, sizeof(long double));
  U = (long double*)pfe_zeros(n * p, sizeof(long double));
  s = (long double*)pfe_zeros(p, sizeof(long double));
  V = (long double*)pfe_zeros(p * p, sizeof(long double));
  beta = (long double*)pfe_zeros(p, sizeof(long double));
  fitted_within = (long double*)pfe_zeros(n, sizeof(long double));
  influence = (long double*)pfe_zeros(p * p, sizeof(long double));
  scores = (long double*)pfe_zeros(n * p, sizeof(long double));
  period_adjustment = (long double*)pfe_zeros(periods, sizeof(long double));
  unit_total = (long double*)pfe_zeros(units, sizeof(long double));
  result.coefficients = (double*)pfe_zeros(p, sizeof(double));
  result.covariance = (double*)pfe_zeros(p * p, sizeof(double));
  result.fitted = (double*)pfe_zeros(n, sizeof(double));
  result.residuals = (double*)pfe_zeros(n, sizeof(double));
  result.unit_effects = (double*)pfe_zeros(units, sizeof(double));
  result.time_effects = (double*)pfe_zeros(periods, sizeof(double));
  if (!w.mean || !w.expanded || !w.centered || !w.residual || !w.direction || !w.scaled || !w.applied || !w.sums ||
      !raw || !x_scale || !x || !time_design || !centered || !effects || !y_effects || !U || !s || !V || !beta ||
      !fitted_within || !influence || !scores || !period_adjustment || !unit_total || !result.coefficients ||
      !result.covariance || !result.fitted || !result.residuals || !result.unit_effects || !result.time_effects) {
    st = pfe_no_memory();
    goto cleanup;
  }

  for (j = 0; j < p; ++j) {
    for (i = 0; i < n; ++i) raw[i] = predictors[i * p + j];
    pfe_center_unit(&panel, &w, raw, centered);
    x_scale[j] = pfe_norm(centered, n);
    if (x_scale[j] == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: constant slope predictor within units");
      goto cleanup;
    }
    for (i = 0; i < n; ++i) centered[i] /= x_scale[j];
    if ((st = pfe_absorb_periods(&panel, &w, centered, &options, effects)) != DATAMUNGE_OK) goto cleanup;
    for (i = 0; i < n; ++i) x[i * p + j] = centered[i];
    for (t = 0; t < periods; ++t) time_design[t * p + j] = effects[t];
  }
  memset(&info, 0, sizeof info);
  if ((st = datamunge_linalg_svd_ld(datamunge_cmat_ld_of(x, n, p), 0.0L, 60, datamunge_mat_ld_of(U, n, p), s,
                                    datamunge_mat_ld_of(V, p, p), &info)) != DATAMUNGE_OK)
    goto cleanup;
  {
    const long double a = 16.0L * options.tolerance, b = 32.0L * n * LDBL_EPSILON;
    cutoff = (a < b ? b : a) * sqrtl((long double)n);
  }
  if (!info.converged) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "panel fixed effects: slope factorization did not converge");
    goto cleanup;
  }
  if (s[p - 1] <= cutoff) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "panel fixed effects: aliased slopes after absorption");
    goto cleanup;
  }

  for (i = 0; i < n; ++i) raw[i] = response[i];
  pfe_center_unit(&panel, &w, raw, centered);
  y_scale = pfe_norm(centered, n);
  if (y_scale == 0) y_scale = 1;
  for (i = 0; i < n; ++i) centered[i] /= y_scale;
  if ((st = pfe_absorb_periods(&panel, &w, centered, &options, y_effects)) != DATAMUNGE_OK) goto cleanup;
  if ((st = datamunge_linalg_SVDDecomposition_solve_ld(datamunge_cmat_ld_of(U, n, p), s,
                                                       datamunge_cmat_ld_of(V, p, p), 0.0L,
                                                       datamunge_cvec_ld_of(centered, n),
                                                       datamunge_vec_ld_of(beta, p))) != DATAMUNGE_OK)
    goto cleanup;
  if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(x, n, p), datamunge_cvec_ld_of(beta, p),
                                             datamunge_vec_ld_of(fitted_within, n))) != DATAMUNGE_OK)
    goto cleanup;

  result.observations = n;
  result.slopes = p;
  result.connected_components = panel.components;
  result.fixed_effect_rank = fixed_rank;
  result.residual_df = residual_df;
  result.cluster_df = groups - 1;
  for (j = 0; j < p; ++j) {
    const long double multiplier = y_scale / x_scale[j];
    if ((st = pfe_output(beta[j] * multiplier, &result.coefficients[j])) != DATAMUNGE_OK) goto cleanup;
    for (k = 0; k < p; ++k) influence[j * p + k] = V[j * p + k] * multiplier / s[k];
  }
  for (i = 0; i < n; ++i) {
    const long double residual = centered[i] - fitted_within[i];
    if ((st = pfe_output(y_scale * residual, &result.residuals[i])) != DATAMUNGE_OK) goto cleanup;
    if ((st = pfe_output(response[i] - y_scale * residual, &result.fitted[i])) != DATAMUNGE_OK) goto cleanup;
    for (j = 0; j < p; ++j) {
      long double value = 0;
      for (k = 0; k < p; ++k) value += U[i * p + k] * influence[j * p + k];
      scores[i * p + j] = value * residual;
    }
  }
  if ((st = datamunge_stats_cluster_covariance_from_scores(scores, n, p, labels, ndims, residual_df,
                                                           options.finite_sample_adjustment ? 1 : 0, &cc)) !=
      DATAMUNGE_OK)
    goto cleanup;
  for (i = 0; i < p * p; ++i) result.covariance[i] = cc.covariance[i];

  /* Combine the period solutions for the outcome and all slope columns. */
  if ((st = datamunge_linalg_dense_matvec_ld(datamunge_cmat_ld_of(time_design, periods, p),
                                             datamunge_cvec_ld_of(beta, p),
                                             datamunge_vec_ld_of(period_adjustment, periods))) != DATAMUNGE_OK)
    goto cleanup;
  for (t = 0; t < periods; ++t) {
    y_effects[t] -= period_adjustment[t];
    if ((st = pfe_output(y_effects[t] * y_scale, &result.time_effects[t])) != DATAMUNGE_OK) goto cleanup;
  }
  for (i = 0; i < n; ++i) {
    long double adjusted = raw[i] / y_scale - y_effects[panel.time[i]];
    for (j = 0; j < p; ++j) adjusted -= beta[j] * (predictors[i * p + j] / x_scale[j]);
    unit_total[panel.unit[i]] += adjusted;
  }
  for (u = 0; u < units; ++u)
    if ((st = pfe_output(y_scale * (unit_total[u] / panel.count[u]), &result.unit_effects[u])) != DATAMUNGE_OK)
      goto cleanup;
  *out = result;
  memset(&result, 0, sizeof result);

cleanup:
  datamunge_stats_PanelFixedEffectsFit_free(&result);
  datamunge_stats_ClusterCovarianceResult_free(&cc);
  datamunge_free(panel.count);
  datamunge_free(panel.first);
  datamunge_free(panel.inverse_diagonal);
  datamunge_free(unit_index);
  datamunge_free(time_index);
  datamunge_free(w.mean);
  datamunge_free(w.expanded);
  datamunge_free(w.centered);
  datamunge_free(w.residual);
  datamunge_free(w.direction);
  datamunge_free(w.scaled);
  datamunge_free(w.applied);
  datamunge_free(w.sums);
  datamunge_free(raw);
  datamunge_free(x_scale);
  datamunge_free(x);
  datamunge_free(time_design);
  datamunge_free(centered);
  datamunge_free(effects);
  datamunge_free(y_effects);
  datamunge_free(U);
  datamunge_free(s);
  datamunge_free(V);
  datamunge_free(beta);
  datamunge_free(fitted_within);
  datamunge_free(influence);
  datamunge_free(scores);
  datamunge_free(period_adjustment);
  datamunge_free(unit_total);
  return st;
}
