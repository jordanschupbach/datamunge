/** @file survival_tests.c
 *  @brief Per-stratum risk-set sweep for weighted observed-minus-expected events and their
 *         covariance. */

#include <datamunge/stats/survival_tests.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/detail/test_common.h>

#include <math.h>
#include <string.h>

/** @brief Sort context: records, their strata (or NULL) and the comparison. */
typedef struct Order {
  const datamunge_stats_SurvivalObservation* obs; /**< Records. */
  const int* strata;                              /**< Stratum labels or NULL. */
} Order;

/** @brief Stratum of record @p i (0 without strata). */
static int stratum_of(const Order* o, size_t i) { return o->strata ? o->strata[i] : 0; }

/** @brief Order by stratum, then time, events before censorings (as survdiff). */
static int record_less(const Order* o, size_t a, size_t b) {
  const int sa = stratum_of(o, a), sb = stratum_of(o, b);
  if (sa != sb) return sa < sb;
  if (o->obs[a].time != o->obs[b].time) return o->obs[a].time < o->obs[b].time;
  return o->obs[a].event > o->obs[b].event;
}

/** @brief Bottom-up stable merge sort of record indices (tmp holds n entries). */
static void sort_records(const Order* o, size_t* v, size_t* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = record_less(o, v[b], v[a]) ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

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

void datamunge_stats_SurvivalGroupTest_clear(datamunge_stats_SurvivalGroupTest* r) {
  if (!r) return;
  datamunge_free(r->groups);
  datamunge_free(r->observed);
  datamunge_free(r->expected);
  datamunge_free(r->variance);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_survival_group_test(const datamunge_stats_SurvivalObservation* observations,
                                                    size_t n, const int* groups, size_t n_labels,
                                                    const datamunge_stats_SurvivalGroupTestOptions* options,
                                                    datamunge_stats_SurvivalGroupTest* out) {
  datamunge_stats_SurvivalGroupTestOptions defaults;
  const datamunge_stats_SurvivalGroupTestOptions* opt = options;
  datamunge_stats_SurvivalGroupTest r;
  Order ord;
  size_t *index = NULL, *order = NULL, *keep = NULL, *piv = NULL;
  int* labels_tmp = NULL;
  double *km = NULL, *risk = NULL, *v = NULL, *diff = NULL, *sol = NULL;
  size_t i, g, begin, m, n_keep = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (!opt) {
    memset(&defaults, 0, sizeof defaults);
    opt = &defaults;
  }
  if (n_labels != n || (opt->n_strata != 0 && opt->n_strata != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "survival_group_test: need one group (and stratum) per observation");
  if (!(opt->rho >= 0) || !(opt->gamma >= 0) || !isfinite(opt->rho) || !isfinite(opt->gamma))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "survival_group_test: weight exponents must be finite and nonnegative");
  for (i = 0; i < n; ++i)
    if (!isfinite(observations[i].time) || observations[i].time < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival_group_test: times must be finite and nonnegative");

#define SGT_ALLOC(p, count)                                                    \
  do {                                                                         \
    (p) = datamunge_alloc(((count) != 0 ? (count) : 1) * sizeof *(p));            \
    if (!(p)) {                                                                \
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "survival_group_test: out of memory"); \
      goto done;                                                               \
    }                                                                          \
  } while (0)

  /* Distinct group labels in increasing order. */
  SGT_ALLOC(r.groups, n);
  SGT_ALLOC(labels_tmp, n);
  if (n) memcpy(r.groups, groups, n * sizeof *groups);
  sort_ints(r.groups, labels_tmp, n);
  g = 0;
  for (i = 0; i < n; ++i)
    if (g == 0 || r.groups[g - 1] != r.groups[i]) r.groups[g++] = r.groups[i];
  r.n_groups = g;
  if (g < 2) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "survival_group_test: need at least two groups");
    goto done;
  }
  SGT_ALLOC(index, n);
  for (i = 0; i < n; ++i) {
    size_t lo = 0, hi = g;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (r.groups[mid] < groups[i]) lo = mid + 1;
      else hi = mid;
    }
    index[i] = lo;
  }
  SGT_ALLOC(r.observed, g);
  SGT_ALLOC(r.expected, g);
  SGT_ALLOC(r.variance, g * g);
  for (i = 0; i < g; ++i) r.observed[i] = r.expected[i] = 0.0;
  for (i = 0; i < g * g; ++i) r.variance[i] = 0.0;

  /* Order by stratum, then time, events before censorings (as survdiff). */
  SGT_ALLOC(order, 2 * n);
  for (i = 0; i < n; ++i) order[i] = i;
  ord.obs = observations;
  ord.strata = opt->n_strata ? opt->strata : NULL;
  sort_records(&ord, order, order + n, n);
  SGT_ALLOC(km, n);
  SGT_ALLOC(risk, g);
  for (begin = 0; begin < n;) {
    size_t end = begin, j;
    double s = 1;
    while (end < n && stratum_of(&ord, order[end]) == stratum_of(&ord, order[begin])) ++end;
    /* Left-continuous pooled Kaplan-Meier within the stratum. */
    for (i = begin; i < end;) {
      double deaths = 0, at_risk;
      j = i;
      while (j < end && observations[order[j]].time == observations[order[i]].time) {
        km[j - begin] = s;
        deaths += observations[order[j]].event ? 1 : 0;
        ++j;
      }
      at_risk = (double)(end - i);
      s *= (at_risk - deaths) / at_risk;
      i = j;
    }
    /* Backward sweep accumulates the risk set by group. */
    for (i = 0; i < g; ++i) risk[i] = 0.0;
    for (i = end; i > begin;) {
      const double t = observations[order[i - 1]].time;
      const double surv = km[i - 1 - begin];
      double w = 1, deaths = 0, total;
      if (opt->rho != 0) w *= pow(surv, opt->rho);
      if (opt->gamma != 0) w *= pow(1 - surv, opt->gamma);
      j = i;
      while (j > begin && observations[order[j - 1]].time == t) {
        const size_t k = index[order[j - 1]];
        risk[k] += 1;
        if (observations[order[j - 1]].event) {
          deaths += 1;
          r.observed[k] += w;
        }
        --j;
      }
      i = j;
      total = (double)(end - i);
      if (deaths > 0) {
        size_t k, a, b;
        for (k = 0; k < g; ++k) r.expected[k] += w * deaths * risk[k] / total;
        if (total > 1) {
          const double w2 = w * w;
          for (a = 0; a < g; ++a) {
            const double tmp = w2 * deaths * risk[a] * (total - deaths) / (total * (total - 1));
            r.variance[a * g + a] += tmp;
            for (b = 0; b < g; ++b) r.variance[a * g + b] -= tmp * risk[b] / total;
          }
        }
      }
    }
    begin = end;
  }
  /* Quadratic form over groups with positive expectation, dropping the first of them. */
  SGT_ALLOC(keep, g);
  for (i = 0; i < g; ++i)
    if (r.expected[i] > 0) keep[n_keep++] = i;
  if (n_keep < 2) {
    r.chi_square = 0;
    r.degrees_of_freedom = 0;
    r.p_value = 1;
    goto done;
  }
  m = n_keep - 1;
  {
    size_t a, b;
    int singular = 0;
    SGT_ALLOC(v, m * m);
    SGT_ALLOC(diff, m);
    SGT_ALLOC(sol, m);
    SGT_ALLOC(piv, m);
    for (a = 0; a < m; ++a) {
      diff[a] = r.observed[keep[a + 1]] - r.expected[keep[a + 1]];
      for (b = 0; b < m; ++b) v[a * m + b] = r.variance[keep[a + 1] * g + keep[b + 1]];
    }
    st = datamunge_linalg_lu_f64(datamunge_mat_f64_of(v, m, m), piv, &singular);
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_LUDecomposition_solve_f64(datamunge_cmat_f64_of(v, m, m), piv, singular,
                                                      datamunge_cvec_f64_of(diff, m), datamunge_vec_f64_of(sol, m));
    if (st != DATAMUNGE_OK) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "survival_group_test: covariance of observed minus expected is singular");
      goto done;
    }
    r.chi_square = 0;
    for (a = 0; a < m; ++a) r.chi_square += sol[a] * diff[a];
    r.degrees_of_freedom = m;
    r.p_value = datamunge_stats_detail_chi_squared_test_survival(r.chi_square, (double)m);
  }
#undef SGT_ALLOC
done:
  datamunge_free(index);
  datamunge_free(order);
  datamunge_free(keep);
  datamunge_free(piv);
  datamunge_free(labels_tmp);
  datamunge_free(km);
  datamunge_free(risk);
  datamunge_free(v);
  datamunge_free(diff);
  datamunge_free(sol);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_SurvivalGroupTest_clear(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}
