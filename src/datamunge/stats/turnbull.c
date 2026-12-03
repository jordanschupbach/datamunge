/** @file turnbull.c
 *  @brief Innermost intervals from keyed endpoints and self-consistency iteration for their masses.
 */
#include <datamunge/stats/turnbull.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/* Ordered endpoint key: at equal values, closed left ends come first, then right ends, then open left ends. */
typedef struct key {
  double value;
  int rank; /* 0 closed left, 1 right, 2 open left */
} key;

typedef struct end_key {
  key k;
  int is_left;
} end_key;

/* Lexicographic (value, rank) comparison: -1, 0 or 1 (no NaN values reach here). */
static int key_cmp(key a, key b) {
  if (a.value < b.value) return -1;
  if (b.value < a.value) return 1;
  return (a.rank > b.rank) - (a.rank < b.rank);
}

static int end_less(const end_key* a, const end_key* b) {
  const int c = key_cmp(a->k, b->k);
  if (c != 0) return c < 0;
  return a->is_left < b->is_left;
}

/* Stable bottom-up merge sort of @p v (length n) using scratch @p tmp. */
static void sort_ends(end_key* v, end_key* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = end_less(&v[j], &v[i]) ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

datamunge_stats_TurnbullOptions datamunge_stats_TurnbullOptions_default(void) {
  datamunge_stats_TurnbullOptions o;
  o.tolerance = 1e-10;
  o.max_iterations = 100000;
  return o;
}

void datamunge_stats_TurnbullEstimate_clear(datamunge_stats_TurnbullEstimate* estimate) {
  if (!estimate) return;
  datamunge_free(estimate->intervals);
  memset(estimate, 0, sizeof *estimate);
}

double datamunge_stats_turnbull_survival(const datamunge_stats_TurnbullInterval* intervals, size_t n, double time) {
  double s = 1;
  size_t k;
  for (k = 0; k < n; ++k) {
    const datamunge_stats_TurnbullInterval* i = &intervals[k];
    if (i->upper < time || (i->upper == time && (i->lower_closed || i->lower < time))) s -= i->mass;
  }
  return s < 0.0 ? 0.0 : s; /* std::max(s, 0.0) */
}

/* Self-consistency gradient d_j = sum_{i: j in I_i} 1 / sum_{l in I_i} p_l. */
static void gradient(size_t n, size_t m, const size_t* start, const size_t* members, const double* p, double* d) {
  size_t i, k;
  for (k = 0; k < m; ++k) d[k] = 0.0;
  for (i = 0; i < n; ++i) {
    double total = 0;
    for (k = start[i]; k < start[i + 1]; ++k) total += p[members[k]];
    for (k = start[i]; k < start[i + 1]; ++k) d[members[k]] += 1 / total;
  }
}

datamunge_status datamunge_stats_turnbull(const datamunge_stats_CensoredTime* times, size_t n,
                                          const datamunge_stats_TurnbullOptions* options,
                                          datamunge_stats_TurnbullEstimate* out) {
  datamunge_stats_TurnbullEstimate e;
  key *obs = NULL, *inner = NULL;
  end_key *ends = NULL, *tmp = NULL;
  size_t *start = NULL, *members = NULL;
  double *p = NULL, *d = NULL;
  size_t i, j, k, m = 0, count, support;
  double nd, total;
  datamunge_status st = DATAMUNGE_OK;

  memset(&e, 0, sizeof e);
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "turnbull: no observations");
  for (i = 0; i < n; ++i) {
    const datamunge_stats_CensoredTime t = times[i];
    if (isnan(t.lower) || isnan(t.upper) || !(t.lower >= 0) || isinf(t.lower) || t.upper < t.lower)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "turnbull: invalid censored time");
  }
  if (n > ((size_t)-1) / (4 * sizeof(end_key))) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  obs = (key*)datamunge_alloc(2 * n * sizeof(key));
  ends = (end_key*)datamunge_alloc(2 * n * sizeof(end_key));
  tmp = (end_key*)datamunge_alloc(2 * n * sizeof(end_key));
  start = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!obs || !ends || !tmp || !start) goto oom;
  for (i = 0; i < n; ++i) {
    key left, right;
    left.value = times[i].lower;
    left.rank = times[i].lower == times[i].upper ? 0 : 2;
    right.value = times[i].upper;
    right.rank = 1;
    obs[2 * i] = left;
    obs[2 * i + 1] = right;
    ends[2 * i].k = left;
    ends[2 * i].is_left = 1;
    ends[2 * i + 1].k = right;
    ends[2 * i + 1].is_left = 0;
  }
  sort_ends(ends, tmp, 2 * n);
  inner = (key*)tmp; /* at most n innermost intervals: 2n keys fit in the scratch buffer */
  for (k = 0; k + 1 < 2 * n; ++k)
    if (ends[k].is_left && !ends[k + 1].is_left) {
      inner[2 * m] = ends[k].k;
      inner[2 * m + 1] = ends[k + 1].k;
      ++m;
    }
  /* Membership (CSR): interval j lies within observation i. */
  count = 0;
  for (i = 0; i < n; ++i)
    for (j = 0; j < m; ++j)
      if (key_cmp(obs[2 * i], inner[2 * j]) <= 0 && key_cmp(inner[2 * j + 1], obs[2 * i + 1]) <= 0) ++count;
  members = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
  p = (double*)datamunge_alloc(m * sizeof(double));
  d = (double*)datamunge_alloc(m * sizeof(double));
  if (!members || !p || !d) goto oom;
  count = 0;
  for (i = 0; i < n; ++i) {
    start[i] = count;
    for (j = 0; j < m; ++j)
      if (key_cmp(obs[2 * i], inner[2 * j]) <= 0 && key_cmp(inner[2 * j + 1], obs[2 * i + 1]) <= 0)
        members[count++] = j;
  }
  start[n] = count;
  for (j = 0; j < m; ++j) p[j] = 1.0 / (double)m;
  nd = (double)n;
  /* Self-consistency iterations; after each convergence, drop masses whose d_j is clearly below n
   * (they converge to zero only geometrically under EM) and revive any dropped interval whose d_j
   * exceeds n, then iterate again. */
  for (e.iterations = 0; e.iterations < options->max_iterations; ++e.iterations) {
    gradient(n, m, start, members, p, d);
    e.kkt_violation = -1;
    for (j = 0; j < m; ++j) {
      const double v = d[j] / nd - 1;
      e.kkt_violation = e.kkt_violation < v ? v : e.kkt_violation;
    }
    if (e.kkt_violation <= options->tolerance) {
      int changed = 0;
      for (j = 0; j < m; ++j)
        if (p[j] > 0 && d[j] / nd < 1 - 1e-6) {
          p[j] = 0;
          changed = 1;
        }
      if (!changed) {
        e.converged = 1;
        break;
      }
      total = 0;
      for (j = 0; j < m; ++j) total += p[j];
      for (j = 0; j < m; ++j) p[j] /= total;
      continue;
    }
    for (j = 0; j < m; ++j) {
      if (p[j] == 0 && d[j] / nd > 1 + options->tolerance) p[j] = 1e-6;
      p[j] *= d[j] / nd;
    }
    total = 0;
    for (j = 0; j < m; ++j) total += p[j];
    for (j = 0; j < m; ++j) p[j] /= total;
  }
  total = 0;
  for (j = 0; j < m; ++j) total += p[j];
  e.candidate_intervals = m;
  support = 0;
  for (j = 0; j < m; ++j)
    if (p[j] > 0) ++support;
  if (support) {
    e.intervals = (datamunge_stats_TurnbullInterval*)datamunge_alloc(support * sizeof *e.intervals);
    if (!e.intervals) goto oom;
  }
  for (j = 0; j < m; ++j)
    if (p[j] > 0) {
      datamunge_stats_TurnbullInterval* iv = &e.intervals[e.n_intervals++];
      iv->lower = inner[2 * j].value;
      iv->upper = inner[2 * j + 1].value;
      iv->lower_closed = inner[2 * j].rank == 0;
      iv->mass = p[j] / total;
    }
  for (i = 0; i < n; ++i) {
    double s = 0;
    for (k = start[i]; k < start[i + 1]; ++k) s += p[members[k]] / total;
    e.log_likelihood += log(s);
  }
  *out = e;
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
done:
  datamunge_free(obs);
  datamunge_free(ends);
  datamunge_free(tmp);
  datamunge_free(start);
  datamunge_free(members);
  datamunge_free(p);
  datamunge_free(d);
  return st;
}
