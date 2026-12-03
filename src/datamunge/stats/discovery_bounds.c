/** @file discovery_bounds.c
 *  @brief Fixed-threshold null fraction estimation and accelerated Simes closure. */
#include <datamunge/stats/discovery_bounds.h>

#include <datamunge/base/alloc.h>
#include <datamunge/stats/p_adjust.h>

#include <stdlib.h>
#include <string.h>

static datamunge_status check_probabilities(const double* values, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!(values[i] >= 0 && values[i] <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "discovery inference: p-values must be in [0,1]");
  return DATAMUNGE_OK;
}

static int cmp_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static int cmp_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

/* Sorted copy of n valid (non-NaN) values; NULL on allocation failure (n > 0). */
static double* sorted_copy(const double* p, size_t n) {
  double* o = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!o) return NULL;
  if (n) memcpy(o, p, n * sizeof(double));
  qsort(o, n, sizeof(double), cmp_double);
  return o;
}

/* Largest cardinality of a locally nonrejected intersection (ordered ascending). A nonrejected
 * tail remains nonrejected when its smallest value is removed, so the size is bisected. */
static size_t largest_nonrejected(const double* ordered, size_t n, double alpha) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    /* Integer midpoint rounded towards hi (P0811R3 midpoint(hi, lo)). */
    const size_t size = hi - (hi - lo) / 2;
    int rejected = 0;
    for (size_t j = 0; j < size && !rejected; ++j)
      rejected = (long double)size * ordered[n - size + j] <= (long double)alpha * (long double)(j + 1);
    if (rejected)
      hi = size - 1;
    else
      lo = size;
  }
  return lo;
}

datamunge_status datamunge_stats_storey_qvalues(const double* p, size_t n, const double* thresholds, size_t k,
                                                int add_one, double* null_fractions, double* q_values) {
  DATAMUNGE_TRY(check_probabilities(p, n));
  if (n == 0 || k == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Storey q-values: p-values and thresholds must be nonempty");
  double* ordered = sorted_copy(p, n);
  double* bh = (double*)datamunge_alloc(n * sizeof(double));
  if (!ordered || !bh) {
    datamunge_free(ordered);
    datamunge_free(bh);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Storey q-values: out of memory");
  }
  datamunge_status s = datamunge_stats_p_adjust(p, n, DATAMUNGE_STATS_P_ADJUST_BH, bh);
  for (size_t t = 0; s == DATAMUNGE_OK && t < k; ++t) {
    const double threshold = thresholds[t];
    if (!(threshold >= 0 && threshold < 1)) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Storey q-values: threshold must be in [0,1)");
      break;
    }
    /* Number of p-values above the threshold (end - upper_bound). */
    size_t lo = 0, hi = n;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (threshold < ordered[mid])
        hi = mid;
      else
        lo = mid + 1;
    }
    const size_t tail = n - lo;
    const long double raw =
        ((long double)tail + (long double)(add_one != 0)) / ((long double)n * (1 - (long double)threshold));
    const double fraction = threshold == 0 ? 1.0 : (double)(raw < 1.0L ? raw : 1.0L);
    null_fractions[t] = fraction;
    double* q = q_values + t * n;
    for (size_t i = 0; i < n; ++i) q[i] = bh[i] * fraction;
  }
  datamunge_free(ordered);
  datamunge_free(bh);
  return s;
}

datamunge_status datamunge_stats_SimesDiscoveryBounds_init(const double* p, size_t n, double alpha,
                                                          datamunge_stats_SimesDiscoveryBounds* out) {
  DATAMUNGE_TRY(check_probabilities(p, n));
  if (!(alpha > 0 && alpha < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Simes discovery bounds: alpha must be in (0,1)");
  double* ordered = sorted_copy(p, n);
  if (!ordered) return datamunge_error(DATAMUNGE_NO_MEMORY, "Simes discovery bounds: out of memory");
  out->p = p;
  out->size = n;
  out->alpha = alpha;
  out->nonrejected_size = largest_nonrejected(ordered, n, alpha);
  datamunge_free(ordered);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_SimesDiscoveryBounds_lower_bound(const datamunge_stats_SimesDiscoveryBounds* self,
                                                                 const size_t* indices, size_t k, size_t* out) {
  size_t* selected = (size_t*)datamunge_alloc((k ? k : 1) * sizeof(size_t));
  if (!selected) return datamunge_error(DATAMUNGE_NO_MEMORY, "Simes discovery bounds: out of memory");
  if (k) memcpy(selected, indices, k * sizeof(size_t));
  qsort(selected, k, sizeof(size_t), cmp_size);
  int invalid = k > 0 && selected[k - 1] >= self->size;
  for (size_t i = 1; i < k && !invalid; ++i) invalid = selected[i - 1] == selected[i];
  if (invalid) {
    datamunge_free(selected);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Simes discovery bounds: invalid subset indices");
  }
  if (self->nonrejected_size == 0) {
    datamunge_free(selected);
    *out = k;
    return DATAMUNGE_OK;
  }
  /* The selected p-values in ascending order (only their values matter). */
  double* ps = (double*)datamunge_alloc((k ? k : 1) * sizeof(double));
  if (!ps) {
    datamunge_free(selected);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Simes discovery bounds: out of memory");
  }
  for (size_t i = 0; i < k; ++i) ps[i] = self->p[selected[i]];
  datamunge_free(selected);
  qsort(ps, k, sizeof(double), cmp_double);
  size_t count = 0, bound = 0;
  for (size_t rank = 0; rank < k; ++rank) {
    const long double cutoff = (long double)self->alpha * (long double)(rank + 1);
    while (count < k && (long double)self->nonrejected_size * ps[count] <= cutoff) ++count;
    if (count > rank) {
      const size_t c = count - rank;
      bound = bound < c ? c : bound;
    }
  }
  datamunge_free(ps);
  *out = bound;
  return DATAMUNGE_OK;
}
