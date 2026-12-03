/** @file p_adjust.c
 *  @brief R's p.adjust methods and the Westfall-Young / Romano-Wolf resampling adjustments. */
#include <datamunge/stats/p_adjust.h>
#include <datamunge/base/alloc.h>

#include <ctype.h>
#include <math.h>
#include <string.h>

static double dmin(double a, double b) { return b < a ? b : a; } /* std::min */
static double dmax(double a, double b) { return a < b ? b : a; } /* std::max */

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Stable merge sort of indices: ascending by p (descending when desc). */
static void merge_sort_index(size_t* a, size_t* tmp, size_t n, const double* p, int desc) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort_index(a, tmp, h, p, desc);
  merge_sort_index(a + h, tmp, n - h, p, desc);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    const int take_right = desc ? p[a[j]] > p[a[i]] : p[a[j]] < p[a[i]];
    tmp[k++] = take_right ? a[j++] : a[i++];
  }
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/* order[0..n) receives the stable order; tmp holds n more entries. */
static void order_of(const double* p, size_t n, int desc, size_t* order, size_t* tmp) {
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort_index(order, tmp, n, p, desc);
}

static void hommel(const double* p, size_t n, const size_t* o, double* p_sorted, double* q, double* pa, double* out) {
  for (size_t k = 0; k < n; ++k) p_sorted[k] = p[o[k]];
  double min_np_over_i = INFINITY;
  for (size_t k = 0; k < n; ++k) min_np_over_i = dmin(min_np_over_i, (double)n * p_sorted[k] / (double)(k + 1));
  for (size_t k = 0; k < n; ++k) q[k] = pa[k] = min_np_over_i;
  for (long j = (long)n - 1; j >= 2; --j) {
    const size_t len_i1 = n - (size_t)j + 1;
    double q1 = INFINITY;
    for (size_t t = 0; t < (size_t)j - 1; ++t) {
      const size_t idx = len_i1 + t;
      const double divisor = (double)(t + 2);
      q1 = dmin(q1, (double)j * p_sorted[idx] / divisor);
    }
    for (size_t k = 0; k < len_i1; ++k) q[k] = dmin((double)j * p_sorted[k], q1);
    for (size_t k = len_i1; k < n; ++k) q[k] = q[len_i1 - 1];
    for (size_t k = 0; k < n; ++k) pa[k] = dmax(pa[k], q[k]);
  }
  for (size_t k = 0; k < n; ++k) out[o[k]] = dmax(pa[k], p_sorted[k]);
}

datamunge_status datamunge_stats_p_adjust(const double* p, size_t n, datamunge_stats_PAdjustMethod method,
                                          double* out) {
  if (n <= 1 || (int)method < 0 || method >= DATAMUNGE_STATS_P_ADJUST_NONE) {
    if (out != p && n) memmove(out, p, n * sizeof(double));
    return DATAMUNGE_OK;
  }
  /* Matches R: hommel isn't defined for n == 2, so it falls back to hochberg. */
  if (method == DATAMUNGE_STATS_P_ADJUST_HOMMEL && n == 2) method = DATAMUNGE_STATS_P_ADJUST_HOCHBERG;
  const double nd = (double)n;
  if (method == DATAMUNGE_STATS_P_ADJUST_BONFERRONI) {
    for (size_t i = 0; i < n; ++i) out[i] = dmin(1.0, nd * p[i]);
    return DATAMUNGE_OK;
  }
  size_t* o = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  if (!o) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  switch (method) {
  case DATAMUNGE_STATS_P_ADJUST_HOLM: {
    order_of(p, n, 0, o, o + n);
    double running_max = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const double factor = (double)(n - k);
      running_max = dmax(running_max, factor * p[o[k]]);
      out[o[k]] = dmin(1.0, running_max);
    }
    break;
  }
  case DATAMUNGE_STATS_P_ADJUST_HOCHBERG: {
    order_of(p, n, 1, o, o + n);
    double running_min = INFINITY;
    for (size_t k = 0; k < n; ++k) {
      const double factor = (double)(k + 1);
      running_min = dmin(running_min, factor * p[o[k]]);
      out[o[k]] = dmin(1.0, running_min);
    }
    break;
  }
  case DATAMUNGE_STATS_P_ADJUST_BH: {
    order_of(p, n, 1, o, o + n);
    double running_min = INFINITY;
    for (size_t k = 0; k < n; ++k) {
      const double i = (double)(n - k);
      running_min = dmin(running_min, (nd / i) * p[o[k]]);
      out[o[k]] = dmin(1.0, running_min);
    }
    break;
  }
  case DATAMUNGE_STATS_P_ADJUST_BY: {
    double q = 0.0;
    for (size_t j = 1; j <= n; ++j) q += 1.0 / (double)j;
    order_of(p, n, 1, o, o + n);
    double running_min = INFINITY;
    for (size_t k = 0; k < n; ++k) {
      const double i = (double)(n - k);
      running_min = dmin(running_min, (q * nd / i) * p[o[k]]);
      out[o[k]] = dmin(1.0, running_min);
    }
    break;
  }
  case DATAMUNGE_STATS_P_ADJUST_HOMMEL: {
    double* work = (double*)datamunge_alloc(3 * n * sizeof(double));
    if (!work) {
      status = no_memory();
      break;
    }
    order_of(p, n, 0, o, o + n);
    hommel(p, n, o, work, work + n, work + 2 * n, out);
    datamunge_free(work);
    break;
  }
  default: break;
  }
  datamunge_free(o);
  return status;
}

datamunge_status datamunge_stats_p_adjust_method(datamunge_text name, datamunge_stats_PAdjustMethod* out) {
  static const struct {
    const char* key;
    datamunge_stats_PAdjustMethod method;
  } table[] = {{"holm", DATAMUNGE_STATS_P_ADJUST_HOLM},
               {"hochberg", DATAMUNGE_STATS_P_ADJUST_HOCHBERG},
               {"hommel", DATAMUNGE_STATS_P_ADJUST_HOMMEL},
               {"bonferroni", DATAMUNGE_STATS_P_ADJUST_BONFERRONI},
               {"bh", DATAMUNGE_STATS_P_ADJUST_BH},
               {"fdr", DATAMUNGE_STATS_P_ADJUST_BH},
               {"by", DATAMUNGE_STATS_P_ADJUST_BY},
               {"none", DATAMUNGE_STATS_P_ADJUST_NONE}};
  for (size_t t = 0; t < sizeof table / sizeof table[0]; ++t) {
    const size_t len = strlen(table[t].key);
    if (len != name.size) continue;
    size_t i = 0;
    while (i < len && (char)tolower((unsigned char)name.data[i]) == table[t].key[i]) ++i;
    if (i == len) {
      *out = table[t].method;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                         "p_adjust: unknown method '%.*s'; use holm, hochberg, hommel, bonferroni, BH, BY, fdr or none",
                         (int)name.size, name.data ? name.data : "");
}

datamunge_status datamunge_stats_westfall_young_adjust(const double* const* resampled_p, size_t resamples,
                                                       const double* sorted_p, size_t m, double* adj) {
  if (m == 0) return DATAMUNGE_OK;
  if (resamples == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "westfall_young_adjust: at least one resample is required");
  double* resample_min = (double*)datamunge_alloc(resamples * sizeof(double));
  if (!resample_min) return no_memory();
  for (size_t b = 0; b < resamples; ++b) {
    double v = resampled_p[b][0];
    for (size_t k = 1; k < m; ++k)
      if (resampled_p[b][k] < v) v = resampled_p[b][k];
    resample_min[b] = v;
  }
  for (size_t k = 0; k < m; ++k) {
    size_t count = 0;
    for (size_t b = 0; b < resamples; ++b)
      if (resample_min[b] <= sorted_p[k]) ++count;
    adj[k] = (double)count / (double)resamples;
  }
  for (size_t k = 1; k < m; ++k) adj[k] = dmax(adj[k], adj[k - 1]);
  datamunge_free(resample_min);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_romano_wolf_adjust(const double* const* resampled_p, size_t resamples,
                                                    const double* sorted_p, size_t m, double* adj) {
  if (m == 0) return DATAMUNGE_OK;
  if (resamples == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "romano_wolf_adjust: at least one resample is required");
  double* qmin = (double*)datamunge_alloc(resamples * sizeof(double));
  if (!qmin) return no_memory();
  for (size_t b = 0; b < resamples; ++b) qmin[b] = INFINITY;
  for (size_t k = m; k-- > 0;) {
    size_t count = 0;
    for (size_t b = 0; b < resamples; ++b) {
      qmin[b] = dmin(qmin[b], resampled_p[b][k]);
      if (qmin[b] <= sorted_p[k]) ++count;
    }
    adj[k] = (double)count / (double)resamples;
  }
  for (size_t k = 1; k < m; ++k) adj[k] = dmax(adj[k], adj[k - 1]);
  datamunge_free(qmin);
  return DATAMUNGE_OK;
}
