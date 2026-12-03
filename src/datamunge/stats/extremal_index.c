/** @file extremal_index.c
 *  @brief Intervals and runs extremal-index estimators, cluster bootstrap and declustering
 *         (see extremal_index.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/extremal_index.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "extremal_index: out of memory");
}

static double intervals_theta(const size_t* gaps, size_t n, bool* short_gaps) {
  bool all_short = true;
  for (size_t i = 0; i < n; ++i)
    if (gaps[i] > 2) all_short = false;
  *short_gaps = all_short;
  double s1 = 0, s2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double t = (double)gaps[i];
    if (all_short) {
      s1 += t;
      s2 += t * t;
    } else {
      s1 += t - 1;
      s2 += (t - 1) * (t - 2);
    }
  }
  const double v = 2 * s1 * s1 / ((double)n * s2);
  return v < 1.0 ? v : 1.0;
}

/* Descending merge sort of n values (scratch of n values). */
static void sort_desc(size_t* v, size_t* scratch, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) scratch[k++] = v[j] > v[i] ? v[j++] : v[i++];
      while (i < mid) scratch[k++] = v[i++];
      while (j < hi) scratch[k++] = v[j++];
    }
    memcpy(v, scratch, n * sizeof *v);
    if (width > SIZE_MAX / 2) break;
  }
}

static void sort_doubles(double* v, double* scratch, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) scratch[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) scratch[k++] = v[i++];
      while (j < hi) scratch[k++] = v[j++];
    }
    memcpy(v, scratch, n * sizeof *v);
    if (width > SIZE_MAX / 2) break;
  }
}

static datamunge_status intervals_run_length(const size_t* gaps, size_t n, double theta, size_t* out) {
  const double count = (double)(n + 1);
  const size_t k = (size_t)ceil(theta * count - 1e-9);
  *out = 0;
  if (k >= n + 1 || k == 0) return DATAMUNGE_OK;
  size_t* sorted = datamunge_alloc(2 * n * sizeof *sorted);
  if (!sorted) return no_memory();
  memcpy(sorted, gaps, n * sizeof *sorted);
  sort_desc(sorted, sorted + n, n);
  *out = sorted[k - 1];
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}

static size_t count_clusters(const size_t* gaps, size_t n, size_t r) {
  size_t c = 1;
  for (size_t i = 0; i < n; ++i)
    if (gaps[i] > r) ++c;
  return c;
}

static datamunge_status estimate(const size_t* gaps, size_t n, const datamunge_stats_ExtremalIndexOptions* o,
                                 bool* short_gaps, size_t* r, size_t* clusters, double* theta) {
  *short_gaps = false;
  if (o->method == DATAMUNGE_STATS_EXTREMAL_RUNS) {
    *r = o->run_length;
    *clusters = count_clusters(gaps, n, *r);
    *theta = (double)*clusters / (double)(n + 1);
    return DATAMUNGE_OK;
  }
  *theta = intervals_theta(gaps, n, short_gaps);
  DATAMUNGE_TRY(intervals_run_length(gaps, n, *theta, r));
  *clusters = count_clusters(gaps, n, *r);
  return DATAMUNGE_OK;
}

static double quantile7(const double* v, size_t n, double p) {
  const double h = ((double)n - 1) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = lo + 1 < n - 1 ? lo + 1 : n - 1;
  return v[lo] + (h - (double)lo) * (v[hi] - v[lo]);
}

static datamunge_status exceedance_times(const double* data, size_t n, double u, size_t** out, size_t* count) {
  *out = NULL;
  *count = 0;
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(data[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "extremal_index: data and threshold must be finite");
  if (!isfinite(u))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "extremal_index: data and threshold must be finite");
  size_t m = 0;
  for (size_t i = 0; i < n; ++i)
    if (data[i] > u) ++m;
  if (!m) return DATAMUNGE_OK;
  size_t* s = datamunge_alloc(m * sizeof *s);
  if (!s) return no_memory();
  for (size_t i = 0; i < n; ++i)
    if (data[i] > u) s[(*count)++] = i;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_extremal_index(const double* data, size_t n, double threshold,
                                                const datamunge_stats_ExtremalIndexOptions* options,
                                                datamunge_stats_ExtremalIndex* out) {
  const datamunge_stats_ExtremalIndexOptions* o = options;
  memset(out, 0, sizeof *out);
  if (o->run_length == 0 || !(o->confidence > 0 && o->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "extremal_index: need run_length >= 1 and confidence in (0, 1)");
  size_t *s = NULL, m = 0;
  DATAMUNGE_TRY(exceedance_times(data, n, threshold, &s, &m));
  if (m < 2) {
    datamunge_free(s);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "extremal_index: need at least 2 exceedances");
  }
  const size_t ng = m - 1;
  datamunge_status st = DATAMUNGE_OK;
  size_t *gaps = s, *starts = NULL, *boot = NULL;
  double* thetas = NULL;
  /* Gaps in place: s[i] - s[i - 1] for i >= 1, written front to back. */
  for (size_t i = 0; i < ng; ++i) gaps[i] = s[i + 1] - s[i];
  datamunge_stats_ExtremalIndex e;
  memset(&e, 0, sizeof e);
  e.threshold = threshold;
  e.observations = n;
  e.exceedances = m;
  if ((st = estimate(gaps, ng, o, &e.all_gaps_short, &e.run_length, &e.clusters, &e.theta)) != DATAMUNGE_OK)
    goto done;
  e.lower = e.upper = NAN;
  if (o->bootstrap == 0 || e.clusters < 2) goto finish;
  {
    /* Clusters as runs of the "times" sequence: cluster 0 holds the placeholder 1 then the gaps
     * up to the first long gap; each long gap starts a cluster whose first time is that gap.
     * The times are lead[c] followed by gaps[starts[c] .. starts[c + 1]). */
    const size_t nc = e.clusters;
    starts = datamunge_alloc((nc + 1) * sizeof *starts);
    size_t* lead = datamunge_alloc(nc * sizeof *lead);
    if (!starts || !lead) {
      datamunge_free(lead);
      st = no_memory();
      goto done;
    }
    size_t c = 0;
    lead[0] = 1;
    starts[0] = 0;
    for (size_t i = 0; i < ng; ++i)
      if (gaps[i] > e.run_length) {
        starts[++c] = i + 1;
        lead[c] = gaps[i];
      }
    starts[nc] = ng;
    /* Cluster c's members after the lead: gaps (starts[c], next long gap) exclusive of the
     * long gap itself, i.e. gaps[starts[c] .. starts[c + 1] - 1) for c < nc - 1. */
    if (o->bootstrap > SIZE_MAX / sizeof(double) / 2) {
      datamunge_free(lead);
      st = no_memory();
      goto done;
    }
    thetas = datamunge_alloc(2 * o->bootstrap * sizeof *thetas);
    if (!thetas) {
      datamunge_free(lead);
      st = no_memory();
      goto done;
    }
    datamunge_random_SplitMix64 engine;
    datamunge_random_SplitMix64_seed(&engine, o->seed);
    datamunge_random_Source rng = datamunge_random_SplitMix64_source(&engine);
    size_t used = 0, boot_capacity = 0;
    for (size_t b = 0; b < o->bootstrap; ++b) {
      size_t len = 0;
      for (size_t k = 0; k < nc; ++k) {
        uint64_t pick = 0, other = 0;
        if ((st = datamunge_random_uniform_u64(&rng, 0, nc - 1, &pick)) != DATAMUNGE_OK) break;
        size_t leading = lead[pick];
        if (k != 0) {
          if ((st = datamunge_random_uniform_u64(&rng, 1, nc - 1, &other)) != DATAMUNGE_OK) break;
          leading = lead[other];
        }
        const size_t from = starts[pick], to = pick + 1 < nc ? starts[pick + 1] - 1 : ng;
        const size_t need = len + (k > 0) + (to - from);
        if (need > boot_capacity) {
          size_t cap = boot_capacity ? boot_capacity : 16;
          while (cap < need) cap = cap > SIZE_MAX / 4 ? need : 2 * cap;
          size_t* grown = cap > SIZE_MAX / sizeof *boot ? NULL : datamunge_realloc(boot, cap * sizeof *boot);
          if (!grown) {
            st = no_memory();
            break;
          }
          boot = grown;
          boot_capacity = cap;
        }
        if (k > 0) boot[len++] = leading;
        for (size_t i = from; i < to; ++i) boot[len++] = gaps[i];
      }
      if (st != DATAMUNGE_OK) break;
      if (!len) continue;
      bool sg = false;
      size_t r = 0, kk = 0;
      if ((st = estimate(boot, len, o, &sg, &r, &kk, &thetas[used])) != DATAMUNGE_OK) break;
      ++used;
    }
    datamunge_free(lead);
    if (st != DATAMUNGE_OK) goto done;
    sort_doubles(thetas, thetas + o->bootstrap, used);
    const double a = (1 - o->confidence) / 2;
    e.lower = quantile7(thetas, used, a);
    e.upper = quantile7(thetas, used, 1 - a);
    e.bootstrap = used;
  }
finish:
  *out = e;
done:
  datamunge_free(s);
  datamunge_free(starts);
  datamunge_free(boot);
  datamunge_free(thetas);
  return st;
}

void datamunge_stats_Declustered_free(datamunge_stats_Declustered* d) {
  if (!d) return;
  datamunge_free(d->exceedance_index);
  datamunge_free(d->cluster);
  datamunge_free(d->cluster_maxima);
  datamunge_free(d->cluster_maximum_index);
  memset(d, 0, sizeof *d);
}

datamunge_status datamunge_stats_decluster(const double* data, size_t n, double threshold, size_t run_length,
                                           datamunge_stats_Declustered* out) {
  memset(out, 0, sizeof *out);
  size_t m = 0;
  DATAMUNGE_TRY(exceedance_times(data, n, threshold, &out->exceedance_index, &m));
  out->exceedance_count = m;
  if (!m) return DATAMUNGE_OK;
  out->cluster = datamunge_alloc(m * sizeof *out->cluster);
  out->cluster_maxima = datamunge_alloc(m * sizeof *out->cluster_maxima);
  out->cluster_maximum_index = datamunge_alloc(m * sizeof *out->cluster_maximum_index);
  if (!out->cluster || !out->cluster_maxima || !out->cluster_maximum_index) {
    datamunge_stats_Declustered_free(out);
    return no_memory();
  }
  for (size_t i = 0; i < m; ++i) {
    const size_t t = out->exceedance_index[i];
    if (i == 0 || t - out->exceedance_index[i - 1] > run_length) {
      out->cluster_maxima[out->cluster_count] = data[t];
      out->cluster_maximum_index[out->cluster_count++] = t;
    } else if (data[t] > out->cluster_maxima[out->cluster_count - 1]) {
      out->cluster_maxima[out->cluster_count - 1] = data[t];
      out->cluster_maximum_index[out->cluster_count - 1] = t;
    }
    out->cluster[i] = out->cluster_count - 1;
  }
  return DATAMUNGE_OK;
}
