/** @file nelson_aalen.c
 *  @brief Risk-set counting with delayed entry and the cumulative hazard recursion. */

#include <datamunge/stats/nelson_aalen.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <stdbool.h>
#include <string.h>

/** @brief An exit time with its event flag. */
typedef struct Exit {
  double time; /**< Exit time. */
  bool event;  /**< Event flag. */
} Exit;

/** @brief Lexicographic (time, event) order with censorings first. */
static int exit_less(const Exit* a, const Exit* b) {
  if (a->time < b->time) return 1;
  if (b->time < a->time) return 0;
  return a->event < b->event;
}

/** @brief Bottom-up stable merge sort of exits (tmp holds n entries). */
static void sort_exits(Exit* v, Exit* tmp, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = exit_less(&v[b], &v[a]) ? v[b++] : v[a++];
      while (a < mid) tmp[k++] = v[a++];
      while (b < hi) tmp[k++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Bottom-up stable merge sort of doubles (tmp holds n entries). */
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

datamunge_stats_NelsonAalenOptions datamunge_stats_NelsonAalenOptions_init(void) {
  datamunge_stats_NelsonAalenOptions o;
  o.ties = DATAMUNGE_STATS_HAZARD_TIES_NELSON_AALEN;
  o.interval = DATAMUNGE_STATS_HAZARD_INTERVAL_LOG;
  o.confidence = 0.95;
  o.entry = NULL;
  o.n_entry = 0;
  return o;
}

datamunge_status datamunge_stats_nelson_aalen(const datamunge_stats_SurvivalObservation* observations, size_t n,
                                             const datamunge_stats_NelsonAalenOptions* options,
                                             datamunge_stats_NelsonAalenPoint* points, size_t* n_points) {
  const datamunge_stats_NelsonAalenOptions defaults = datamunge_stats_NelsonAalenOptions_init();
  const datamunge_stats_NelsonAalenOptions* o = options ? options : &defaults;
  const size_t n_entries = o->n_entry;
  Exit *exits, *exit_tmp;
  double *entries, *entry_tmp;
  double z, h = 0, var = 0;
  size_t i, count = 0;
  datamunge_status st;
  *n_points = 0;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nelson_aalen: no observations");
  if (!(o->confidence > 0 && o->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nelson_aalen: confidence must be in (0, 1)");
  if (n_entries != 0 && n_entries != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nelson_aalen: need one entry time per observation");
  for (i = 0; i < n; ++i) {
    const double t = observations[i].time;
    if (!isfinite(t) || t < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nelson_aalen: times must be finite and nonnegative");
    if (n_entries != 0 && (!isfinite(o->entry[i]) || !(o->entry[i] < t)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nelson_aalen: entry times must be finite and below exit times");
  }
  /* Sorted exits (with event flags) and entries; at risk at t = #{exit >= t} - #{entry >= t}. */
  exits = (Exit*)datamunge_alloc(2 * n * sizeof *exits);
  entries = (double*)datamunge_alloc((n_entries ? 2 * n_entries : 1) * sizeof *entries);
  if (!exits || !entries) {
    datamunge_free(exits);
    datamunge_free(entries);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "nelson_aalen: out of memory");
  }
  exit_tmp = exits + n;
  entry_tmp = entries + n_entries;
  for (i = 0; i < n; ++i) {
    exits[i].time = observations[i].time;
    exits[i].event = observations[i].event;
  }
  if (n_entries) memcpy(entries, o->entry, n_entries * sizeof *entries);
  sort_exits(exits, exit_tmp, n);
  sort_doubles(entries, entry_tmp, n_entries);
  st = datamunge_random_normal_quantile(.5 + o->confidence / 2, 0.0, 1.0, &z);
  if (st != DATAMUNGE_OK) {
    datamunge_free(exits);
    datamunge_free(entries);
    return st;
  }
  for (i = 0; i < n;) {
    datamunge_stats_NelsonAalenPoint p;
    size_t lo = 0, hi = n_entries;
    double r, d;
    memset(&p, 0, sizeof p);
    p.time = exits[i].time;
    while (lo < hi) { /* lower_bound(entries, p.time) */
      const size_t mid = lo + (hi - lo) / 2;
      if (entries[mid] < p.time) lo = mid + 1;
      else hi = mid;
    }
    p.at_risk = (n - i) - (n_entries - lo);
    for (; i < n && exits[i].time == p.time; ++i) {
      if (exits[i].event) p.events++;
      else p.censored++;
    }
    r = (double)p.at_risk;
    d = (double)p.events;
    if (p.events > 0) {
      if (o->ties == DATAMUNGE_STATS_HAZARD_TIES_NELSON_AALEN) {
        p.increment = d / r;
        var += d / (r * r);
      } else {
        size_t j;
        for (j = 0; j < p.events; ++j) {
          const double m = r - (double)j;
          p.increment += 1 / m;
          var += 1 / (m * m);
        }
      }
    }
    h += p.increment;
    p.cumulative_hazard = h;
    p.standard_error = sqrt(var);
    p.survival = exp(-h);
    if (h > 0 && o->interval == DATAMUNGE_STATS_HAZARD_INTERVAL_LOG) {
      const double f = exp(z * p.standard_error / h);
      p.lower = h / f;
      p.upper = h * f;
    } else {
      const double lower = h - z * p.standard_error;
      p.lower = 0.0 < lower ? lower : 0.0;
      p.upper = h + z * p.standard_error;
    }
    points[count++] = p;
  }
  datamunge_free(exits);
  datamunge_free(entries);
  *n_points = count;
  return DATAMUNGE_OK;
}
