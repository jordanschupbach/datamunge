/** @file clock_synchronization.c
 *  @brief Berkeley averaging (plain and fault-tolerant), the quartz drift law, and a Berkeley
 *         network simulator.
 */
#include <datamunge/algorithms/clock_synchronization.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_BerkeleyNetworkOptions datamunge_algorithms_berkeley_network_options_default(void) {
  datamunge_algorithms_BerkeleyNetworkOptions o;
  o.round_interval = 3600.0;
  o.min_delay = 0.002;
  o.max_delay = 0.050;
  o.window = 1.0;
  o.master = 0;
  o.synchronize = true;
  o.seed = 1;
  return o;
}

void datamunge_algorithms_BerkeleyNetworkTrace_free(datamunge_algorithms_BerkeleyNetworkTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->time_days);
  datamunge_free(trace->before);
  datamunge_free(trace->after);
  datamunge_free(trace->skew_before);
  datamunge_free(trace->skew_after);
  datamunge_free(trace->rejected);
  datamunge_free(trace->included);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_berkeley_sync(const double* clocks, size_t n, double outlier_margin,
                                                    size_t master, double* synchronized_time, double* adjustments,
                                                    int* included) {
  *synchronized_time = 0.0;
  if (n == 0) return DATAMUNGE_OK;
  if (outlier_margin > 0.0 && master >= n)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "berkeley_sync: master out of range");
  double sum = 0.0;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) included[i] = 0;
  for (size_t i = 0; i < n; ++i) {
    if (outlier_margin > 0.0 && fabs(clocks[i] - clocks[master]) > outlier_margin) continue;
    sum += clocks[i];
    included[i] = 1;
    ++count;
  }
  *synchronized_time = count > 0 ? sum / (double)count : clocks[master];
  for (size_t i = 0; i < n; ++i) adjustments[i] = *synchronized_time - clocks[i];
  return DATAMUNGE_OK;
}

/** @brief Stable merge sort of indices by @p key value (ascending, `<`).
 *  @param idx Indices to sort.
 *  @param tmp Scratch of the same size.
 *  @param n Count.
 *  @param key Sort keys. */
static void sort_indices_by_value(size_t* idx, size_t* tmp, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n;
      size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

datamunge_status datamunge_algorithms_berkeley_sync_window(const double* readings, size_t n, double window,
                                                           double* synchronized_time, double* adjustments,
                                                           int* included) {
  *synchronized_time = 0.0;
  if (n == 0) return DATAMUNGE_OK;
  size_t* order = (size_t*)datamunge_calloc(2 * n, sizeof(size_t));
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "berkeley_sync_window: out of memory");
  for (size_t i = 0; i < n; ++i) order[i] = i;
  sort_indices_by_value(order, order + n, n, readings);
  /* Slide a window over the sorted readings: the largest group that fits, smallest spread on ties. */
  size_t best_lo = 0, best_hi = n; /* [lo, hi) in sorted order */
  if (window > 0.0) {
    size_t best_count = 0;
    double best_spread = INFINITY;
    for (size_t lo = 0, hi = 0; lo < n; ++lo) {
      hi = hi < lo + 1 ? lo + 1 : hi;
      while (hi < n && readings[order[hi]] - readings[order[lo]] <= window) ++hi;
      const size_t count = hi - lo;
      const double spread = readings[order[hi - 1]] - readings[order[lo]];
      if (count > best_count || (count == best_count && spread < best_spread)) {
        best_count = count;
        best_spread = spread;
        best_lo = lo;
        best_hi = hi;
      }
    }
  }
  for (size_t i = 0; i < n; ++i) included[i] = 0;
  double sum = 0.0;
  for (size_t k = best_lo; k < best_hi; ++k) {
    included[order[k]] = 1;
    sum += readings[order[k]];
  }
  datamunge_free(order);
  *synchronized_time = sum / (double)(best_hi - best_lo);
  for (size_t i = 0; i < n; ++i) adjustments[i] = *synchronized_time - readings[i];
  return DATAMUNGE_OK;
}

double datamunge_algorithms_crystal_drift_ppm(double temperature_c, double turnover_c, double coefficient) {
  const double d = temperature_c - turnover_c;
  return -coefficient * d * d;
}

/** @brief Spread (max - min) of the included entries of @p v (-inf - inf = -inf when none).
 *  @param v Values.
 *  @param included Flags.
 *  @param n Count.
 *  @return The spread. */
static double included_spread(const double* v, const int* included, size_t n) {
  double lo = INFINITY, hi = -lo;
  for (size_t i = 0; i < n; ++i)
    if (included[i]) {
      lo = v[i] < lo ? v[i] : lo;
      hi = hi < v[i] ? v[i] : hi;
    }
  return hi - lo;
}

/** @brief Records a memory failure.
 *  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "simulate_berkeley_network: out of memory");
}

datamunge_status datamunge_algorithms_simulate_berkeley_network(const double* const* drift_ppm, const size_t* lengths,
                                                                size_t nodes,
                                                                const datamunge_algorithms_BerkeleyNetworkOptions* o,
                                                                datamunge_algorithms_BerkeleyNetworkTrace* out) {
  memset(out, 0, sizeof *out);
  const size_t n = nodes;
  if (n == 0 || lengths[0] == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_berkeley_network: no clocks or no days");
  const size_t days = lengths[0];
  for (size_t i = 0; i < n; ++i)
    if (lengths[i] != days)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_berkeley_network: ragged drift table");
  if (o->master >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_berkeley_network: master out of range");
  if (!(o->round_interval > 0.0) || o->min_delay < 0.0 || o->max_delay < o->min_delay)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_berkeley_network: bad interval or delays");

  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, o->seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  const size_t rounds = (size_t)floor((double)days * 86400.0 / o->round_interval);
  if (rounds != 0 && rounds > SIZE_MAX / sizeof(double) / n) return no_memory();

  datamunge_algorithms_BerkeleyNetworkTrace t;
  memset(&t, 0, sizeof t);
  t.nodes = n;
  t.rounds = rounds;
  t.time_days = (double*)datamunge_calloc(rounds, sizeof(double));
  t.before = (double*)datamunge_calloc(rounds * n, sizeof(double));
  t.after = (double*)datamunge_calloc(rounds * n, sizeof(double));
  t.skew_before = (double*)datamunge_calloc(rounds, sizeof(double));
  t.skew_after = (double*)datamunge_calloc(rounds, sizeof(double));
  t.rejected = (size_t*)datamunge_calloc(rounds, sizeof(size_t));
  t.included = (int*)datamunge_calloc(rounds * n, sizeof(int));
  double* offset = (double*)datamunge_calloc(4 * n, sizeof(double));
  int* included = (int*)datamunge_calloc(n, sizeof(int));
  int* round_included = (int*)datamunge_calloc(n, sizeof(int));
  datamunge_status status = DATAMUNGE_OK;
  if (!t.time_days || !t.before || !t.after || !t.skew_before || !t.skew_after || !t.rejected || !t.included ||
      !offset || !included || !round_included) {
    status = no_memory();
    goto done;
  }
  {
    double* estimate = offset + n;
    double* adjustments = offset + 2 * n;
    double* before_now = offset + 3 * n;
    for (size_t k = 1; k <= rounds; ++k) {
      const double now = (double)k * o->round_interval;
      const size_t day_raw = (size_t)((now - 0.5 * o->round_interval) / 86400.0);
      const size_t day = day_raw < days - 1 ? day_raw : days - 1;
      for (size_t i = 0; i < n; ++i) offset[i] += drift_ppm[i][day] * 1e-6 * o->round_interval;
      t.time_days[k - 1] = now / 86400.0;
      for (size_t i = 0; i < n; ++i) t.before[i * rounds + (k - 1)] = offset[i];

      for (size_t i = 0; i < n; ++i) included[i] = 1;
      if (o->synchronize) {
        /* The master reads each clock relative to its own; the estimate is off by (a - b) / 2. */
        for (size_t i = 0; i < n; ++i) {
          double ua = 0.0, ub = 0.0;
          status = datamunge_random_uniform01(&rng, &ua);
          if (status == DATAMUNGE_OK) status = datamunge_random_uniform01(&rng, &ub);
          if (status != DATAMUNGE_OK) goto done;
          const double a = o->min_delay + (o->max_delay - o->min_delay) * ua;
          const double b = o->min_delay + (o->max_delay - o->min_delay) * ub;
          estimate[i] = i == o->master ? 0.0 : offset[i] - offset[o->master] + (a - b) / 2.0;
        }
        double average = 0.0;
        status = datamunge_algorithms_berkeley_sync_window(estimate, n, o->window, &average, adjustments,
                                                           round_included);
        if (status != DATAMUNGE_OK) goto done;
        for (size_t i = 0; i < n; ++i) included[i] = round_included[i];
        for (size_t i = 0; i < n; ++i) offset[i] += adjustments[i];
      }
      for (size_t i = 0; i < n; ++i) before_now[i] = t.before[i * rounds + (k - 1)];
      t.skew_before[k - 1] = included_spread(before_now, included, n);
      t.skew_after[k - 1] = included_spread(offset, included, n);
      size_t ones = 0;
      for (size_t i = 0; i < n; ++i) ones += included[i] == 1;
      t.rejected[k - 1] = n - ones;
      for (size_t i = 0; i < n; ++i) {
        t.after[i * rounds + (k - 1)] = offset[i];
        t.included[i * rounds + (k - 1)] = included[i];
      }
    }
  }
done:
  datamunge_free(offset);
  datamunge_free(included);
  datamunge_free(round_included);
  if (status != DATAMUNGE_OK) {
    datamunge_algorithms_BerkeleyNetworkTrace_free(&t);
    return status;
  }
  *out = t;
  return DATAMUNGE_OK;
}
