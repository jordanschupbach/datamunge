/** @file jackknife.c
 *  @brief Delete-1 and delete-d jackknife (see jackknife.h).
 */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/jackknife.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../base/platform/int128.h"

/* libstdc++ vector max_size() for 8-byte elements and for vector elements (24 bytes). */
#define MAX_SIZE_8 ((size_t)PTRDIFF_MAX / 8)
#define MAX_SIZE_24 ((size_t)PTRDIFF_MAX / 24)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "jackknife: out of memory"); }

static datamunge_status check_finite(long double x, long double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "jackknife summary arithmetic");
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status narrow(long double x, double* out) {
  long double unused = 0;
  DATAMUNGE_TRY(check_finite(x, &unused));
  if (fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "jackknife summary range");
  *out = (double)x;
  return DATAMUNGE_OK;
}

static datamunge_status validate(const double* x, size_t n, datamunge_stats_SampleStatistic statistic,
                                 datamunge_stats_JackknifeLimits limits) {
  if (limits.max_elements && n > limits.max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife complete input cap");
  if (n < 2 || !statistic) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife sample/callback");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife finite observations required");
  return DATAMUNGE_OK;
}

static datamunge_status evaluate(const double* x, size_t n, datamunge_stats_SampleStatistic statistic, void* user,
                                 double* out) {
  double value = 0;
  DATAMUNGE_TRY(statistic(x, n, &value, user));
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "jackknife finite statistic required");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t count, size_t width, datamunge_stats_JackknifeLimits limits) {
  if (width && count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife retained count overflow");
  if (limits.max_retained_values && count * width > limits.max_retained_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife complete retained cap");
  return DATAMUNGE_OK;
}

/* floor((hi * 2^64 + lo) / den) when hi < den. */
static uint64_t div128(uint64_t hi, uint64_t lo, uint64_t den) {
#if defined(DATAMUNGE_HAVE_U128)
  return (uint64_t)((((datamunge_u128)hi << 64) | lo) / den);
#else
  uint64_t q = 0, rem = hi;
  for (int bit = 63; bit >= 0; --bit) {
    const uint64_t carry = rem >> 63;
    rem = (rem << 1) | ((lo >> bit) & 1u);
    q <<= 1;
    if (carry || rem >= den) {
      rem -= den;
      q |= 1u;
    }
  }
  return q;
#endif
}

/* C(n, d) when it is at most ceiling (returns true), else false. */
static bool combinations(size_t n, size_t d, size_t ceiling, size_t* out) {
  if (n - d < d) d = n - d;
  uint64_t c = 1;
  for (size_t i = 0; i < d; ++i) {
    uint64_t lo = 0;
    const uint64_t hi = datamunge_mul64(c, (uint64_t)(n - i), &lo);
    if (hi >= (uint64_t)(i + 1)) return false; /* quotient >= 2^64 > ceiling */
    c = div128(hi, lo, (uint64_t)(i + 1));
    if (c > ceiling) return false;
  }
  *out = (size_t)c;
  return true;
}

void datamunge_stats_JackknifeResult_free(datamunge_stats_JackknifeResult* r) {
  if (!r) return;
  datamunge_free(r->leave_one_out);
  datamunge_free(r->pseudo_values);
  memset(r, 0, sizeof *r);
}

void datamunge_stats_DeleteDJackknifeTrace_free(datamunge_stats_DeleteDJackknifeTrace* t) {
  if (!t) return;
  datamunge_free(t->deletion_sets);
  datamunge_free(t->replicates);
  memset(t, 0, sizeof *t);
}

static datamunge_status delete_one(const double* x, size_t n, datamunge_stats_SampleStatistic statistic, void* user,
                                   datamunge_stats_JackknifeLimits limits, datamunge_stats_JackknifeResult* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(x, n, statistic, limits));
  DATAMUNGE_TRY(admit(n, 2, limits));
  if (n > MAX_SIZE_8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife output size");
  out->leave_one_out = datamunge_calloc(n, sizeof(double));
  out->pseudo_values = datamunge_calloc(n, sizeof(double));
  double* kept = datamunge_alloc((n - 1) * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!out->leave_one_out || !out->pseudo_values || !kept) {
    st = no_memory();
    goto done;
  }
  out->n = n;
  if ((st = evaluate(x, n, statistic, user, &out->estimate)) != DATAMUNGE_OK) goto done;
  long double mean_delta = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t k = 0;
    for (size_t j = 0; j < n; ++j)
      if (j != i) kept[k++] = x[j];
    double value = 0;
    if ((st = evaluate(kept, n - 1, statistic, user, &value)) != DATAMUNGE_OK) goto done;
    out->leave_one_out[i] = value;
    const long double delta = (long double)value - out->estimate;
    if ((st = check_finite(mean_delta + (delta - mean_delta) / (long double)(i + 1), &mean_delta)) != DATAMUNGE_OK)
      goto done;
  }
  if ((st = narrow((long double)(n - 1) * mean_delta, &out->bias)) != DATAMUNGE_OK ||
      (st = narrow((long double)out->estimate - (long double)(n - 1) * mean_delta, &out->bias_corrected)) !=
          DATAMUNGE_OK)
    goto done;
  long double spread = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double delta = (long double)out->leave_one_out[i] - out->estimate;
    if ((st = check_finite(hypotl(spread, delta - mean_delta), &spread)) != DATAMUNGE_OK ||
        (st = narrow((long double)out->estimate - (long double)(n - 1) * delta, &out->pseudo_values[i])) !=
            DATAMUNGE_OK)
      goto done;
  }
  st = narrow(spread * sqrtl((long double)(n - 1) / (long double)n), &out->standard_error);
done:
  datamunge_free(kept);
  if (st != DATAMUNGE_OK) datamunge_stats_JackknifeResult_free(out);
  return st;
}

datamunge_status datamunge_stats_jackknife(const double* sample, size_t n, datamunge_stats_SampleStatistic statistic,
                                           void* userdata, datamunge_stats_JackknifeResult* out) {
  const datamunge_stats_JackknifeLimits none = {0, 0};
  return delete_one(sample, n, statistic, userdata, none, out);
}

datamunge_status datamunge_stats_jackknife_checked(const double* sample, size_t n,
                                                   datamunge_stats_SampleStatistic statistic, void* userdata,
                                                   datamunge_stats_JackknifeLimits limits,
                                                   datamunge_stats_JackknifeResult* out) {
  return delete_one(sample, n, statistic, userdata, limits, out);
}

/* Ascending merge sort of n distinct indices. */
static void sort_indices(size_t* v, size_t* scratch, size_t n) {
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

static datamunge_status delete_d(const double* x, size_t n, datamunge_stats_SampleStatistic statistic, void* user,
                                 datamunge_stats_DeleteDJackknifeOptions options,
                                 datamunge_stats_JackknifeLimits limits, bool capture,
                                 datamunge_stats_DeleteDJackknifeTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(x, n, statistic, limits));
  const size_t d = options.d;
  if (d == 0 || d >= n || options.max_subsets == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife delete-d controls");
  size_t count = options.max_subsets;
  const bool exact = combinations(n, d, options.max_subsets, &count);
  if (!exact) count = options.max_subsets;
  if (count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife callback count");
  out->result.d = d;
  out->result.complete = exact;
  if (capture) {
    DATAMUNGE_TRY(admit(count, d + 1, limits));
    if (count > MAX_SIZE_8 || count > MAX_SIZE_24)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife trace containers");
    if (count > SIZE_MAX / sizeof(size_t) / d) return no_memory();
    out->replicates = datamunge_alloc(count * sizeof(double));
    out->deletion_sets = datamunge_alloc(count * d * sizeof(size_t));
    if (!out->replicates || !out->deletion_sets) {
      datamunge_stats_DeleteDJackknifeTrace_free(out);
      return no_memory();
    }
  }
  datamunge_status st = DATAMUNGE_OK;
  size_t* deletion = datamunge_alloc(2 * d * sizeof(size_t));
  size_t* indices = exact ? NULL : datamunge_alloc(n * sizeof(size_t));
  double* kept = datamunge_alloc((n - d) * sizeof(double));
  if (!deletion || (!exact && !indices) || !kept) {
    st = no_memory();
    goto done;
  }
  if (exact)
    for (size_t i = 0; i < d; ++i) deletion[i] = i;
  else
    for (size_t i = 0; i < n; ++i) indices[i] = i;
  if ((st = evaluate(x, n, statistic, user, &out->result.estimate)) != DATAMUNGE_OK) goto done;
  out->evaluations = 1;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, options.seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  long double mean = 0, m2 = 0;
  for (size_t draw = 0; draw < count; ++draw) {
    if (!exact) {
      for (size_t i = 0; i < d; ++i) {
        uint64_t pick = 0;
        if ((st = datamunge_random_uniform_u64(&rng, i, n - 1, &pick)) != DATAMUNGE_OK) goto done;
        const size_t t = indices[i];
        indices[i] = indices[pick];
        indices[pick] = t;
      }
      memcpy(deletion, indices, d * sizeof(size_t));
      sort_indices(deletion, deletion + d, d);
    }
    size_t k = 0, j = 0;
    for (size_t i = 0; i < n; ++i) {
      if (j < d && deletion[j] == i) {
        ++j;
        continue;
      }
      kept[k++] = x[i];
    }
    double value = 0;
    if ((st = evaluate(kept, k, statistic, user, &value)) != DATAMUNGE_OK) goto done;
    ++out->evaluations;
    const long double delta = (long double)value - mean;
    if ((st = check_finite(mean + delta / (long double)(draw + 1), &mean)) != DATAMUNGE_OK ||
        (st = check_finite(m2 + delta * ((long double)value - mean), &m2)) != DATAMUNGE_OK)
      goto done;
    if (capture) {
      memcpy(out->deletion_sets + out->replicate_count * d, deletion, d * sizeof(size_t));
      out->replicates[out->replicate_count++] = value;
    }
    if (exact && draw + 1 < count) {
      size_t i = d;
      while (i > 0 && deletion[i - 1] == n - d + i - 1) --i;
      if (i == 0) {
        st = datamunge_error(DATAMUNGE_LOGIC_ERROR, "jackknife exact enumeration invariant");
        goto done;
      }
      ++deletion[i - 1];
      for (size_t q = i; q < d; ++q) deletion[q] = deletion[q - 1] + 1;
    }
  }
  out->result.num_subsets = count;
  if ((st = narrow(mean, &out->mean_replicate)) != DATAMUNGE_OK) goto done;
  {
    const long double v = m2 / (long double)count;
    if ((st = check_finite(0.L < v ? v : 0.L, &out->replicate_population_variance)) != DATAMUNGE_OK) goto done;
  }
  long double scaled = 0;
  if ((st = check_finite(((long double)(n - d) / (long double)d) * out->replicate_population_variance, &scaled)) !=
      DATAMUNGE_OK)
    goto done;
  st = narrow(sqrtl(scaled), &out->result.standard_error);
done:
  datamunge_free(deletion);
  datamunge_free(indices);
  datamunge_free(kept);
  if (st != DATAMUNGE_OK) datamunge_stats_DeleteDJackknifeTrace_free(out);
  return st;
}

datamunge_status datamunge_stats_jackknife_delete_d(const double* sample, size_t n,
                                                    datamunge_stats_SampleStatistic statistic, void* userdata,
                                                    datamunge_stats_DeleteDJackknifeOptions options,
                                                    datamunge_stats_DeleteDJackknifeResult* out) {
  const datamunge_stats_JackknifeLimits none = {0, 0};
  datamunge_stats_DeleteDJackknifeTrace t;
  DATAMUNGE_TRY(delete_d(sample, n, statistic, userdata, options, none, false, &t));
  *out = t.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_jackknife_delete_d_trace(const double* sample, size_t n,
                                                          datamunge_stats_SampleStatistic statistic, void* userdata,
                                                          datamunge_stats_DeleteDJackknifeOptions options,
                                                          datamunge_stats_JackknifeLimits limits,
                                                          datamunge_stats_DeleteDJackknifeTrace* out) {
  return delete_d(sample, n, statistic, userdata, options, limits, true, out);
}
