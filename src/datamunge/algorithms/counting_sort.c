/** @file counting_sort.c
 *  @brief Shared checked histogram/prefix/reverse-placement kernel (see counting_sort.h). */
#include <datamunge/algorithms/counting_sort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Ordered extrema of @p data, or zero bounds when empty. */
static void counting_bounds(const int64_t* data, size_t n, int64_t* lo, int64_t* hi) {
  *lo = 0;
  *hi = 0;
  if (n == 0) return;
  int64_t mn = data[0], mx = data[0];
  for (size_t i = 1; i < n; ++i) {
    if (data[i] < mn) mn = data[i];
    if (!(data[i] < mx)) mx = data[i];
  }
  *lo = mn;
  *hi = mx;
}

/** @brief Allocates n elements of size sz (non-NULL for n == 0 is not required). */
static void* alloc_n(size_t n, size_t sz) {
  if (n == 0) return NULL;
  if (n > SIZE_MAX / sz) return NULL;
  return datamunge_alloc(n * sz);
}

/** @brief The kernel: validate, histogram, prefix, reverse placement into @p output. */
static datamunge_status counting_kernel(const int64_t* data, size_t n, int64_t lo, int64_t hi, size_t max_buckets,
                                        size_t max_placements, int64_t** output_out,
                                        datamunge_algorithms_CountingSortAnalysis* diagnostic,
                                        datamunge_algorithms_CountingSortPlacement** events, int automatic) {
  if (hi < lo) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "counting_sort: inverted range");
  for (size_t i = 0; i < n; ++i)
    if (data[i] < lo || data[i] > hi) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "counting_sort: key outside range");
  if (diagnostic) {
    diagnostic->min_value = lo;
    diagnostic->max_value = hi;
  }
  if (n == 0) return DATAMUNGE_OK;
  const uint64_t span = (uint64_t)hi - (uint64_t)lo;
  if (span >= (uint64_t)DATAMUNGE_ALGORITHMS_COUNTING_SORT_MAX_RANGE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "counting_sort: hard bucket ceiling exceeded");
  if (span >= (uint64_t)SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "counting_sort: bucket count is not representable");
  const size_t k = (size_t)span + 1;
  if (max_buckets && k > max_buckets) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "counting_sort: bucket budget exceeded");
  if (events && max_placements && n > max_placements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "counting_sort: complete placement budget exceeded");
  size_t* counts = alloc_n(k, sizeof(size_t));
  size_t* cursor = alloc_n(k, sizeof(size_t));
  int64_t* output = alloc_n(n, sizeof(int64_t));
  if (!counts || !cursor || !output) goto nomem;
  memset(counts, 0, k * sizeof(size_t));
  if (diagnostic) {
    diagnostic->original_indices = alloc_n(n, sizeof(size_t));
    diagnostic->counts = alloc_n(k, sizeof(size_t));
    diagnostic->starts = alloc_n(k, sizeof(size_t));
    diagnostic->ends = alloc_n(k, sizeof(size_t));
    if (!diagnostic->original_indices || !diagnostic->counts || !diagnostic->starts || !diagnostic->ends) goto nomem;
  }
  if (events) {
    *events = alloc_n(n, sizeof(datamunge_algorithms_CountingSortPlacement));
    if (!*events) goto nomem;
  }
  for (size_t i = 0; i < n; ++i) ++counts[(size_t)((uint64_t)data[i] - (uint64_t)lo)];
  size_t running = 0;
  for (size_t b = 0; b < k; ++b) {
    running += counts[b];
    cursor[b] = running;
  }
  if (diagnostic) {
    diagnostic->buckets = k;
    memcpy(diagnostic->counts, counts, k * sizeof(size_t));
    memcpy(diagnostic->ends, cursor, k * sizeof(size_t));
    for (size_t b = 0; b < k; ++b) diagnostic->starts[b] = cursor[b] - counts[b];
    diagnostic->work.range_items = automatic ? n : 0;
    diagnostic->work.count_increments = n;
    diagnostic->work.prefix_steps = k;
    diagnostic->work.placements = n;
  }
  size_t e = 0;
  for (size_t i = n; i-- > 0;) {
    const size_t b = (size_t)((uint64_t)data[i] - (uint64_t)lo);
    const size_t before = cursor[b];
    const size_t j = --cursor[b];
    output[j] = data[i];
    if (diagnostic) diagnostic->original_indices[j] = i;
    if (events) {
      datamunge_algorithms_CountingSortPlacement p = {i, data[i], b, before, j};
      (*events)[e++] = p;
    }
  }
  datamunge_free(counts);
  datamunge_free(cursor);
  *output_out = output;
  return DATAMUNGE_OK;
nomem:
  datamunge_free(counts);
  datamunge_free(cursor);
  datamunge_free(output);
  return DATAMUNGE_NO_MEMORY;
}

/** @brief Sorts in place through a temporary output. */
static datamunge_status sort_in_place(int64_t* data, size_t n, int64_t lo, int64_t hi, int automatic) {
  int64_t* output = NULL;
  datamunge_status s = counting_kernel(data, n, lo, hi, 0, 0, &output, NULL, NULL, automatic);
  if (s == DATAMUNGE_OK && n > 0) memcpy(data, output, n * sizeof(int64_t));
  datamunge_free(output);
  return s;
}

datamunge_status datamunge_algorithms_counting_sort(int64_t* data, size_t n) {
  int64_t lo, hi;
  counting_bounds(data, n, &lo, &hi);
  return sort_in_place(data, n, lo, hi, 1);
}

datamunge_status datamunge_algorithms_counting_sort_range(int64_t* data, size_t n, int64_t min_value,
                                                          int64_t max_value) {
  return sort_in_place(data, n, min_value, max_value, 0);
}

/** @brief Runs the kernel into @p out with optional events. */
static datamunge_status analyze(const int64_t* data, size_t n, int64_t lo, int64_t hi, size_t max_buckets,
                                size_t max_placements, datamunge_algorithms_CountingSortAnalysis* out,
                                datamunge_algorithms_CountingSortPlacement** events, int automatic) {
  memset(out, 0, sizeof *out);
  datamunge_status s = counting_kernel(data, n, lo, hi, max_buckets, max_placements, &out->output, out, events, automatic);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_CountingSortAnalysis_free(out);
    return s;
  }
  out->size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_counting_sort_analyze(const int64_t* data, size_t n, size_t max_buckets,
                                                            datamunge_algorithms_CountingSortAnalysis* out) {
  int64_t lo, hi;
  counting_bounds(data, n, &lo, &hi);
  return analyze(data, n, lo, hi, max_buckets, 0, out, NULL, 1);
}

datamunge_status datamunge_algorithms_counting_sort_analyze_range(const int64_t* data, size_t n, int64_t min_value,
                                                                  int64_t max_value, size_t max_buckets,
                                                                  datamunge_algorithms_CountingSortAnalysis* out) {
  return analyze(data, n, min_value, max_value, max_buckets, 0, out, NULL, 0);
}

datamunge_status datamunge_algorithms_counting_sort_trace(const int64_t* data, size_t n, int64_t min_value,
                                                          int64_t max_value, size_t max_buckets, size_t max_placements,
                                                          datamunge_algorithms_CountingSortTrace* out) {
  out->placements = NULL;
  datamunge_status s = analyze(data, n, min_value, max_value, max_buckets, max_placements, &out->analysis,
                               &out->placements, 0);
  if (s != DATAMUNGE_OK) {
    datamunge_free(out->placements);
    out->placements = NULL;
  }
  return s;
}

void datamunge_algorithms_CountingSortAnalysis_free(datamunge_algorithms_CountingSortAnalysis* analysis) {
  if (!analysis) return;
  datamunge_free(analysis->output);
  datamunge_free(analysis->original_indices);
  datamunge_free(analysis->counts);
  datamunge_free(analysis->starts);
  datamunge_free(analysis->ends);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_CountingSortTrace_free(datamunge_algorithms_CountingSortTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_CountingSortAnalysis_free(&trace->analysis);
  datamunge_free(trace->placements);
  trace->placements = NULL;
}
