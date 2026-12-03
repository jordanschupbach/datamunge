/** @file cycle_sort.c
 *  @brief Shared rank-scan cycle-sort kernel with checked counters and placement capture (see cycle_sort.h). */
#include <datamunge/algorithms/cycle_sort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Adds to a counter without wrapping. */
static datamunge_status cs_add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cycle_sort: work count overflow");
  *count += amount;
  return DATAMUNGE_OK;
}

/** @brief One rank search result. */
typedef struct cs_target {
  size_t rank, position, comparisons, equalities, skips;
} cs_target;

/** @brief Rank of @p item in the suffix after @p start, skipping correctly placed equal values. */
static datamunge_status cs_find(const int* a, size_t n, size_t start, int item, bool initial,
                                datamunge_algorithms_CycleSortWork* work, cs_target* t) {
  memset(t, 0, sizeof *t);
  t->rank = start;
  for (size_t i = start + 1; i < n; ++i) {
    ++t->comparisons;
    if (a[i] < item) ++t->rank;
  }
  t->position = t->rank;
  if (!(initial && t->rank == start)) {
    for (;;) {
      ++t->equalities;
      if (a[t->position] != item) break;
      ++t->position;
      ++t->skips;
    }
  }
  if (work) {
    DATAMUNGE_TRY(cs_add(&work->rank_scans, 1));
    DATAMUNGE_TRY(cs_add(&work->rank_comparisons, t->comparisons));
    DATAMUNGE_TRY(cs_add(&work->equality_comparisons, t->equalities));
    DATAMUNGE_TRY(cs_add(&work->duplicate_skips, t->skips));
  }
  return DATAMUNGE_OK;
}

/** @brief One sorting run, optionally counting and tracing. */
static datamunge_status cs_run(int* a, size_t n, datamunge_algorithms_CycleSortWork* work,
                               datamunge_algorithms_CycleSortTrace* trace) {
  if (n < 2) return DATAMUNGE_OK;
  for (size_t start = 0; start < n - 1; ++start) {
    if (work) DATAMUNGE_TRY(cs_add(&work->outer_starts, 1));
    int item = a[start];
    size_t origin = trace ? trace->original_indices[start] : 0;
    cs_target t;
    DATAMUNGE_TRY(cs_find(a, n, start, item, true, work, &t));
    if (t.rank == start) continue;
    if (work) DATAMUNGE_TRY(cs_add(&work->cycle_count, 1));
    for (;;) {
      const size_t pos = t.position;
      if (trace) {
        const datamunge_algorithms_CycleSortPlacement p = {start, t.rank, pos, item, a[pos], origin,
                                                           trace->original_indices[pos], t.skips, t.comparisons,
                                                           pos == start};
        trace->placements[trace->placement_count++] = p;
        const size_t o = trace->original_indices[pos];
        trace->original_indices[pos] = origin;
        origin = o;
      }
      if (work) DATAMUNGE_TRY(cs_add(&work->array_writes, 1));
      const int held = a[pos];
      a[pos] = item;
      item = held;
      if (pos == start) break;
      DATAMUNGE_TRY(cs_find(a, n, start, item, false, work, &t));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cycle_sort(int* values, size_t n, datamunge_algorithms_CycleSortWork* work) {
  if (work) memset(work, 0, sizeof *work);
  return cs_run(values, n, work, NULL);
}

datamunge_status datamunge_algorithms_cycle_sort_trace(const int* values, size_t n, size_t max_elements,
                                                       datamunge_algorithms_CycleSortTrace* out) {
  memset(out, 0, sizeof *out);
  if (max_elements && n > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cycle_sort: complete trace element cap exceeded");
  const size_t m = n ? n : 1;
  if (m > SIZE_MAX / sizeof *out->placements) return DATAMUNGE_NO_MEMORY;
  out->input = datamunge_alloc(m * sizeof(int));
  out->output = datamunge_alloc(m * sizeof(int));
  out->original_indices = datamunge_alloc(m * sizeof(size_t));
  out->placements = datamunge_alloc(m * sizeof *out->placements);
  if (!out->input || !out->output || !out->original_indices || !out->placements) {
    datamunge_algorithms_CycleSortTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  out->size = n;
  if (n) {
    memcpy(out->input, values, n * sizeof(int));
    memcpy(out->output, values, n * sizeof(int));
  }
  for (size_t i = 0; i < n; ++i) out->original_indices[i] = i;
  datamunge_status s = cs_run(out->output, n, &out->work, out);
  if (s != DATAMUNGE_OK) datamunge_algorithms_CycleSortTrace_free(out);
  return s;
}

void datamunge_algorithms_CycleSortTrace_free(datamunge_algorithms_CycleSortTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->input);
  datamunge_free(trace->output);
  datamunge_free(trace->original_indices);
  datamunge_free(trace->placements);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_cycle_sort_write_lower_bound(const int* values, size_t n, size_t* out) {
  *out = 0;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / (2 * sizeof(int))) return DATAMUNGE_NO_MEMORY;
  int* sorted = datamunge_alloc(2 * n * sizeof(int));
  if (!sorted) return DATAMUNGE_NO_MEMORY;
  int* tmp = sorted + n;
  memcpy(sorted, values, n * sizeof(int));
  /* bottom-up merge sort (the sorted sequence of values is unique) */
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = sorted[j] < sorted[i] ? sorted[j++] : sorted[i++];
      while (i < mid) tmp[k++] = sorted[i++];
      while (j < hi) tmp[k++] = sorted[j++];
    }
    memcpy(sorted, tmp, n * sizeof(int));
  }
  size_t bound = 0;
  for (size_t i = 0; i < n; ++i) bound += values[i] != sorted[i];
  datamunge_free(sorted);
  *out = bound;
  return DATAMUNGE_OK;
}
