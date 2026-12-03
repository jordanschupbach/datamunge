/** @file pigeonhole_sort.c
 *  @brief Dense value buckets (stored as counts) with widened offsets (see pigeonhole_sort.h). */
#include <datamunge/algorithms/pigeonhole_sort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_PigeonholeTrace_free(datamunge_algorithms_PigeonholeTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->placements);
  datamunge_free(trace->occupancies);
  memset(trace, 0, sizeof *trace);
}

/** @brief Shared producer; @p t is NULL for an ordinary run. */
static datamunge_status ph_run(int* a, size_t n, datamunge_algorithms_PigeonholeOptions options,
                               datamunge_algorithms_PigeonholeRun* r, datamunge_algorithms_PigeonholeTrace* t) {
  memset(r, 0, sizeof *r);
  if (n <= 1) return DATAMUNGE_OK;
  int lo = a[0], hi = a[0];
  for (size_t i = 1; i < n; ++i) {
    if (a[i] < lo) lo = a[i];
    if (hi < a[i]) hi = a[i];
  }
  const uint64_t range = (uint64_t)((int64_t)hi - lo + 1);
  if (range > SIZE_MAX || (options.max_holes && range > options.max_holes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pigeonhole dense range policy");
  const size_t holes = (size_t)range;
  if (t && (holes > SIZE_MAX - n || (options.max_trace_entries && holes + n > options.max_trace_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "pigeonhole history policy");
  size_t* counts = (size_t*)datamunge_calloc(holes, sizeof(size_t));
  if (!counts) return datamunge_error(DATAMUNGE_NO_MEMORY, "pigeonhole: out of memory");
  if (t) {
    t->placements = (datamunge_algorithms_PigeonholePlacement*)datamunge_calloc(n, sizeof *t->placements);
    if (!t->placements) {
      datamunge_free(counts);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "pigeonhole: out of memory");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t h = (size_t)((int64_t)a[i] - lo);
    ++counts[h];
    ++r->placements;
    if (t) {
      const datamunge_algorithms_PigeonholePlacement p = {i, a[i], h, counts[h]};
      t->placements[t->placement_count++] = p;
    }
  }
  size_t k = 0;
  for (size_t h = 0; h < holes; ++h) {
    ++r->scanned_holes;
    const int value = (int)((int64_t)lo + (int64_t)h);
    for (size_t c = 0; c < counts[h]; ++c) {
      a[k++] = value;
      ++r->emitted;
    }
  }
  if (t) {
    t->occupancies = counts;
    t->occupancy_count = holes;
  } else {
    datamunge_free(counts);
  }
  r->has_range = true;
  r->minimum = lo;
  r->maximum = hi;
  r->holes = holes;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pigeonhole_sort(int* a, size_t n, datamunge_algorithms_PigeonholeOptions options,
                                                      datamunge_algorithms_PigeonholeRun* run) {
  datamunge_algorithms_PigeonholeRun local;
  return ph_run(a, n, options, run ? run : &local, NULL);
}

datamunge_status datamunge_algorithms_pigeonhole_sort_trace(int* a, size_t n,
                                                            datamunge_algorithms_PigeonholeOptions options,
                                                            datamunge_algorithms_PigeonholeTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = ph_run(a, n, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PigeonholeTrace_free(out);
  return st;
}
