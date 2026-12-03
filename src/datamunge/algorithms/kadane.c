/** @file kadane.c
 *  @brief One checked exact-integer Kadane loop with optional state capture (see kadane.h). */
#include <datamunge/algorithms/kadane.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Runs the recurrence once; @p steps (capacity n) is filled when non-NULL. */
static datamunge_status kadane_run(const int* a, size_t n, datamunge_algorithms_KadaneStep* steps,
                                   datamunge_algorithms_MaxSubarray* out) {
  memset(out, 0, sizeof *out);
  if (n == 0) return DATAMUNGE_OK;
  int64_t current = a[0], best = current;
  size_t begin = 0, bb = 0, be = 1;
  if (steps) {
    const datamunge_algorithms_KadaneStep s = {0, a[0], DATAMUNGE_ALGORITHMS_KADANE_SEED, 0, current, 0, best, bb, be, true};
    steps[0] = s;
  }
  for (size_t i = 1; i < n; ++i) {
    const int64_t before = current;
    const bool restart = current < 0;
    if (restart) {
      current = a[i];
      begin = i;
    } else {
      if (a[i] > 0 && current > INT64_MAX - a[i])
        return datamunge_error(DATAMUNGE_OVERFLOW, "Kadane exact running sum");
      current += a[i];
    }
    const bool changed = current > best;
    if (changed) {
      best = current;
      bb = begin;
      be = i + 1;
    }
    if (steps) {
      const datamunge_algorithms_KadaneStep s = {
          i, a[i], restart ? DATAMUNGE_ALGORITHMS_KADANE_RESTART : DATAMUNGE_ALGORITHMS_KADANE_EXTEND,
          before, current, begin, best, bb, be, changed};
      steps[i] = s;
    }
  }
  out->sum = (double)best;
  out->begin = bb;
  out->end = be;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kadane(const int* a, size_t n, datamunge_algorithms_MaxSubarray* out) {
  return kadane_run(a, n, NULL, out);
}

datamunge_status datamunge_algorithms_kadane_trace(const int* a, size_t n, size_t max_entries,
                                                   datamunge_algorithms_KadaneTrace* out) {
  memset(out, 0, sizeof *out);
  if ((max_entries && n > max_entries) || n > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_KadaneStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kadane complete record ceiling");
  datamunge_algorithms_KadaneStep* steps = NULL;
  if (n) {
    steps = datamunge_alloc(n * sizeof *steps);
    if (!steps) return DATAMUNGE_NO_MEMORY;
  }
  const datamunge_status st = kadane_run(a, n, steps, &out->result);
  if (st != DATAMUNGE_OK) {
    datamunge_free(steps);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->steps = steps;
  out->step_count = n;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KadaneTrace_free(datamunge_algorithms_KadaneTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}
