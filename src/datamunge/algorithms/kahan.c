/** @file kahan.c
 *  @brief Original-order double Kahan stream and complete capture (see kahan.h). */
#include <datamunge/algorithms/kahan.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief One update without the count check. */
static datamunge_algorithms_KahanStep kahan_step(datamunge_algorithms_KahanAccumulator* a, double value) {
  datamunge_algorithms_KahanStep s;
  s.index = a->count;
  s.value = value;
  s.sum_before = a->sum;
  s.correction_before = a->correction;
  s.adjusted = value - a->correction;
  s.total = a->sum + s.adjusted;
  s.correction_after = (s.total - a->sum) - s.adjusted;
  a->correction = s.correction_after;
  a->sum = s.total;
  ++a->count;
  return s;
}

datamunge_status datamunge_algorithms_KahanAccumulator_add(datamunge_algorithms_KahanAccumulator* self, double value,
                                                           datamunge_algorithms_KahanStep* step) {
  if (self->count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kahan count overflow");
  const datamunge_algorithms_KahanStep s = kahan_step(self, value);
  if (step) *step = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_KahanAccumulator_add_repeated(datamunge_algorithms_KahanAccumulator* self,
                                                                    double value, size_t n) {
  if (n > SIZE_MAX - self->count) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kahan complete repeat count");
  for (size_t i = 0; i < n; ++i) (void)kahan_step(self, value);
  return DATAMUNGE_OK;
}

double datamunge_algorithms_kahan_sum(const double* xs, size_t n) {
  datamunge_algorithms_KahanAccumulator a = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) (void)kahan_step(&a, xs[i]);
  return a.sum;
}

datamunge_status datamunge_algorithms_kahan_trace(const double* xs, size_t n, size_t max_entries,
                                                  datamunge_algorithms_KahanTrace* out) {
  memset(out, 0, sizeof *out);
  if ((max_entries && n > max_entries) || n > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_KahanStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kahan complete record ceiling");
  if (n == 0) return DATAMUNGE_OK;
  datamunge_algorithms_KahanStep* steps = datamunge_alloc(n * sizeof *steps);
  if (!steps) return DATAMUNGE_NO_MEMORY;
  datamunge_algorithms_KahanAccumulator a = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) steps[i] = kahan_step(&a, xs[i]);
  out->sum = a.sum;
  out->steps = steps;
  out->step_count = n;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KahanTrace_free(datamunge_algorithms_KahanTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}
