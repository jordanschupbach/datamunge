/** @file cycle_detection_test.c
 *  @brief The C Brent/Floyd cycle detectors: rho maps, counts, traces, budgets, helpers and errors. */
#include <datamunge/algorithms/cycle_detection.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status table(void* user, uint64_t x, uint64_t* out) {
  *out = ((const uint64_t*)user)[x];
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, uint64_t x, uint64_t* out) {
  (void)user;
  (void)x;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "transition failed");
}

int main(void) {
  uint64_t* next = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_rho_successors(3, 5, &next, &n));
  CHECK(n == 8 && next[0] == 1 && next[7] == 3);

  datamunge_algorithms_CycleWork w;
  CHECK_OK(datamunge_algorithms_brent_cycle_work(0, table, next, 0, &w));
  CHECK(w.result.lambda == 5 && w.result.mu == 3 && w.entry == 3);
  CHECK(w.evaluations == w.detection_evaluations + w.alignment_evaluations + w.entry_evaluations);
  CHECK(w.alignment_evaluations == 5 && w.entry_evaluations == 6 && w.period_evaluations == 0);
  CHECK_OK(datamunge_algorithms_floyd_cycle_work(0, table, next, 0, &w));
  CHECK(w.result.lambda == 5 && w.result.mu == 3 && w.entry == 3 && w.alignment_evaluations == 0);
  CHECK(w.period_evaluations == 5 && w.entry_evaluations == 6);

  datamunge_algorithms_BrentCycleTrace bt;
  CHECK_OK(datamunge_algorithms_brent_cycle_trace(0, table, next, 0, &bt));
  CHECK(bt.step_count > 0 && bt.steps[0].phase == DATAMUNGE_ALGORITHMS_CYCLE_DETECT && bt.steps[0].runner == 1);
  CHECK(bt.steps[bt.step_count - 1].phase == DATAMUNGE_ALGORITHMS_CYCLE_LOCATE && bt.steps[bt.step_count - 1].offset == 3);
  CHECK(bt.steps[bt.step_count - 1].evaluations == bt.work.evaluations);
  datamunge_algorithms_BrentCycleTrace_free(&bt);

  datamunge_algorithms_FloydCycleTrace ft;
  CHECK_OK(datamunge_algorithms_floyd_cycle_trace(0, table, next, 0, 0, &ft));
  CHECK(ft.steps[0].phase_entry && ft.steps[0].tortoise == 1 && ft.steps[0].hare == 2 && ft.steps[0].evaluations == 3);
  CHECK(ft.steps[ft.step_count - 1].phase == DATAMUNGE_ALGORITHMS_CYCLE_MEASURE);
  const size_t rows = ft.step_count;
  datamunge_algorithms_FloydCycleTrace_free(&ft);
  CHECK_STATUS(datamunge_algorithms_floyd_cycle_trace(0, table, next, 0, rows - 1, &ft), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Floyd trace row cap exhausted");
  CHECK(ft.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_brent_cycle_work(0, table, next, 4, &w), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "cycle evaluation budget exhausted");
  CHECK_STATUS(datamunge_algorithms_floyd_cycle_work(0, failing, NULL, 0, &w), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "transition failed");
  CHECK_STATUS(datamunge_algorithms_brent_cycle_work(0, NULL, NULL, 0, &w), DATAMUNGE_INVALID_ARGUMENT);

  uint64_t states[4];
  CHECK_OK(datamunge_algorithms_iterate_states(5, table, next, 4, states));
  CHECK(states[0] == 5 && states[1] == 6 && states[2] == 7 && states[3] == 3);
  datamunge_free(next);
  CHECK_STATUS(datamunge_algorithms_rho_successors(1, 0, &next, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rho period must be positive");

  uint64_t q = 0;
  CHECK_OK(datamunge_algorithms_quadratic_cycle_step(UINT64_MAX, UINT64_MAX, 1, &q));
  CHECK(q == 1); /* (m^2 + 1) mod m */
  CHECK_OK(datamunge_algorithms_quadratic_cycle_step(3, 7, 1, &q));
  CHECK(q == 3);
  CHECK_STATUS(datamunge_algorithms_quadratic_cycle_step(3, 0, 1, &q), DATAMUNGE_INVALID_ARGUMENT);

  CHECK(datamunge_algorithms_sum_squared_decimal_digits(0) == 0);
  CHECK(datamunge_algorithms_sum_squared_decimal_digits(19) == 82);
  bool happy = false;
  CHECK_OK(datamunge_algorithms_is_happy_number(19, &happy));
  CHECK(happy);
  CHECK_OK(datamunge_algorithms_is_happy_number(4, &happy));
  CHECK(!happy);
  CHECK_OK(datamunge_algorithms_is_happy_number(0, &happy));
  CHECK(!happy);
  return check_finish();
}
