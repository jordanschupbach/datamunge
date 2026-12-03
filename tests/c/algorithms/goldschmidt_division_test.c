/** @file goldschmidt_division_test.c
 *  @brief C tests for datamunge/algorithms/goldschmidt_division.h. */
#include <datamunge/algorithms/goldschmidt_division.h>
#include <math.h>
#include <string.h>

#include "../check.h"

int main(void) {
  double q = 0;
  CHECK_OK(datamunge_algorithms_goldschmidt_division(1, 3, &q));
  CHECK(fabs(q - 1.0 / 3.0) < 1e-15);
  CHECK_OK(datamunge_algorithms_goldschmidt_division(10, -4, &q));
  CHECK(q == -2.5);
  CHECK_STATUS(datamunge_algorithms_goldschmidt_division(1, 0, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_goldschmidt_division(NAN, 1, &q), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_GoldschmidtRun r;
  CHECK_OK(datamunge_algorithms_goldschmidt_run(6, 8, 60, &r));
  CHECK(r.exponent == 4 && r.initial.denominator == 0.5 && r.initial.numerator == 0.375);
  CHECK(r.stop == DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_TOLERANCE && r.loop_multiplications == 2 * (size_t)r.updates);
  CHECK(r.quotient == 0.75);
  CHECK_OK(datamunge_algorithms_goldschmidt_run(1, 3, 0, &r));
  CHECK(r.updates == 0 && r.stop == DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_ITERATION_LIMIT);
  CHECK_STATUS(datamunge_algorithms_goldschmidt_run(1, 3, -1, &r), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_GoldschmidtTrace t;
  CHECK_OK(datamunge_algorithms_goldschmidt_trace(1, 3, 60, 0, &t));
  CHECK(t.step_count == (size_t)t.run.updates && t.steps[0].update == 1 && t.steps[0].factor == 2 - t.steps[0].before.denominator);
  CHECK(t.steps[t.step_count - 1].after.numerator == t.run.final_state.numerator);
  datamunge_algorithms_GoldschmidtTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_goldschmidt_trace(1, 3, 60, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "goldschmidt_trace: complete update-record quota");
  CHECK(strcmp(datamunge_algorithms_goldschmidt_stop_name(DATAMUNGE_ALGORITHMS_GOLDSCHMIDT_ITERATION_LIMIT), "iteration_limit") == 0);
  return check_finish();
}
