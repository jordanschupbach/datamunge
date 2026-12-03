/** @file newton_division_test.c
 *  @brief C tests for newton_division.h. */
#include "../check.h"
#include <datamunge/algorithms/newton_division.h>
#include <math.h>

int main(void) {
  double q = 0;
  datamunge_algorithms_NewtonDivisionRun r;
  datamunge_algorithms_NewtonDivisionTrace t;
  datamunge_algorithms_NewtonDivisionPair p[DATAMUNGE_ALGORITHMS_NEWTON_DIVISION_DEMO_COUNT];
  datamunge_algorithms_NewtonDivisionCheck c;
  CHECK_OK(datamunge_algorithms_newton_raphson_division(22, 7, &q));
  CHECK_NEAR(q, 22.0 / 7.0, 1e-15);
  CHECK_OK(datamunge_algorithms_newton_raphson_division(-7, 1024, &q));
  CHECK(q == -7.0 / 1024.0);
  CHECK_OK(datamunge_algorithms_newton_raphson_division(-0.0, 3, &q));
  CHECK(q == 0 && signbit(q));
  CHECK_OK(datamunge_algorithms_newton_division_run(1, 3, &r));
  CHECK(r.numerator_mantissa == 0.5 && r.numerator_exponent == 1 && r.denominator_exponent == 2);
  CHECK(r.seed == 48. / 17. - (32. / 17.) * 0.75 && r.stationary && r.updates <= 60);
  CHECK_OK(datamunge_algorithms_newton_division_trace(1, 3, 0, &t));
  CHECK(t.step_count == t.run.updates && t.captured_entries == 3 + t.step_count);
  CHECK(t.steps[0].before == t.run.seed && t.steps[t.step_count - 1].after == t.run.reciprocal);
  CHECK_STATUS(datamunge_algorithms_newton_division_trace(1, 3, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Newton division: capture base");
  CHECK_STATUS(datamunge_algorithms_newton_division_trace(1, 3, 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Newton division: capture quota");
  CHECK_STATUS(datamunge_algorithms_newton_raphson_division(1, 0, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_newton_raphson_division(NAN, 1, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_newton_raphson_division(1e308, 1e-308, &q), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Newton division: quotient overflow");
  CHECK_OK(datamunge_algorithms_newton_division_run(1e-308, 1e10, &r));
  CHECK(r.subnormal);
  datamunge_algorithms_newton_division_demo_pairs(p);
  CHECK(p[0].numerator == 1 && p[0].denominator == 3 && p[3].numerator == 22 && p[2].denominator == 1e-9);
  CHECK_OK(datamunge_algorithms_newton_division_check(1000, 7, &c));
  CHECK(c.checked == 1000 && c.max_relative_error < 1e-15 && c.worst_index < 1000);
  CHECK_STATUS(datamunge_algorithms_newton_division_check(1000001, 7, &c), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
