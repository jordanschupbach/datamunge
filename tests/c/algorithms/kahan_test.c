/** @file kahan_test.c
 *  @brief C tests for Kahan compensated summation. */
#include <datamunge/algorithms/kahan.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  CHECK(datamunge_algorithms_kahan_sum(NULL, 0) == 0.0);
  const double tenth[] = {0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1};
  CHECK(datamunge_algorithms_kahan_sum(tenth, 10) == 1.0);

  datamunge_algorithms_KahanAccumulator a = {0, 0, 0};
  datamunge_algorithms_KahanStep s;
  CHECK_OK(datamunge_algorithms_KahanAccumulator_add(&a, 1.0, &s));
  CHECK(s.index == 0 && s.total == 1.0 && s.correction_after == 0.0 && a.count == 1);
  CHECK_OK(datamunge_algorithms_KahanAccumulator_add(&a, 1e-16, NULL));
  CHECK(a.sum == 1.0 && a.correction != 0.0);
  CHECK_OK(datamunge_algorithms_KahanAccumulator_add_repeated(&a, 1e-16, 9));
  CHECK(a.count == 11);
  CHECK_NEAR(a.sum, 1.000000000000001, 1e-15);
  CHECK_STATUS(datamunge_algorithms_KahanAccumulator_add_repeated(&a, 1.0, SIZE_MAX), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kahan complete repeat count");
  datamunge_algorithms_KahanAccumulator full = {0, 0, SIZE_MAX};
  CHECK_STATUS(datamunge_algorithms_KahanAccumulator_add(&full, 1.0, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kahan count overflow");

  datamunge_algorithms_KahanTrace t;
  CHECK_OK(datamunge_algorithms_kahan_trace(tenth, 10, 1000000, &t));
  CHECK(t.step_count == 10 && t.sum == 1.0 && t.steps[9].index == 9 && t.steps[9].total == t.sum);
  datamunge_algorithms_KahanTrace_free(&t);
  CHECK(t.steps == NULL);
  CHECK_STATUS(datamunge_algorithms_kahan_trace(tenth, 10, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Kahan complete record ceiling");
  CHECK_OK(datamunge_algorithms_kahan_trace(NULL, 0, 1, &t));
  CHECK(t.step_count == 0 && t.sum == 0.0);
  datamunge_algorithms_KahanTrace_free(&t);
  datamunge_algorithms_KahanTrace_free(NULL);
  return check_finish();
}
