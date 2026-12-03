/** @file power_iteration_test.c
 *  @brief C tests for power iteration (power_iteration.h). */
#include <datamunge/algorithms/power_iteration.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PowerIterationOptions defaults = {1000000, 1000000};
  /* diag(3, 1): dominant eigenpair 3, e1. */
  const double r0[] = {3, 0}, r1[] = {0, 1};
  const double* rows[] = {r0, r1};
  const size_t widths[] = {2, 2};
  datamunge_algorithms_PowerIterationRun r;
  CHECK_OK(datamunge_algorithms_power_iteration_run(rows, widths, 2, 300, 0x9E3779B97F4A7C15ULL, defaults, &r));
  CHECK(r.n == 2);
  CHECK_NEAR(r.value, 3.0, 1e-12);
  CHECK_NEAR(fabs(r.vector[0]), 1.0, 1e-12);
  CHECK(r.matvec_calls == 301 && r.scalar_products == 301 * 4 && r.attempts == 300);
  datamunge_algorithms_PowerIterationRun_free(&r);

  const double start[] = {1, 1};
  datamunge_algorithms_PowerIterationTrace t;
  CHECK_OK(datamunge_algorithms_power_iteration_trace(rows, widths, 2, start, 2, 1, defaults, &t));
  CHECK_NEAR(t.initial[0], 1 / sqrt(2.0), 1e-15);
  CHECK(t.step_count == 1 && t.steps[0].accepted && !t.steps[0].sign_flipped);
  CHECK_NEAR(t.step_vectors[2], 3 / sqrt(2.0), 1e-15); /* product[0] */
  CHECK_NEAR(t.steps[0].rayleigh_before, 2.0, 1e-15);
  CHECK_NEAR(t.steps[0].product_norm, sqrt(5.0), 1e-15);
  datamunge_algorithms_PowerIterationTrace_free(&t);

  /* Zero matrix: the first product is tiny and stops iteration. */
  const double z[] = {0, 0};
  const double* zr[] = {z, z};
  CHECK_OK(datamunge_algorithms_power_iteration_from(zr, widths, 2, start, 2, 10, defaults, &r));
  CHECK(r.tiny_product && r.attempts == 1 && r.accepted == 0 && r.value == 0.0);
  datamunge_algorithms_PowerIterationRun_free(&r);

  CHECK_OK(datamunge_algorithms_power_iteration_run(NULL, NULL, 0, 5, 1, defaults, &r));
  CHECK(r.n == 0 && r.vector == NULL);

  const size_t ragged[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_power_iteration_run(rows, ragged, 2, 5, 1, defaults, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power nonsquare");
  CHECK_STATUS(datamunge_algorithms_power_iteration_run(rows, widths, 2, -1, 1, defaults, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power negative iterations");
  CHECK_STATUS(datamunge_algorithms_power_iteration_from(rows, widths, 2, z, 2, 1, defaults, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power zero initial vector");
  CHECK_STATUS(datamunge_algorithms_power_iteration_from(rows, widths, 2, start, 1, 1, defaults, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power initial shape");
  CHECK_STATUS(datamunge_algorithms_power_iteration_run(rows, widths, 2, 5, 1, (datamunge_algorithms_PowerIterationOptions){4, 0}, &r),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "power iteration cap");
  /* 2 initial + 7 per attempt: 9 fits one attempt, two need 16. */
  CHECK_STATUS(datamunge_algorithms_power_iteration_trace(rows, widths, 2, start, 2, 2,
                                                          (datamunge_algorithms_PowerIterationOptions){0, 15}, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "power history cap");
  CHECK(t.steps == NULL && t.initial == NULL);
  const double big[] = {1e308, 1e308};
  const double* br[] = {big, big};
  CHECK_STATUS(datamunge_algorithms_power_iteration_from(br, widths, 2, start, 2, 1, defaults, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "power iteration nonfinite arithmetic");
  return check_finish();
}
