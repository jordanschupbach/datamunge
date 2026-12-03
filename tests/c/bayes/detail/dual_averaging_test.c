/** @file dual_averaging_test.c
 *  @brief C tests for datamunge/bayes/detail/dual_averaging.h. */
#include <datamunge/bayes/detail/dual_averaging.h>

#include "../../check.h"

int main(void) {
  datamunge_bayes_DualAveraging d;
  datamunge_bayes_DualAveraging_init(&d, 0.1, 0.8);
  CHECK(d.step_size == 0.1 && d.count == 0);
  CHECK_NEAR(d.mu, 0.0, 1e-15); /* log(10 * 0.1) */
  CHECK(datamunge_bayes_DualAveraging_finalized_step_size(&d) == 1.0);
  /* One update with acceptance 0.3 (below target): h_bar = 0.5/11, log eps = -sqrt(1)/0.05*h_bar. */
  datamunge_bayes_DualAveraging_update(&d, 0.3);
  CHECK(d.count == 1);
  CHECK_NEAR(d.h_bar, 0.5 / 11.0, 1e-15);
  CHECK_NEAR(log(d.step_size), -20.0 * 0.5 / 11.0, 1e-12);
  CHECK_NEAR(d.log_step_size_bar, log(d.step_size), 1e-12); /* eta_1 = 1 */
  /* Acceptance above target grows the step size again. */
  const double before = d.step_size;
  for (int i = 0; i < 5; ++i) datamunge_bayes_DualAveraging_update(&d, 1.0);
  CHECK(d.step_size > before);
  /* Matching the target exactly leaves h_bar fixed at zero. */
  datamunge_bayes_DualAveraging e;
  datamunge_bayes_DualAveraging_init(&e, 0.5, 0.65);
  for (int i = 0; i < 10; ++i) datamunge_bayes_DualAveraging_update(&e, 0.65);
  CHECK(e.h_bar == 0.0);
  CHECK_NEAR(e.step_size, 5.0, 1e-12);
  return check_finish();
}
