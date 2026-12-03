/** @file extreme_detail_test.c
 *  @brief C tests for the private extreme-value Newton helpers (extreme_detail.h). */
#include "../../../src/datamunge/stats/extreme_detail.h"

#include "../check.h"

#include <math.h>

/* f(p) = -(p0 - 1)^2 - 2 (p1 + 3)^2 + p0 p1 / 2. */
static datamunge_status quadratic(void* user, const double* p, size_t k, double* value) {
  (void)user;
  (void)k;
  *value = -(p[0] - 1) * (p[0] - 1) - 2 * (p[1] + 3) * (p[1] + 3) + p[0] * p[1] / 2;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, const double* p, size_t k, double* value) {
  (void)user, (void)p, (void)k, (void)value;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "objective failed");
}

int main(void) {
  datamunge_stats_ExtremeObjective f = {quadratic, NULL};
  const double p0[2] = {0.5, 0.25};
  double g[2], h[4];
  CHECK_OK(datamunge_stats_extreme_derivatives(&f, p0, 2, g, h));
  CHECK_NEAR(g[0], -2 * (0.5 - 1) + 0.25 / 2, 1e-8);
  CHECK_NEAR(g[1], -4 * (0.25 + 3) + 0.5 / 2, 1e-8);
  CHECK_NEAR(h[0], -2, 1e-5);
  CHECK_NEAR(h[3], -4, 1e-5);
  CHECK_NEAR(h[1], 0.5, 1e-5);
  CHECK(h[1] == h[2]);

  /* Maximum solves -2(p0-1) + p1/2 = 0, -4(p1+3) + p0/2 = 0. */
  double p[2] = {0, 0};
  size_t it = 99;
  int converged = 0;
  CHECK_OK(datamunge_stats_extreme_newton(&f, p, 2, 50, 1e-10, &it, &converged));
  CHECK(converged);
  CHECK_NEAR(-2 * (p[0] - 1) + p[1] / 2, 0, 1e-6);
  CHECK_NEAR(-4 * (p[1] + 3) + p[0] / 2, 0, 1e-6);
  CHECK(it < 50);

  /* Zero iterations: no convergence, start unchanged. */
  p[0] = p[1] = 0;
  CHECK_OK(datamunge_stats_extreme_newton(&f, p, 2, 0, 1e-10, &it, &converged));
  CHECK(!converged && it == 0 && p[0] == 0);

  datamunge_stats_ExtremeObjective bad = {failing, NULL};
  CHECK_STATUS(datamunge_stats_extreme_newton(&bad, p, 2, 5, 1e-10, &it, &converged), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "objective failed");
  CHECK_STATUS(datamunge_stats_extreme_derivatives(&bad, p0, 2, g, h), DATAMUNGE_RUNTIME_ERROR);
  return check_finish();
}
