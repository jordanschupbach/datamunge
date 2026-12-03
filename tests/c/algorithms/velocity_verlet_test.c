/** @file velocity_verlet_test.c
 *  @brief The C velocity Verlet: constant acceleration exactness, snapshots, energy and errors. */
#include <datamunge/algorithms/velocity_verlet.h>
#include <math.h>

#include "../check.h"

static datamunge_status gravity(void* user, const double* x, size_t dim, double* out) {
  (void)x;
  ++*(int*)user;
  for (size_t i = 0; i < dim; ++i) out[i] = -2.0;
  return DATAMUNGE_OK;
}
static datamunge_status spring(void* user, const double* x, size_t dim, double* out) {
  (void)user;
  for (size_t i = 0; i < dim; ++i) out[i] = -x[i];
  return DATAMUNGE_OK;
}
static datamunge_status bad(void* user, const double* x, size_t dim, double* out) {
  (void)user;
  (void)x;
  for (size_t i = 0; i < dim; ++i) out[i] = INFINITY;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_VerletWork w;
  int calls = 0;
  const double x0[1] = {0}, v0[1] = {3};
  /* Constant acceleration is integrated exactly: x(t) = 3t - t^2. */
  CHECK_OK(datamunge_algorithms_velocity_verlet_work(gravity, &calls, x0, v0, 1, 0, 2, 4, 2, &w));
  CHECK(w.points == 5 && w.step_size == 0.5 && w.t[4] == 2.0);
  CHECK_NEAR(w.x[4], 2.0, 1e-14);
  CHECK_NEAR(w.v[4], -1.0, 1e-14);
  CHECK(w.acceleration_calls == 5 && calls == 5);
  CHECK(w.step_count == 2 && w.steps[1].before_x[0] == w.x[1] && w.steps[1].after_v[0] == w.v[2]);
  CHECK(w.steps[0].old_acceleration[0] == -2.0);
  datamunge_algorithms_VerletWork_free(&w);
  CHECK(w.t == NULL);

  /* Harmonic oscillator: energy stays close to 1/2 over many steps. */
  const double x1[2] = {1, 0}, v1[2] = {0, 1};
  CHECK_OK(datamunge_algorithms_velocity_verlet_work(spring, NULL, x1, v1, 2, 0, 10, 1000, 0, &w));
  double e = 0.5 * (w.x[1000 * 2] * w.x[1000 * 2] + w.v[1000 * 2] * w.v[1000 * 2]);
  CHECK_NEAR(e, 0.5, 1e-4);
  CHECK(w.steps == NULL && w.step_count == 0);
  datamunge_algorithms_VerletWork_free(&w);

  /* Equal endpoints: no callback calls. */
  calls = 0;
  CHECK_OK(datamunge_algorithms_velocity_verlet_work(gravity, &calls, x0, v0, 1, 1, 1, 3, 0, &w));
  CHECK(calls == 0 && w.acceleration_calls == 0 && w.points == 4 && w.x[3] == 0.0);
  datamunge_algorithms_VerletWork_free(&w);
  datamunge_algorithms_VerletWork_free(NULL);

  CHECK_STATUS(datamunge_algorithms_velocity_verlet_work(NULL, NULL, x0, v0, 1, 0, 1, 1, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Verlet inputs");
  CHECK_STATUS(datamunge_algorithms_velocity_verlet_work(spring, NULL, x0, v0, 1, 0, 1, 1000000, 0, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Verlet scalar budget");
  const double xn[1] = {NAN};
  CHECK_STATUS(datamunge_algorithms_velocity_verlet_work(spring, NULL, xn, v0, 1, 0, 1, 1, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Verlet position");
  CHECK_STATUS(datamunge_algorithms_velocity_verlet_work(spring, NULL, x0, v0, 1, -1.7e308, 1.7e308, 1, 0, &w), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Verlet step");
  CHECK_STATUS(datamunge_algorithms_velocity_verlet_work(bad, NULL, x0, v0, 1, 0, 1, 1, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Verlet acceleration nonfinite");
  return check_finish();
}
