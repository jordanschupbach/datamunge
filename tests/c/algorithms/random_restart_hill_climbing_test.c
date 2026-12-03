/** @file random_restart_hill_climbing_test.c
 *  @brief C tests for random-restart hill climbing (random_restart_hill_climbing.h). */
#include <datamunge/algorithms/random_restart_hill_climbing.h>
#include <math.h>

#include "../check.h"

static datamunge_status neg_sq(void* ctx, const double* x, size_t d, double* out) {
  const double* c = (const double*)ctx;
  double s = 0;
  for (size_t i = 0; i < d; ++i) s -= (x[i] - c[i]) * (x[i] - c[i]);
  *out = s;
  return DATAMUNGE_OK;
}

static datamunge_status wave(void* ctx, const double* x, size_t d, double* out) {
  (void)ctx;
  return datamunge_algorithms_hill_wave_objective(x, d, out);
}

static datamunge_status failing(void* ctx, const double* x, size_t d, double* out) {
  (void)ctx;
  (void)x;
  (void)d;
  (void)out;
  return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "objective failed");
}

static datamunge_status nan_obj(void* ctx, const double* x, size_t d, double* out) {
  (void)ctx;
  (void)x;
  (void)d;
  *out = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_HillClimbOptions o = {5, 1, 0.1, 1e-9, 1000000, 1000000, 100000, 1024};
  const double lo[] = {-2, -2}, hi[] = {2, 2}, c[] = {0.5, -1};
  datamunge_algorithms_HillClimbRun r;
  CHECK_OK(datamunge_algorithms_hill_climb(neg_sq, (void*)c, lo, hi, 2, &o, false, &r));
  CHECK(r.found && r.dimension == 2);
  CHECK_NEAR(r.best_x[0], 0.5, 1e-6);
  CHECK_NEAR(r.best_x[1], -1.0, 1e-6);
  CHECK(r.best_value <= 0 && r.best_value > -1e-10 && r.evaluations > 5 && r.shrinks > 0);
  datamunge_algorithms_HillClimbRun_free(&r);

  /* Fixed coordinate: every proposal is out of bounds, so one evaluation per restart. */
  const double fixed[] = {2};
  o.restarts = 1;
  CHECK_OK(datamunge_algorithms_hill_climb(neg_sq, (void*)c, fixed, fixed, 1, &o, true, &r));
  CHECK(r.evaluations == 1 && r.best_x[0] == 2.0 && r.steps[0].initial && r.step_count == 1);
  datamunge_algorithms_HillClimbRun_free(&r);

  /* Zero restarts: nothing found. */
  o.restarts = 0;
  CHECK_OK(datamunge_algorithms_hill_climb(neg_sq, (void*)c, lo, hi, 2, &o, false, &r));
  CHECK(!r.found && r.best_x == NULL && r.best_value == 0.0);
  datamunge_algorithms_HillClimbRun_free(&r);

  /* Trace records carry before/candidate/after blocks. */
  o.restarts = 1;
  o.minimum_step = 0.1;
  CHECK_OK(datamunge_algorithms_hill_climb(neg_sq, (void*)c, lo, hi, 2, &o, true, &r));
  CHECK(r.step_count == r.proposals + 1);
  const datamunge_algorithms_HillClimbStep* s1 = &r.steps[1];
  CHECK(!s1->initial && s1->coordinate == 0);
  CHECK(r.step_points[s1->values_offset + 2] == r.step_points[s1->values_offset] + s1->step);
  datamunge_algorithms_HillClimbRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_hill_climb(failing, NULL, lo, hi, 2, &o, false, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STATUS(datamunge_algorithms_hill_climb(nan_obj, NULL, lo, hi, 2, &o, false, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "hill climb: nonfinite objective");
  CHECK_STATUS(datamunge_algorithms_hill_climb(NULL, NULL, lo, hi, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_hill_climb(neg_sq, (void*)c, hi, lo, 2, &o, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hill climb: bounds");
  o.max_evaluations = 3;
  CHECK_STATUS(datamunge_algorithms_hill_climb(neg_sq, (void*)c, lo, hi, 2, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "hill climb: evaluation policy");
  CHECK(r.best_x == NULL);

  double v = 0;
  const double x1[] = {1.0};
  CHECK_OK(datamunge_algorithms_hill_wave_objective(x1, 1, &v));
  CHECK(v == sin(1.0) + sin(2.2) + .3);
  CHECK_STATUS(datamunge_algorithms_hill_wave_objective(x1, 2, &v), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_HillGrid g;
  CHECK_OK(datamunge_algorithms_hill_objective_grid(wave, NULL, 0, 1, 0.5, 1000000, &g));
  CHECK(g.count == 3 && g.x[2] == 1.0 && g.values[1] == sin(0.5) + sin(1.1) + .15);
  CHECK(g.maximum_x == 1.0);
  datamunge_algorithms_HillGrid_free(&g);
  CHECK_STATUS(datamunge_algorithms_hill_objective_grid(wave, NULL, 0, 1, 0.5, 2, &g), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "hill grid: allocation policy");
  CHECK_STATUS(datamunge_algorithms_hill_objective_grid(wave, NULL, 1e16, 1e16 + 100, 0.5, 0, &g), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "hill grid: nonadvancing step");
  CHECK(g.x == NULL);
  return check_finish();
}
