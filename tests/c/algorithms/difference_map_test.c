/** @file difference_map_test.c
 *  @brief The C difference map: intersection of a line and a point set, traces, projections and errors. */
#include <datamunge/algorithms/difference_map.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

/* A: the line x + y = 2. */
static datamunge_status line(void* user, const double* x, size_t n, double* out, size_t* out_size) {
  (void)user;
  static const double normal[2] = {1, 1};
  *out_size = n;
  return datamunge_algorithms_project_affine_hyperplane(x, n, normal, 2, 2.0, out);
}

/* B: the points {(1,1), (5,5)}. */
static datamunge_status points(void* user, const double* x, size_t n, double* out, size_t* out_size) {
  (void)user;
  static const double values[4] = {1, 1, 5, 5};
  static const size_t offsets[3] = {0, 2, 4};
  size_t best = 0;
  DATAMUNGE_TRY(datamunge_algorithms_project_finite_set(x, n, values, offsets, 2, &best));
  out[0] = values[2 * best];
  out[1] = values[2 * best + 1];
  *out_size = 2;
  return DATAMUNGE_OK;
}

static datamunge_status short_output(void* user, const double* x, size_t n, double* out, size_t* out_size) {
  (void)user;
  (void)x;
  (void)out;
  *out_size = n - 1;
  return DATAMUNGE_OK;
}

int main(void) {
  const double x0[2] = {0, 3};
  datamunge_algorithms_DifferenceMapResult r;
  CHECK_OK(datamunge_algorithms_difference_map(line, NULL, points, NULL, x0, 2, 1.0, 100, 1e-12, &r));
  CHECK(r.converged && r.solution_size == 2 && r.solution[0] == 1 && r.solution[1] == 1 && r.residual < 1e-12);
  datamunge_algorithms_DifferenceMapResult_free(&r);
  CHECK(r.solution == NULL);
  CHECK_OK(datamunge_algorithms_difference_map(line, NULL, points, NULL, x0, 2, 1.0, 0, 1e-12, &r));
  CHECK(r.iterations == 0 && r.solution[0] == 1 && r.solution[1] == 1);
  datamunge_algorithms_DifferenceMapResult_free(&r);

  datamunge_algorithms_DifferenceMapTrace t;
  CHECK_OK(datamunge_algorithms_difference_map_trace(line, NULL, points, NULL, x0, 2, 1.0, 100, 1e-12, 0, &t));
  CHECK(t.step_count == (size_t)t.result.iterations && t.stop == DATAMUNGE_ALGORITHMS_DIFFERENCE_MAP_STEP_TOLERANCE);
  CHECK(t.work.projection_a_calls == 2 * t.step_count && t.work.history_entries == 17 * t.step_count);
  CHECK(t.steps[0].vectors[0] == 0 && t.steps[0].vectors[1] == 3 && t.initial[1] == 3);
  CHECK(t.steps[0].vectors[2] == -0.5 && t.steps[0].vectors[3] == 2.5); /* projection_a of (0,3) */
  datamunge_algorithms_DifferenceMapTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_difference_map_trace(line, NULL, points, NULL, x0, 2, 1.0, 100, 1e-12, 20, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "difference_map: actual history cap or capacity");
  CHECK(t.steps == NULL);

  CHECK_STATUS(datamunge_algorithms_difference_map(NULL, NULL, points, NULL, x0, 2, 1.0, 5, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "difference_map: empty projection or invalid controls");
  CHECK_STATUS(datamunge_algorithms_difference_map(short_output, NULL, points, NULL, x0, 2, 1.0, 5, 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "A(x): projection dimension mismatch");
  const double bad[2] = {0, NAN};
  CHECK_STATUS(datamunge_algorithms_difference_map(line, NULL, points, NULL, bad, 2, 1.0, 5, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "initial state: nonfinite vector");

  size_t cost = 0;
  CHECK_OK(datamunge_algorithms_difference_map_history_cost(3, &cost));
  CHECK(cost == 25);
  CHECK_STATUS(datamunge_algorithms_difference_map_history_cost(SIZE_MAX / 8 + 1, &cost), DATAMUNGE_LENGTH_ERROR);
  double out[2];
  const double zero[2] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_project_affine_hyperplane(x0, 2, zero, 2, 1.0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "project_affine_hyperplane: zero normal");
  size_t best = 9;
  CHECK_STATUS(datamunge_algorithms_project_finite_set(x0, 2, NULL, NULL, 0, &best), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "project_finite_set: empty set");
  return check_finish();
}
