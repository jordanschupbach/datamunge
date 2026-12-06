#include <datamunge/algorithms/ellipsoid.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

typedef struct {
  size_t objectives, gradients;
  bool   reject;
} Calls;

static datamunge_status objective(void* user, const double* x, size_t n, double* out) {
  Calls* calls = user;
  CHECK(n == 1);
  ++calls->objectives;
  if (calls->reject)
    return DATAMUNGE_RUNTIME_ERROR;
  *out = (x[0] - 3) * (x[0] - 3);
  return DATAMUNGE_OK;
}

static datamunge_status gradient(void* user, const double* x, size_t n, double* out, size_t* size) {
  Calls* calls = user;
  CHECK(n == 1 && *size == n);
  ++calls->gradients;
  out[0] = 2 * (x[0] - 3);
  return DATAMUNGE_OK;
}

static void geometry(void) {
  const double                        center[] = {0, 0}, direction[] = {1, 0};
  datamunge_algorithms_EllipsoidState state = {0};
  CHECK_OK(datamunge_algorithms_ellipsoid_ball(center, 2, 2, &state));
  CHECK(state.n == 2 && state.lower[0] == 2 && state.lower[3] == 2);
  datamunge_cvec_f64                            rows[2];
  const datamunge_algorithms_EllipsoidStateView view =
      datamunge_algorithms_ellipsoid_state_view(&state, rows);
  double volume, ratio;
  CHECK_OK(datamunge_algorithms_ellipsoid_log_volume(&view, &volume));
  CHECK_NEAR(volume, log(4 * acos(-1)), 1e-14);
  CHECK_OK(datamunge_algorithms_ellipsoid_log_volume_ratio(2, &ratio));
  datamunge_algorithms_EllipsoidCut cut = {0};
  CHECK_OK(datamunge_algorithms_ellipsoid_central_cut(&view, direction, 2, &cut));
  CHECK(cut.center_changed && cut.support_bound == 2);
  CHECK_NEAR(cut.state.center[0], -2.0 / 3.0, 1e-15);
  CHECK_NEAR(cut.state.lower[0], 4.0 / 3.0, 1e-15);
  CHECK_NEAR(cut.state.lower[3], 2 * sqrt(4.0 / 3.0), 1e-15);
  CHECK_NEAR(cut.log_volume_after - cut.log_volume_before, ratio, 1e-15);
  datamunge_algorithms_EllipsoidCut_free(&cut);

  datamunge_plot_DiagramPoint* points = NULL;
  size_t                       count  = 0;
  CHECK_OK(datamunge_algorithms_ellipsoid_outline(&view, 8, 8, &points, &count));
  CHECK(count == 9 && points[0].x == 2 && points[0].y == 0);
  CHECK(points[count - 1].x == points[0].x && points[count - 1].y == points[0].y);
  datamunge_free(points);
  CHECK_STATUS(
      datamunge_algorithms_ellipsoid_outline(&view, 8, 7, &points, &count), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_EllipsoidState_free(&state);
}

static void optimizer(void) {
  const double                        center[] = {4};
  Calls                               calls    = {0};
  datamunge_algorithms_EllipsoidTrace trace    = {0};
  CHECK_OK(datamunge_algorithms_ellipsoid_minimize_trace(
      objective, gradient, &calls, center, 1, 2, 10, 0, 10, &trace));
  CHECK(trace.captured_entries == 10 && trace.sample_count == 2 && trace.iteration_count == 2);
  CHECK(trace.sample_centers[0] == 4 && trace.sample_centers[1] == 3);
  CHECK(trace.outcome.x[0] == 3 && trace.outcome.value == 0);
  CHECK(trace.outcome.stop == DATAMUNGE_ALGORITHMS_ELLIPSOID_ZERO_SUBGRADIENT);
  CHECK(calls.objectives == 2 && calls.gradients == 2 && trace.outcome.work.updates == 1);
  CHECK(trace.iterations[0].updated && !trace.iterations[1].updated);
  datamunge_algorithms_EllipsoidTrace_free(&trace);

  calls = (Calls){0};
  CHECK_STATUS(
      datamunge_algorithms_ellipsoid_minimize_trace(
          objective, gradient, &calls, center, 1, 2, 10, 0, 2, &trace),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!calls.objectives && !calls.gradients && !trace.samples);
  CHECK_STATUS(
      datamunge_algorithms_ellipsoid_minimize_trace(
          objective, gradient, &calls, center, 1, 2, 10, 0, 4, &trace),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(calls.objectives == 1 && !calls.gradients && !trace.samples);
  calls                                        = (Calls){.reject = true};
  datamunge_algorithms_EllipsoidOutcome result = {0};
  CHECK_STATUS(
      datamunge_algorithms_ellipsoid_minimize_work(
          objective, gradient, &calls, center, 1, 2, 10, 0, &result),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(calls.objectives == 1 && !calls.gradients && !result.x);
}

int main(void) {
  geometry();
  optimizer();
  return check_finish();
}
