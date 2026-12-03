/** @file cubic_spline_test.c
 *  @brief The C natural cubic spline: interpolation, natural ends, traces, derivatives, scans, errors. */
#include <datamunge/algorithms/cubic_spline.h>
#include <math.h>

#include "../check.h"

static datamunge_status square(void* user, double x, double* out) {
  (void)user;
  *out = x * x;
  return DATAMUNGE_OK;
}

static datamunge_status spline_cb(void* user, double x, double* out) {
  return datamunge_algorithms_cubic_spline_eval((const datamunge_algorithms_CubicSpline*)user, x, out);
}

int main(void) {
  const double xs[] = {0, 1, 2, 3}, ys[] = {0, 1, 0, 1};
  datamunge_algorithms_CubicSpline s;
  CHECK_OK(datamunge_algorithms_natural_cubic_spline(xs, 4, ys, 4, &s));
  CHECK(s.xs_size == 4 && s.a_size == 3 && s.d_size == 3);
  for (int i = 0; i < 4; ++i) {
    double v = -1;
    CHECK_OK(datamunge_algorithms_cubic_spline_eval(&s, xs[i], &v));
    CHECK_NEAR(v, ys[i], 1e-15);
  }
  double second = 1;
  CHECK_OK(datamunge_algorithms_cubic_spline_evaluate(&s, 0, 2, &second));
  CHECK(second == 0); /* natural end */
  CHECK_OK(datamunge_algorithms_cubic_spline_evaluate(&s, 3, 2, &second));
  CHECK_NEAR(second, 0, 1e-14);
  double out[3];
  const double q[] = {0.5, 1.5, 2.5};
  CHECK_OK(datamunge_algorithms_cubic_spline_evaluate_many(&s, q, 3, 0, out));
  CHECK_NEAR(out[0] + out[2], 1, 1e-15); /* point symmetry about (1.5, 0.5) */
  CHECK_STATUS(datamunge_algorithms_cubic_spline_evaluate(&s, 0, 4, &second), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cubic spline: derivative order outside [0,3]");
  CHECK_STATUS(datamunge_algorithms_cubic_spline_eval(&s, INFINITY, &second), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cubic spline: nonfinite query");
  s.b_size = 2;
  CHECK_STATUS(datamunge_algorithms_cubic_spline_validate(&s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cubic spline: malformed coefficient arrays");
  s.b_size = 3;

  /* The interpolation census of the spline against itself is exact. */
  datamunge_algorithms_InterpolationErrorScan scan;
  CHECK_OK(datamunge_algorithms_interpolation_error_scan(spline_cb, &s, spline_cb, &s, q, 3, 0, &scan));
  CHECK(scan.has_samples && scan.max_abs_error == 0 && scan.rms_error == 0 && scan.size == 3);
  datamunge_algorithms_InterpolationErrorScan_free(&scan);
  CHECK_OK(datamunge_algorithms_interpolation_error_scan(spline_cb, &s, square, NULL, q, 3, 0, &scan));
  CHECK(scan.worst_index == 2 && scan.absolute_errors[2] == scan.max_abs_error);
  datamunge_algorithms_InterpolationErrorScan_free(&scan);
  CHECK_STATUS(datamunge_algorithms_interpolation_error_scan(NULL, NULL, square, NULL, q, 3, 0, &scan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "interpolation error: empty callback");
  datamunge_algorithms_CubicSpline_free(&s);

  datamunge_algorithms_NaturalCubicSplineTrace t;
  CHECK_OK(datamunge_algorithms_natural_cubic_spline_trace(xs, 4, ys, 4, 0, &t));
  CHECK(t.interval_count == 3 && t.system_size == 2 && t.eliminations == 1 && t.back_substitutions == 2);
  CHECK(t.diagonal[0] == 4 && t.lower[0] == 0 && t.upper[1] == 0 && t.rhs[0] == -12 && t.rhs[1] == 12);
  CHECK(t.moments[0] == 0 && t.moments[3] == 0 && t.coefficient_intervals == 3);
  datamunge_algorithms_NaturalCubicSplineTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_natural_cubic_spline_trace(xs, 4, ys, 4, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cubic spline: complete knot cap exceeded");

  const double bad[] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_natural_cubic_spline(bad, 2, ys, 2, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cubic spline: knots must increase");
  CHECK_STATUS(datamunge_algorithms_natural_cubic_spline(xs, 3, ys, 4, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cubic spline: mismatched data lengths");
  CHECK_OK(datamunge_algorithms_natural_cubic_spline(xs, 1, ys + 1, 1, &s));
  double v = 0;
  CHECK_OK(datamunge_algorithms_cubic_spline_eval(&s, 42, &v));
  CHECK(v == 1 && s.a_size == 1 && s.b_size == 0);
  datamunge_algorithms_CubicSpline_free(&s);
  return check_finish();
}
