/* C tests for datamunge/stats/response_surface.h. */
#include <datamunge/stats/response_surface.h>

#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* Rotatable CCD in 2 factors: 4 corners, 2 + 4 + 2 further runs, alpha = 4^(1/4). */
  datamunge_stats_CentralCompositeOptions opt = {DATAMUNGE_STATS_AXIAL_DISTANCE_ROTATABLE, 0, NULL, 0, 2, 2};
  datamunge_stats_CentralCompositeDesign d;
  CHECK_OK(datamunge_stats_central_composite_design(2, &opt, &d));
  CHECK(d.run_count == 12 && d.factor_count == 2 && d.factorial_runs == 4);
  CHECK_NEAR(d.alpha, sqrt(2.0), 1e-15);
  CHECK(d.runs[4 * 2] == 0 && d.runs[5 * 2 + 1] == 0);          /* center runs */
  CHECK_NEAR(d.runs[6 * 2], -sqrt(2.0), 1e-15);                 /* first axial run */
  CHECK(d.runs[11 * 2] == 0 && d.runs[11 * 2 + 1] == 0);
  datamunge_stats_CentralCompositeDesign_clear(&d);
  opt.axial = DATAMUNGE_STATS_AXIAL_DISTANCE_CUSTOM;
  opt.alpha = -1;
  CHECK_STATUS(datamunge_stats_central_composite_design(2, &opt, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "central_composite_design: custom alpha must be positive and finite");
  CHECK_STATUS(datamunge_stats_central_composite_design(1, &opt, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "central_composite_design: need 2 to 20 factors");

  /* Box-Behnken in 3 factors: 12 edge midpoints + 3 centers. */
  double* runs = NULL;
  size_t rows = 0;
  CHECK_OK(datamunge_stats_box_behnken_design(3, 3, &runs, &rows));
  CHECK(rows == 15);
  CHECK(runs[0] == -1 && runs[1] == -1 && runs[2] == 0);
  CHECK(runs[14 * 3] == 0);
  datamunge_free(runs);
  CHECK_STATUS(datamunge_stats_box_behnken_design(2, 3, &runs, &rows), DATAMUNGE_INVALID_ARGUMENT);

  /* Exact quadratic y = 5 - (x1 - 1)^2 - 2 (x2 + 0.5)^2 on a 3 x 3 grid: maximum at (1, -0.5), value 5. */
  double x[18], y[9];
  int r = 0;
  for (int a = -1; a <= 1; ++a)
    for (int b = -1; b <= 1; ++b, ++r) {
      x[2 * r] = a;
      x[2 * r + 1] = b;
      y[r] = 5 - (a - 1.0) * (a - 1.0) - 2 * (b + 0.5) * (b + 0.5);
    }
  datamunge_stats_QuadraticSurface s;
  CHECK_OK(datamunge_stats_fit_quadratic_surface(datamunge_cmat_f64_of(x, 9, 2), y, 9, &s));
  CHECK(s.kind == DATAMUNGE_STATS_STATIONARY_KIND_MAXIMUM && s.coefficient_count == 6);
  CHECK_NEAR(s.stationary_point[0], 1.0, 1e-12);
  CHECK_NEAR(s.stationary_point[1], -0.5, 1e-12);
  CHECK_NEAR(s.stationary_response, 5.0, 1e-12);
  CHECK_NEAR(s.r_squared, 1.0, 1e-12);
  CHECK_NEAR(s.eigenvalues[0], -1.0, 1e-12);
  CHECK_NEAR(s.eigenvalues[1], -2.0, 1e-12);
  const double pt[2] = {0, 0};
  double pred = 0;
  CHECK_OK(datamunge_stats_predict_quadratic_surface(s.intercept, s.linear, 2, datamunge_cmat_f64_of(s.quadratic, 2, 2),
                                                     pt, 2, &pred));
  CHECK_NEAR(pred, 5 - 1 - 0.5, 1e-12);
  CHECK_STATUS(datamunge_stats_predict_quadratic_surface(s.intercept, s.linear, 2,
                                                         datamunge_cmat_f64_of(s.quadratic, 2, 2), pt, 1, &pred),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "predict_quadratic_surface: point has the wrong number of factors");
  datamunge_stats_QuadraticSurface_clear(&s);
  CHECK_STATUS(datamunge_stats_fit_quadratic_surface(datamunge_cmat_f64_of(x, 6, 2), y, 6, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_quadratic_surface: need more runs than second-order coefficients");
  return check_finish();
}
