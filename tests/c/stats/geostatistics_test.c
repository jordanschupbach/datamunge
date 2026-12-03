/** @file geostatistics_test.c
 *  @brief C tests for stats/geostatistics.h: variograms, model values, fits and kriging. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/geostatistics.h>

#include "../check.h"

#include <math.h>

static void test_empirical_variogram(void) {
  const double xy[] = {0, 0, 1, 0, 3, 0};
  const double z[] = {1, 2, 4};
  const double bounds[] = {0, 1, 2, 3};
  datamunge_stats_VariogramOptions o = datamunge_stats_VariogramOptions_default();
  CHECK(isnan(o.cutoff) && isnan(o.width) && isnan(o.angular_tolerance) && !o.cressie);
  o.boundaries = bounds;
  o.boundary_count = 4;
  datamunge_stats_VariogramBin* bins = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_empirical_variogram(datamunge_cmat_f64_of(xy, 3, 2), z, 3, &o, &bins, &count));
  CHECK(count == 3);
  if (count == 3) {
    CHECK_NEAR(bins[0].gamma, 0.5, 1e-15);
    CHECK_NEAR(bins[1].gamma, 2.0, 1e-15);
    CHECK_NEAR(bins[2].gamma, 4.5, 1e-15);
    CHECK(bins[0].pairs == 1 && bins[0].distance == 1 && isnan(bins[0].direction));
    CHECK(bins[2].lower == 2 && bins[2].upper == 3);
  }
  datamunge_free(bins);

  /* Directional: east-west pairs only at 90 degrees. */
  const double dirs[] = {90};
  o.directions = dirs;
  o.direction_count = 1;
  o.angular_tolerance = 10;
  CHECK_OK(datamunge_stats_empirical_variogram(datamunge_cmat_f64_of(xy, 3, 2), z, 3, &o, &bins, &count));
  CHECK(count == 3 && bins[0].direction == 90);
  datamunge_free(bins);
  o.directions = NULL;
  o.direction_count = 0;

  CHECK_STATUS(datamunge_stats_empirical_variogram(datamunge_cmat_f64_of(xy, 3, 2), z, 2, &o, &bins, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical_variogram: need at least two located values");
  const double bad_bounds[] = {0, 2, 1};
  o.boundaries = bad_bounds;
  o.boundary_count = 3;
  CHECK_STATUS(datamunge_stats_empirical_variogram(datamunge_cmat_f64_of(xy, 3, 2), z, 3, &o, &bins, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical_variogram: boundaries must increase");
  o.boundaries = NULL;
  o.boundary_count = 0;
  o.cutoff = -1;
  CHECK_STATUS(datamunge_stats_empirical_variogram(datamunge_cmat_f64_of(xy, 3, 2), z, 3, &o, &bins, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical_variogram: cutoff and width must be positive");
}

static void test_models(void) {
  datamunge_stats_VariogramModel m = datamunge_stats_VariogramModel_default();
  CHECK(m.kind == DATAMUNGE_STATS_VARIOGRAM_SPHERICAL && m.partial_sill == 1 && m.range == 1 && m.kappa == 0.5);
  m.nugget = 0.1;
  m.range = 5;
  double v = 0;
  CHECK_OK(datamunge_stats_variogram_model_covariance(&m, 0, &v));
  CHECK_NEAR(v, 1.1, 1e-15);
  CHECK_OK(datamunge_stats_variogram_model_covariance(&m, 6, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_stats_variogram_model_value(&m, 0, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_stats_variogram_model_value(&m, 2.5, &v));
  CHECK_NEAR(v, 0.1 + 1.5 * 0.5 - 0.5 * 0.125, 1e-15);

  m.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL;
  m.nugget = 0.2;
  m.range = 300;
  CHECK_OK(datamunge_stats_variogram_model_value(&m, 300, &v));
  CHECK_NEAR(v, 0.2 + 1 - exp(-1.0), 1e-15);

  /* Matern with kappa 0.5 is exponential; kappa 1.5 has (1 + u) e^{-u}. */
  datamunge_stats_VariogramModel mat = m;
  mat.kind = DATAMUNGE_STATS_VARIOGRAM_MATERN;
  mat.nugget = 0;
  mat.range = 2;
  for (double h = 0.01; h < 40; h *= 1.7) {
    double a = 0;
    mat.kappa = 0.5;
    CHECK_OK(datamunge_stats_variogram_model_covariance(&mat, h, &a));
    CHECK_NEAR(a, exp(-h / 2), 1e-14);
    mat.kappa = 1.5;
    CHECK_OK(datamunge_stats_variogram_model_covariance(&mat, h, &a));
    CHECK_NEAR(a, (1 + h / 2) * exp(-h / 2), 1e-14);
    mat.kappa = 2.5;
    CHECK_OK(datamunge_stats_variogram_model_covariance(&mat, h, &a));
    const double u = h / 2;
    CHECK_NEAR(a, (1 + u + u * u / 3) * exp(-u), 1e-14);
  }

  m.range = 0;
  CHECK_STATUS(datamunge_stats_variogram_model_value(&m, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variogram model: need nonnegative sills, a positive range and kappa");
  m.range = 1;
  CHECK_STATUS(datamunge_stats_variogram_model_value(&m, -1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variogram_model_value: lag must be nonnegative");
  CHECK_STATUS(datamunge_stats_variogram_model_covariance(&m, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variogram_model_covariance: lag must be nonnegative");
}

static void test_fit(void) {
  datamunge_stats_VariogramModel truth = datamunge_stats_VariogramModel_default();
  truth.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL;
  truth.nugget = 0.1;
  truth.range = 3;
  datamunge_stats_VariogramBin bins[10];
  size_t nb = 0;
  for (double h = 0.5; h < 10; h += 1) {
    datamunge_stats_VariogramBin b = {0};
    b.distance = h;
    CHECK_OK(datamunge_stats_variogram_model_value(&truth, h, &b.gamma));
    b.pairs = 50;
    bins[nb++] = b;
  }
  datamunge_stats_VariogramModel init = datamunge_stats_VariogramModel_default();
  init.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL;
  datamunge_stats_VariogramFitOptions o = datamunge_stats_VariogramFitOptions_default();
  CHECK(o.weighting == DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS_OVER_DISTANCE_SQUARED && o.max_iterations == 100);
  datamunge_stats_VariogramFit f;
  CHECK_OK(datamunge_stats_fit_variogram(bins, nb, &init, &o, &f));
  CHECK_NEAR(f.model.nugget, 0.1, 1e-6);
  CHECK_NEAR(f.model.partial_sill, 1, 1e-6);
  CHECK_NEAR(f.model.range, 3, 1e-5);
  CHECK(f.iterations == 1 && f.converged);
  o.weighting = DATAMUNGE_STATS_VARIOGRAM_WEIGHT_CRESSIE;
  CHECK_OK(datamunge_stats_fit_variogram(bins, nb, &init, &o, &f));
  CHECK_NEAR(f.model.range, 3, 1e-5);
  CHECK(f.converged && f.iterations >= 2);

  CHECK_STATUS(datamunge_stats_fit_variogram(bins, 1, &init, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_variogram: need at least two bins");
  bins[3].pairs = 0;
  CHECK_STATUS(datamunge_stats_fit_variogram(bins, nb, &init, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_variogram: bins need positive distances, finite gamma and pairs");
}

static void test_kriging(void) {
  datamunge_stats_VariogramModel m = datamunge_stats_VariogramModel_default();
  m.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL;
  const datamunge_stats_KrigingOptions o = datamunge_stats_KrigingOptions_default();
  CHECK(o.max_neighbours == 0 && isinf(o.max_distance));
  datamunge_stats_KrigingResult r;

  /* Simple kriging far from the data returns the mean. */
  const double xy2[] = {0, 10}, far[] = {100}, z2[] = {3, 5};
  CHECK_OK(datamunge_stats_simple_kriging(datamunge_cmat_f64_of(xy2, 2, 1), z2, 2, datamunge_cmat_f64_of(far, 1, 1),
                                          &m, 1, &o, &r));
  CHECK(r.count == 1 && r.trend_count == 0 && r.trend_coefficients == NULL);
  CHECK_NEAR(r.prediction[0], 1, 1e-12);
  CHECK_NEAR(r.variance[0], 1, 1e-12);
  datamunge_stats_KrigingResult_clear(&r);

  /* Ordinary kriging interpolates exactly. */
  const double xy3[] = {0, 1, 2}, z3[] = {4, 7, 5}, t1[] = {1};
  CHECK_OK(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(xy3, 3, 1), z3, 3, datamunge_cmat_f64_of(t1, 1, 1),
                                            &m, &o, &r));
  CHECK_NEAR(r.prediction[0], 7, 1e-12);
  CHECK_NEAR(r.variance[0], 0, 1e-12);
  CHECK(r.trend_count == 1);
  datamunge_stats_KrigingResult_clear(&r);

  /* Universal kriging reproduces a linear trend. */
  const double xy4[] = {0, 1, 2, 3}, x4[] = {1, 0, 1, 1, 1, 2, 1, 3}, z4[] = {1, 3, 5, 7}, t10[] = {10},
               tx[] = {1, 10};
  m.range = 0.5;
  CHECK_OK(datamunge_stats_universal_kriging(datamunge_cmat_f64_of(xy4, 4, 1), z4, 4, datamunge_cmat_f64_of(x4, 4, 2),
                                             datamunge_cmat_f64_of(t10, 1, 1), datamunge_cmat_f64_of(tx, 1, 2), &m,
                                             &o, &r));
  CHECK_NEAR(r.prediction[0], 21, 1e-9);
  CHECK(r.trend_count == 2);
  if (r.trend_count == 2) {
    CHECK_NEAR(r.trend_coefficients[0], 1, 1e-9);
    CHECK_NEAR(r.trend_coefficients[1], 2, 1e-9);
  }
  datamunge_stats_KrigingResult_clear(&r);
  CHECK_STATUS(datamunge_stats_universal_kriging(datamunge_cmat_f64_of(xy4, 4, 1), z4, 4,
                                                 datamunge_cmat_f64_of(x4, 4, 0), datamunge_cmat_f64_of(t10, 1, 1),
                                                 datamunge_cmat_f64_of(tx, 1, 0), &m, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "universal_kriging: the trend needs at least one column");

  /* Local neighbourhood: one nearest neighbour reproduces it. */
  datamunge_stats_KrigingOptions local = o;
  local.max_neighbours = 1;
  const double t2[] = {2.9};
  CHECK_OK(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(xy4, 4, 1), z4, 4, datamunge_cmat_f64_of(t2, 1, 1),
                                            &m, &local, &r));
  CHECK_NEAR(r.prediction[0], 7, 1e-12);
  datamunge_stats_KrigingResult_clear(&r);
  local.max_neighbours = 0;
  local.max_distance = 0.01;
  CHECK_OK(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(xy4, 4, 1), z4, 4, datamunge_cmat_f64_of(t10, 1, 1),
                                            &m, &local, &r));
  CHECK(isnan(r.prediction[0]) && isnan(r.variance[0]));
  datamunge_stats_KrigingResult_clear(&r);

  /* Errors. */
  const double dup[] = {0, 0, 1};
  CHECK_STATUS(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(dup, 3, 1), z3, 3,
                                                datamunge_cmat_f64_of(t1, 1, 1), &m, &o, &r),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "kriging: covariance matrix is not positive definite (duplicate locations?)");
  CHECK_STATUS(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(xy3, 3, 1), z3, 2,
                                                datamunge_cmat_f64_of(t1, 1, 1), &m, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kriging: observations, values and targets must match");
  CHECK_STATUS(datamunge_stats_simple_kriging(datamunge_cmat_f64_of(xy3, 3, 1), z3, 3,
                                              datamunge_cmat_f64_of(t1, 1, 1), &m, NAN, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kriging: inputs must be finite");
  local.max_distance = 0;
  CHECK_STATUS(datamunge_stats_ordinary_kriging(datamunge_cmat_f64_of(xy3, 3, 1), z3, 3,
                                                datamunge_cmat_f64_of(t1, 1, 1), &m, &local, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kriging: max_distance must be positive");
}

static void test_cross_validation(void) {
  datamunge_stats_VariogramModel m = datamunge_stats_VariogramModel_default();
  m.kind = DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL;
  m.range = 2;
  const datamunge_stats_KrigingOptions o = datamunge_stats_KrigingOptions_default();
  const double xy[] = {0, 1, 2, 3}, z[] = {1, 2, 2, 3};
  datamunge_stats_KrigingCrossValidation cv;
  CHECK_OK(datamunge_stats_kriging_cross_validation(datamunge_cmat_f64_of(xy, 4, 1), z, 4, &m,
                                                    datamunge_cmat_f64_of(NULL, 0, 0), &o, &cv));
  CHECK(cv.count == 4);
  double me = 0, mse = 0;
  for (size_t i = 0; i < cv.count; ++i) {
    CHECK_NEAR(cv.residual[i], z[i] - cv.prediction[i], 0);
    CHECK_NEAR(cv.zscore[i], cv.residual[i] / sqrt(cv.variance[i]), 0);
    me += cv.residual[i];
    mse += cv.residual[i] * cv.residual[i];
  }
  CHECK_NEAR(cv.mean_error, me / 4, 1e-15);
  CHECK_NEAR(cv.rmse, sqrt(mse / 4), 1e-15);
  datamunge_stats_KrigingCrossValidation_clear(&cv);
  CHECK(cv.prediction == NULL);
  CHECK_STATUS(datamunge_stats_kriging_cross_validation(datamunge_cmat_f64_of(xy, 2, 1), z, 2, &m,
                                                        datamunge_cmat_f64_of(NULL, 0, 0), &o, &cv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kriging_cross_validation: need three or more observations");
  CHECK_STATUS(datamunge_stats_kriging_cross_validation(datamunge_cmat_f64_of(xy, 4, 1), z, 4, &m,
                                                        datamunge_cmat_f64_of(xy, 3, 1), &o, &cv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kriging_cross_validation: trend rows must match the observations");
}

static void test_grid(void) {
  const double x[] = {0, 1}, y[] = {5, 6, 7};
  double g[12];
  CHECK_OK(datamunge_stats_grid_coordinates(x, 2, y, 3, datamunge_mat_f64_of(g, 6, 2)));
  CHECK(g[8] == 1 && g[9] == 6);
  CHECK(g[0] == 0 && g[1] == 5 && g[10] == 1 && g[11] == 7);
  CHECK_STATUS(datamunge_stats_grid_coordinates(x, 0, y, 3, datamunge_mat_f64_of(g, 0, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "grid_coordinates: empty grid");
  CHECK_STATUS(datamunge_stats_grid_coordinates(x, 2, y, 3, datamunge_mat_f64_of(g, 5, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  test_empirical_variogram();
  test_models();
  test_fit();
  test_kriging();
  test_cross_validation();
  test_grid();
  return check_finish();
}
