/** @file group_lasso_test.c
 *  @brief C tests of the sparse group lasso path. */
#include "../check.h"

#include <datamunge/stats/group_lasso.h>

#include <math.h>

int main(void) {
  double x[16 * 4], y[16], pred[16];
  const size_t groups[] = {7, 3, 7, 3};
  const double lambdas[] = {1e3, 0.0};
  datamunge_stats_GroupLassoOptions o = datamunge_stats_GroupLassoOptions_default();
  datamunge_stats_GroupLassoPath path = {0};
  size_t i, k;
  for (i = 0; i < 16; ++i) {
    for (k = 0; k < 4; ++k) x[i * 4 + k] = (double)((i >> k) & 1);
    y[i] = 2.0 + 1.5 * x[i * 4 + 0] - 0.5 * x[i * 4 + 2];
  }
  CHECK(o.path_length == 40 && o.standardize == 1 && o.lambda_min_ratio == .01);

  o.lambdas = lambdas;
  o.lambda_count = 2;
  CHECK_OK(datamunge_stats_group_lasso_path(datamunge_cmat_f64_of(x, 16, 4), y, 16, groups, 4, &o, &path));
  CHECK(path.count == 2);
  CHECK_NEAR(path.fits[0].lambda, 1e3, 0);
  CHECK(path.fits[0].active_group_count == 0);
  CHECK_NEAR(path.fits[0].coefficients[0], 0.0, 0);
  CHECK_NEAR(path.fits[0].intercept, 2.0 + 0.75 - 0.25, 1e-12);
  CHECK(path.fits[1].converged);
  CHECK_NEAR(path.fits[1].coefficients[0], 1.5, 1e-6);
  CHECK_NEAR(path.fits[1].coefficients[2], -0.5, 1e-6);
  CHECK_NEAR(path.fits[1].coefficients[1], 0.0, 1e-6);
  CHECK(path.fits[1].active_group_count >= 1 && path.fits[1].active_groups[path.fits[1].active_group_count - 1] == 7);
  CHECK_OK(datamunge_stats_group_lasso_predict(datamunge_cmat_f64_of(x, 16, 4), path.fits[1].coefficients, 4,
                                               path.fits[1].intercept, pred));
  CHECK_NEAR(pred[1], 3.5, 1e-5);
  datamunge_stats_GroupLassoPath_clear(&path);
  CHECK(path.fits == NULL && path.count == 0);

  o = datamunge_stats_GroupLassoOptions_default();
  o.path_length = 5;
  o.alpha = 0.5;
  CHECK_OK(datamunge_stats_group_lasso_path(datamunge_cmat_f64_of(x, 16, 4), y, 16, groups, 4, &o, &path));
  CHECK(path.count == 5);
  CHECK(path.fits[0].active_group_count == 0);
  for (i = 1; i < path.count; ++i) CHECK(path.fits[i].lambda < path.fits[i - 1].lambda);
  CHECK_NEAR(path.fits[4].lambda, path.fits[0].lambda * 0.01, 1e-12 * path.fits[0].lambda);
  datamunge_stats_GroupLassoPath_clear(&path);

  {
    const double w[] = {1.0};
    o.group_weights = w;
    o.group_weight_count = 1;
    CHECK_STATUS(datamunge_stats_group_lasso_path(datamunge_cmat_f64_of(x, 16, 4), y, 16, groups, 4, &o, &path),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "group lasso: expected one penalty weight per distinct group");
  }
  o = datamunge_stats_GroupLassoOptions_default();
  o.alpha = 2;
  CHECK_STATUS(datamunge_stats_group_lasso_path(datamunge_cmat_f64_of(x, 16, 4), y, 16, groups, 4, &o, &path),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "group lasso: invalid data or path controls");
  CHECK(path.fits == NULL);
  datamunge_stats_GroupLassoPath_clear(NULL);
  return check_finish();
}
