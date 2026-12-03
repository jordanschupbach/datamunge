/** @file graphical_lasso_test.c
 *  @brief The C graphical lasso: diagonal screening, zero penalty inverse, a penalized fit and errors. */
#include <datamunge/stats/graphical_lasso.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_stats_GraphicalLassoOptions o = datamunge_stats_graphical_lasso_defaults();
  CHECK(o.max_iterations == 2000 && o.tolerance == 1e-8);
  /* Correlation 0.5 below the penalty: two components, diagonal precision 1/variance. */
  const double s1[] = {4, 1, 1, 1};
  datamunge_cmat_f64 v1 = {s1, 2, 2, 2, 1};
  datamunge_stats_GraphicalLassoResult r;
  CHECK_OK(datamunge_stats_graphical_lasso(v1, 2.0, &o, &r));
  CHECK(r.edge_count == 0 && r.precision[1] == 0);
  CHECK_NEAR(r.precision[0], 0.25, 1e-15);
  CHECK_NEAR(r.precision[3], 1.0, 1e-15);
  CHECK(r.converged);
  datamunge_stats_GraphicalLassoResult_free(&r);

  /* Zero penalty: the exact inverse [[1, -0.5], [-0.5, 1]] / 0.75 of [[1, .5], [.5, 1]]. */
  const double s2[] = {1, 0.5, 0.5, 1};
  datamunge_cmat_f64 v2 = {s2, 2, 2, 2, 1};
  CHECK_OK(datamunge_stats_graphical_lasso(v2, 0.0, &o, &r));
  CHECK_NEAR(r.precision[0], 4.0 / 3.0, 1e-12);
  CHECK_NEAR(r.precision[1], -2.0 / 3.0, 1e-12);
  CHECK(r.edge_count == 1 && r.edges[0].first == 0 && r.edges[0].second == 1);
  CHECK_NEAR(r.edges[0].partial_correlation, 0.5, 1e-12);
  datamunge_stats_GraphicalLassoResult_free(&r);

  /* Penalty 0.1: soft-thresholded covariance 0.4 on the off-diagonal (2 x 2 closed form). */
  CHECK_OK(datamunge_stats_graphical_lasso(v2, 0.1, &o, &r));
  CHECK(r.converged);
  CHECK_NEAR(r.covariance[1], 0.4, 1e-7);
  CHECK_NEAR(r.covariance[0], 1.0, 1e-7);
  datamunge_stats_GraphicalLassoResult_free(&r);

  const double obs[] = {1, 2, 2, 1, 3, 5, 4, 3};
  datamunge_cmat_f64 ov = {obs, 4, 2, 2, 1};
  CHECK_OK(datamunge_stats_fit_graphical_lasso(ov, 0.01, &o, &r));
  CHECK(r.p == 2);
  datamunge_stats_GraphicalLassoResult_free(&r);

  const double asym[] = {1, 0.5, 0.4, 1};
  datamunge_cmat_f64 av = {asym, 2, 2, 2, 1};
  CHECK_STATUS(datamunge_stats_graphical_lasso(av, 0.1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "graphical lasso: covariance must be symmetric");
  const double indef[] = {1, 2, 2, 1};
  datamunge_cmat_f64 iv = {indef, 2, 2, 2, 1};
  CHECK_STATUS(datamunge_stats_graphical_lasso(iv, 0.1, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "graphical lasso: empirical covariance is indefinite");
  CHECK_STATUS(datamunge_stats_graphical_lasso(v2, -1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
