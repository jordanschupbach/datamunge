/* C tests for stats/kernel_density.h. */
#include <datamunge/stats/kernel_density.h>

#include "../check.h"

int main(void) {
  const double one[1] = {0.0};
  const double s[8] = {-1.2, -0.4, 0.1, 0.3, 0.9, 1.5, 2.2, 3.0};
  const double pos[3] = {0.0, 0.5, 1.0};
  const double flat[3] = {2, 2, 2};
  const double range[2] = {0.1, 2.0};
  const double bad_range[2] = {2.0, 1.0};
  const datamunge_stats_KdeBoundary lower = {0.0, 1};
  const datamunge_stats_KdeBoundary inside = {0.2, 1};
  double v, w;
  datamunge_stats_KdeLscvResult r;

  /* One center: the N(0, h^2) density and probabilities. */
  CHECK_OK(datamunge_stats_gaussian_kde_check(one, 1, 2.0, NULL));
  CHECK_OK(datamunge_stats_gaussian_kde_density(one, 1, 2.0, NULL, 0.0, &v));
  CHECK_NEAR(v, 1.0 / (2.0 * sqrt(2.0 * 3.14159265358979323846)), 1e-15);
  CHECK_OK(datamunge_stats_gaussian_kde_probability(one, 1, 2.0, NULL, -2.0, 2.0, &v));
  CHECK_NEAR(v, erf(1.0 / sqrt(2.0)), 1e-14);
  CHECK_OK(datamunge_stats_gaussian_kde_density(one, 1, 2.0, NULL, INFINITY, &v));
  CHECK(v == 0);
  /* Reflection at 0 doubles the density on the support and puts all mass there. */
  CHECK_OK(datamunge_stats_gaussian_kde_check(one, 1, 1.0, &lower));
  CHECK_OK(datamunge_stats_gaussian_kde_density(one, 1, 1.0, &lower, 0.5, &v));
  CHECK_OK(datamunge_stats_gaussian_kde_density(one, 1, 1.0, NULL, 0.5, &w));
  CHECK_NEAR(v, 2 * w, 1e-15);
  CHECK_OK(datamunge_stats_gaussian_kde_probability(one, 1, 1.0, &lower, -INFINITY, INFINITY, &v));
  CHECK_NEAR(v, 1.0, 1e-15);
  CHECK_OK(datamunge_stats_gaussian_kde_density(one, 1, 1.0, &lower, -0.5, &v));
  CHECK(v == 0);

  CHECK_STATUS(datamunge_stats_gaussian_kde_check(one, 1, 0.0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kernel density: bandwidth must be positive and finite");
  CHECK_STATUS(datamunge_stats_gaussian_kde_check(pos, 3, 1.0, &inside), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kernel density: observation outside the support");
  CHECK_STATUS(datamunge_stats_gaussian_kde_density(one, 1, 1.0, NULL, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kernel density: invalid coordinate");
  CHECK_STATUS(datamunge_stats_gaussian_kde_probability(one, 1, 1.0, NULL, 1, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kernel density: invalid interval");

  CHECK_OK(datamunge_stats_kde_sheather_jones_bandwidth(s, 8, &v));
  CHECK(v > 0.1 && v < 3.0);
  CHECK_STATUS(datamunge_stats_kde_sheather_jones_bandwidth(flat, 3, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_kde_lscv_bandwidth(s, 8, NULL, &r));
  CHECK(r.bandwidth > 0 && isfinite(r.objective));
  CHECK_OK(datamunge_stats_kde_lscv_bandwidth(s, 8, range, &r));
  CHECK(r.bandwidth >= 0.1 && r.bandwidth <= 2.0);
  CHECK_STATUS(datamunge_stats_kde_lscv_bandwidth(s, 8, bad_range, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LSCV bandwidth: require positive finite ordered endpoints");
  CHECK_STATUS(datamunge_stats_kde_lscv_bandwidth(flat, 3, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
