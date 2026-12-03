/* C tests for datamunge/stats/discovery_bounds.h. */
#include <datamunge/stats/discovery_bounds.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Storey: lambda = 0 keeps BH (null fraction one). */
  const double p[] = {.01, .03, .9};
  const double t0[] = {0.0, .5};
  double frac[2], q[6];
  CHECK_OK(datamunge_stats_storey_qvalues(p, 3, t0, 2, 1, frac, q));
  CHECK(frac[0] == 1.0);
  CHECK_NEAR(q[0], .03, 1e-15); /* BH: 3 * .01 / 1 -> min with .045 */
  CHECK_NEAR(q[1], .045, 1e-15);
  CHECK_NEAR(q[2], .9, 1e-15);
  /* lambda = .5: one p-value above, (1 + 1) / (3 * .5) > 1 -> capped. */
  CHECK(frac[1] == 1.0);
  CHECK_OK(datamunge_stats_storey_qvalues(p, 3, t0 + 1, 1, 0, frac, q));
  CHECK_NEAR(frac[0], 1.0 / 1.5, 1e-15);
  CHECK_NEAR(q[0], .03 / 1.5, 1e-15);

  const double bad[] = {.1, 1.5};
  CHECK_STATUS(datamunge_stats_storey_qvalues(bad, 2, t0, 1, 1, frac, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discovery inference: p-values must be in [0,1]");
  CHECK_STATUS(datamunge_stats_storey_qvalues(p, 0, t0, 1, 1, frac, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Storey q-values: p-values and thresholds must be nonempty");
  const double t1[] = {1.0};
  CHECK_STATUS(datamunge_stats_storey_qvalues(p, 3, t1, 1, 1, frac, q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Storey q-values: threshold must be in [0,1)");

  /* Simes: all p-values tiny -> every hypothesis in a subset is a discovery. */
  const double sp[] = {.001, .002, .003, .8};
  datamunge_stats_SimesDiscoveryBounds b;
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_init(sp, 4, .05, &b));
  CHECK(b.nonrejected_size == 1);
  size_t out = 99;
  const size_t all[] = {3, 0, 1, 2};
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, all, 4, &out));
  CHECK(out == 3);
  const size_t one[] = {3};
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, one, 1, &out));
  CHECK(out == 0);
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, NULL, 0, &out));
  CHECK(out == 0);
  const size_t dup[] = {1, 1};
  CHECK_STATUS(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, dup, 2, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Simes discovery bounds: invalid subset indices");
  const size_t far[] = {4};
  CHECK_STATUS(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, far, 1, &out), DATAMUNGE_INVALID_ARGUMENT);
  /* Large p-values: nothing rejected, bound zero. */
  const double big[] = {.5, .6, .7};
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_init(big, 3, .05, &b));
  CHECK(b.nonrejected_size == 3);
  const size_t s3[] = {0, 1, 2};
  CHECK_OK(datamunge_stats_SimesDiscoveryBounds_lower_bound(&b, s3, 3, &out));
  CHECK(out == 0);
  CHECK_STATUS(datamunge_stats_SimesDiscoveryBounds_init(big, 3, 1.0, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Simes discovery bounds: alpha must be in (0,1)");
  return check_finish();
}
