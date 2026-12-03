/* C tests for the private src/datamunge/stats/empirical_covariance.h. */
#include "../../../src/datamunge/stats/empirical_covariance.h"

#include "../check.h"

#include <math.h>

int main(void) {
  /* Two columns: x = 1..4, y = 2x. Covariance (divisor n): var(x) = 1.25. */
  const double obs[] = {1, 2, 2, 4, 3, 6, 4, 8};
  datamunge_stats_EmpiricalCovariance c;
  CHECK_OK(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(obs, 4, 2), 0, &c));
  CHECK(c.rows == 4 && c.cols == 2);
  CHECK(c.location[0] == 2.5 && c.location[1] == 5.0);
  /* Peak |centered| value is 3 (column y): scale 3. */
  CHECK(c.scale == 3.0L);
  const double s2 = (double)(c.scale * c.scale);
  CHECK_NEAR((double)c.covariance[0] * s2, 1.25, 1e-15);
  CHECK_NEAR((double)c.covariance[1] * s2, 2.5, 1e-15);
  CHECK(c.covariance[1] == c.covariance[2]);
  CHECK_NEAR((double)c.covariance[3] * s2, 5.0, 1e-15);
  datamunge_stats_EmpiricalCovariance_clear(&c);
  CHECK(c.data == NULL && c.covariance == NULL && c.location == NULL);
  /* Assumed centered: no location; a single row is allowed. */
  CHECK_OK(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(obs, 1, 2), 1, &c));
  CHECK(c.location[0] == 0.0 && c.scale == 2.0L);
  CHECK(c.covariance[0] == 0.25L && c.covariance[3] == 1.0L);
  datamunge_stats_EmpiricalCovariance_clear(&c);
  /* All-zero data keeps scale one. */
  const double zero[] = {0, 0, 0};
  CHECK_OK(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(zero, 3, 1), 0, &c));
  CHECK(c.scale == 1.0L && c.covariance[0] == 0.0L);
  datamunge_stats_EmpiricalCovariance_clear(&c);
  datamunge_stats_EmpiricalCovariance_clear(NULL);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(obs, 1, 2), 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "empirical covariance: invalid or insufficient data");
  const double bad[] = {1, NAN};
  CHECK_STATUS(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(bad, 2, 1), 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_empirical_covariance(datamunge_cmat_f64_of(obs, 4, 0), 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
