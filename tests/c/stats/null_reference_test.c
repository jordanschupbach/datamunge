/* C tests for datamunge/stats/null_reference.h. */
#include <datamunge/stats/null_reference.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_NullReference r;
  double v = 0, lo = 0, hi = 0;
  datamunge_stats_null_reference_standard_normal(&r);
  CHECK_OK(datamunge_stats_reference_p_value(&r, 1.959963984540054, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &v));
  CHECK_NEAR(v, .05, 1e-12);
  CHECK_OK(datamunge_stats_reference_critical_values(&r, .05, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &lo, &hi));
  CHECK_NEAR(hi, 1.959963984540054, 1e-9);
  CHECK_NEAR(lo, -hi, 1e-12);
  CHECK_OK(datamunge_stats_reference_critical_values(&r, .05, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &lo, &hi));
  CHECK(lo == -INFINITY && fabs(hi - 1.6448536269514722) < 1e-9);

  CHECK_OK(datamunge_stats_null_reference_chi_squared(2, &r));
  CHECK(!r.symmetric);
  CHECK_OK(datamunge_stats_null_reference_upper_tail(&r, 2, &v));
  CHECK_NEAR(v, exp(-1.0), 1e-14); /* chi^2_2 survival is exp(-x/2) */
  CHECK_OK(datamunge_stats_null_reference_cdf(&r, -1, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_stats_reference_p_value(&r, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &v));
  CHECK_NEAR(v, exp(-1.0), 1e-14);

  CHECK_STATUS(datamunge_stats_null_reference_t(0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NullReference::t: degrees of freedom must be positive");
  CHECK_STATUS(datamunge_stats_null_reference_f(1, INFINITY, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NullReference::f: degrees of freedom must be positive");

  /* Signed rank n = 3: V uniform-ish on 0..6 with counts 1,1,1,2,1,1,1 over 8. */
  CHECK_OK(datamunge_stats_null_reference_signed_rank(3, &r));
  CHECK(r.support_size == 7 && r.mass[3] == .25 && r.mass[0] == .125);
  CHECK_OK(datamunge_stats_null_reference_cdf(&r, 1, &v));
  CHECK(v == .25);
  CHECK_OK(datamunge_stats_null_reference_density(&r, 3, &v));
  CHECK(v == .25);
  CHECK_OK(datamunge_stats_reference_critical_values(&r, .25, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &lo, &hi));
  CHECK(lo == 0 && hi == 6);
  datamunge_stats_NullReference_clear(&r);
  CHECK(r.support == NULL);
  CHECK_STATUS(datamunge_stats_null_reference_signed_rank(0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NullReference::signed_rank: n must be 1 to 1000");

  /* Rank sum m = n = 2: U on 0..4 with probabilities 1,1,2,1,1 over 6. */
  CHECK_OK(datamunge_stats_null_reference_rank_sum(2, 2, &r));
  CHECK(r.support_size == 5);
  CHECK_NEAR(r.mass[2], 1.0 / 3, 1e-15);
  CHECK_NEAR(r.mass[0], 1.0 / 6, 1e-15);
  CHECK_OK(datamunge_stats_reference_p_value(&r, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &v));
  CHECK_NEAR(v, 1.0 / 3, 1e-15);
  CHECK_STATUS(datamunge_stats_reference_p_value(&r, NAN, DATAMUNGE_STATS_ALTERNATIVE_LESS, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reference_p_value: statistic must be finite");
  CHECK_STATUS(datamunge_stats_reference_critical_values(&r, 1, DATAMUNGE_STATS_ALTERNATIVE_LESS, &lo, &hi), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_NullReference_clear(&r);
  CHECK_STATUS(datamunge_stats_null_reference_rank_sum(1, 300000, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* A hand-made discrete reference must have a mass for every support point. */
  const double sup[] = {0, 1}, mass[] = {.5};
  datamunge_stats_NullReference bad = {DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE, 0, 0, sup, 2, mass, 1, 1};
  CHECK_STATUS(datamunge_stats_null_reference_cdf(&bad, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NullReference: mass must have an entry per support point");
  return check_finish();
}
