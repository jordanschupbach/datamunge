/** @file proportion_test_test.c
 *  @brief C tests of proportion, binomial, ratio and trend inference. */
#include "../check.h"

#include <datamunge/stats/proportion_test.h>

#include <math.h>

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  datamunge_stats_ProportionDifferenceInterval d;
  datamunge_stats_RiskRatioInterval rr;
  datamunge_stats_PoissonRateInterval pr;
  const size_t succ[] = {1, 3, 6, 9};
  const size_t trials[] = {10, 10, 10, 10};
  const size_t flat[] = {5, 5, 5, 5};

  CHECK_OK(datamunge_stats_proportion_test_one_sample(3, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0, 0.95, &r));
  CHECK_NEAR(r.statistic, 0.04 / 0.025, 1e-12);
  CHECK_NEAR(r.estimate1, 0.3, 1e-15);
  CHECK(r.conf_int_lower < 0.3 && r.conf_int_upper > 0.3);
  CHECK_STR(r.method, "1-sample proportions test");
  CHECK_OK(datamunge_stats_proportion_test_one_sample(3, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_LESS, 1, 0.95, &r));
  CHECK_NEAR(r.statistic, 0.15 * 0.15 / 0.025, 1e-12);
  CHECK_NEAR(r.conf_int_lower, 0.0, 0);
  CHECK_STR(r.method, "1-sample proportions test with continuity correction");
  CHECK_STATUS(datamunge_stats_proportion_test_one_sample(3, 10, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proportion_test: require 0 < null p < 1; use binomial_test for endpoints");

  CHECK_OK(datamunge_stats_proportion_test_two_sample(3, 10, 3, 10, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1, 0.95, &r));
  CHECK_NEAR(r.statistic, 0.0, 0);
  CHECK_NEAR(r.p_value, 1.0, 1e-15);
  CHECK_STR(r.method, "2-sample test for equality of proportions with continuity correction");
  CHECK_STATUS(datamunge_stats_proportion_test_two_sample(3, 0, 3, 10, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proportion_test_two_sample: n1 and n2 must be > 0");

  CHECK_OK(datamunge_stats_binomial_test(0, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r));
  CHECK_NEAR(r.conf_int_lower, 0.0, 0);
  CHECK_NEAR(r.conf_int_upper, 1.0 - pow(0.025, 0.1), 1e-12);
  CHECK_NEAR(r.p_value, 2.0 / 1024.0, 1e-12);
  CHECK_STR(r.method, "Exact binomial test");
  CHECK_STATUS(datamunge_stats_binomial_test(11, 10, 0.5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.95, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "binomial_test: successes must be <= n");

  CHECK_OK(datamunge_stats_newcombe_difference_interval(8, 10, 3, 10, 0.95, &d));
  CHECK_NEAR(d.difference, 0.5, 1e-15);
  CHECK(d.lower < 0.5 && d.upper > 0.5 && d.lower >= -1 && d.upper <= 1);
  CHECK_STATUS(datamunge_stats_newcombe_difference_interval(8, 0, 3, 10, 0.95, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "newcombe_difference_interval: invalid counts");

  CHECK_OK(datamunge_stats_risk_ratio_score_interval(0, 10, 0, 10, 0.95, &rr));
  CHECK(!rr.has_estimate && rr.lower == 0 && isinf(rr.upper));
  CHECK_OK(datamunge_stats_risk_ratio_score_interval(6, 10, 3, 10, 0.95, &rr));
  CHECK(rr.has_estimate);
  CHECK_NEAR(rr.estimate, 2.0, 1e-15);
  CHECK(rr.lower < 2.0 && rr.upper > 2.0 && rr.lower > 0);
  CHECK_OK(datamunge_stats_risk_ratio_score_interval(6, 10, 0, 10, 0.95, &rr));
  CHECK(isinf(rr.upper) && rr.lower > 0);

  CHECK_OK(datamunge_stats_poisson_rate_interval(0, 2.0, 0.95, &pr));
  CHECK(pr.has_estimate && pr.estimate == 0 && pr.lower == 0);
  CHECK_NEAR(pr.upper, -log(0.025) / 2.0, 1e-9);
  CHECK_STATUS(datamunge_stats_poisson_rate_interval(1, 0.0, 0.95, &pr), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Poisson rate interval: exposure must be positive and finite");
  CHECK_OK(datamunge_stats_poisson_rate_ratio_interval(0, 1.0, 0, 1.0, 0.95, &pr));
  CHECK(!pr.has_estimate && isinf(pr.upper));
  CHECK_OK(datamunge_stats_poisson_rate_ratio_interval(10, 1.0, 5, 2.0, 0.95, &pr));
  CHECK_NEAR(pr.estimate, 4.0, 1e-12);
  CHECK(pr.lower < 4.0 && pr.upper > 4.0);

  CHECK_OK(datamunge_stats_cochran_armitage_test(succ, 4, trials, 4, NULL, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.statistic > 3.0);
  CHECK(r.p_value < 0.01);
  CHECK_STR(r.method, "Cochran-Armitage trend test");
  CHECK_OK(datamunge_stats_cochran_armitage_test(flat, 4, trials, 4, NULL, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 0.0, 1e-15);
  CHECK_STATUS(datamunge_stats_cochran_armitage_test(succ, 3, trials, 4, NULL, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cochran_armitage_test: mismatched inputs or too few groups");
  CHECK_STATUS(datamunge_stats_cochran_armitage_test(trials, 4, trials, 4, NULL, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cochran_armitage_test: outcomes must vary");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
