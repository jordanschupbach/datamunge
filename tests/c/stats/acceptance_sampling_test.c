/* C tests for datamunge/stats/acceptance_sampling.h. */
#include <datamunge/stats/acceptance_sampling.h>

#include "../check.h"

int main(void) {
  datamunge_stats_SamplingOptions o = datamunge_stats_sampling_options_default();
  CHECK(o.model == DATAMUNGE_STATS_SAMPLING_BINOMIAL && o.lot_size == 0 && o.max_sample == 1000000);
  datamunge_stats_AttributePlan plan = {10, 0};
  double pa = 0;
  /* Binomial c = 0: Pa = (1 - p)^n. */
  CHECK_OK(datamunge_stats_acceptance_probability(plan, 0.1, &o, &pa));
  CHECK_NEAR(pa, pow(0.9, 10), 1e-12);
  CHECK_OK(datamunge_stats_acceptance_probability(plan, 0.0, &o, &pa));
  CHECK(pa == 1.0);
  /* Poisson c = 1: e^-m (1 + m). */
  o.model = DATAMUNGE_STATS_SAMPLING_POISSON;
  plan.c = 1;
  CHECK_OK(datamunge_stats_acceptance_probability(plan, 0.2, &o, &pa));
  CHECK_NEAR(pa, exp(-2.0) * 3.0, 1e-12);
  /* Hypergeometric: N = 10, D = 2, n = 2, c = 0: C(8,2)/C(10,2) = 28/45. */
  o.model = DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC;
  o.lot_size = 10;
  plan.n = 2;
  plan.c = 0;
  CHECK_OK(datamunge_stats_acceptance_probability(plan, 0.2, &o, &pa));
  CHECK_NEAR(pa, 28.0 / 45.0, 1e-12);
  plan.n = 11;
  CHECK_STATUS(datamunge_stats_acceptance_probability(plan, 0.2, &o, &pa), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acceptance_probability: lot size must be at least n");
  plan.n = 0;
  CHECK_STATUS(datamunge_stats_acceptance_probability(plan, 0.2, &o, &pa), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acceptance_probability: n must be positive");
  o = datamunge_stats_sampling_options_default();
  plan.n = 5;
  CHECK_STATUS(datamunge_stats_acceptance_probability(plan, 1.5, &o, &pa), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acceptance_probability: quality out of range");

  /* Plan search: the plan meets both risks. */
  datamunge_stats_AttributePlan found = {0, 0};
  CHECK_OK(datamunge_stats_find_attribute_plan(0.01, 0.05, 0.08, 0.10, &o, &found));
  CHECK(found.n > 0);
  CHECK_OK(datamunge_stats_acceptance_probability(found, 0.08, &o, &pa));
  CHECK(pa <= 0.10);
  CHECK_OK(datamunge_stats_acceptance_probability(found, 0.01, &o, &pa));
  CHECK(pa >= 0.95);
  CHECK_STATUS(datamunge_stats_find_attribute_plan(0.1, 0.05, 0.05, 0.1, &o, &found), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "find_attribute_plan: need 0 <= AQL < RQL (<= 1)");
  CHECK_STATUS(datamunge_stats_find_attribute_plan(0.01, 0.0, 0.05, 0.1, &o, &found), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "find_attribute_plan: risks must be in (0, 1)");
  o.max_sample = 3;
  CHECK_STATUS(datamunge_stats_find_attribute_plan(0.01, 0.05, 0.02, 0.1, &o, &found), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "find_attribute_plan: no plan within the sample-size limit");
  o = datamunge_stats_sampling_options_default();

  /* Rectifying inspection: AOQ = p Pa (N - n) / N, ATI = n + (1 - Pa)(N - n). */
  datamunge_stats_RectifyingPerformance rp;
  plan.n = 10;
  plan.c = 0;
  CHECK_OK(datamunge_stats_rectifying_performance(plan, 0.1, 100, o, &rp));
  CHECK_NEAR(rp.acceptance, pow(0.9, 10), 1e-12);
  CHECK_NEAR(rp.aoq, 0.1 * rp.acceptance * 0.9, 1e-12);
  CHECK_NEAR(rp.ati, 10 + (1 - rp.acceptance) * 90, 1e-9);
  CHECK_STATUS(datamunge_stats_rectifying_performance(plan, 0.1, 5, o, &rp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rectifying_performance: lot size must be at least n");

  /* AOQL: the maximum of AOQ is at least AOQ on a sample of qualities. */
  datamunge_stats_Aoql aoql;
  CHECK_OK(datamunge_stats_average_outgoing_quality_limit(plan, 100, o, &aoql));
  CHECK(aoql.quality > 0 && aoql.quality < 1);
  for (int i = 1; i < 20; ++i) {
    CHECK_OK(datamunge_stats_rectifying_performance(plan, i / 20.0, 100, o, &rp));
    CHECK(rp.aoq <= aoql.aoql + 1e-15);
  }

  /* Double plan with r1 = c1 + 1 reduces to a single plan. */
  datamunge_stats_DoublePerformance dp;
  datamunge_stats_DoublePlan d = {10, 1, 2, 10, 2};
  CHECK_OK(datamunge_stats_double_plan_performance(d, 0.1, 0, &o, &dp));
  CHECK(isnan(dp.aoq) && isnan(dp.ati));
  CHECK(dp.second_sample == 0.0 && dp.asn == 10.0);
  plan.c = 1;
  CHECK_OK(datamunge_stats_acceptance_probability(plan, 0.1, &o, &pa));
  CHECK_NEAR(dp.acceptance, pa, 1e-15);
  d.r1 = 4;
  CHECK_OK(datamunge_stats_double_plan_performance(d, 0.1, 100, &o, &dp));
  CHECK(dp.second_sample > 0 && dp.acceptance > dp.accept_first);
  CHECK_NEAR(dp.asn, 10 + 10 * dp.second_sample, 1e-12);
  CHECK(!isnan(dp.aoq));
  d.r1 = 1;
  CHECK_STATUS(datamunge_stats_double_plan_performance(d, 0.1, 0, &o, &dp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "double_plan_performance: need c1 <= c2 and r1 > c1");
  d.r1 = 3;
  CHECK_STATUS(datamunge_stats_double_plan_performance(d, 0.1, 15, &o, &dp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "double_plan_performance: lot size must be at least n1 + n2");
  o.model = DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC;
  CHECK_STATUS(datamunge_stats_double_plan_performance(d, 0.1, 0, &o, &dp), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "double_plan_performance: use the binomial or Poisson model");
  return check_finish();
}
