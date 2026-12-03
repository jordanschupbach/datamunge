/* C tests for datamunge/stats/dip_test.h. */
#include <datamunge/stats/dip_test.h>

#include "../check.h"

int main(void) {
  datamunge_stats_DipStatistic d;
  /* A single value or constant sample: dip = 1 / (2n). */
  const double one[] = {3.0};
  CHECK_OK(datamunge_stats_dip_statistic(one, 1, &d));
  CHECK(d.statistic == 0.5 && d.modal_lower == 3.0 && d.modal_upper == 3.0);
  const double c[] = {2.0, 2.0, 2.0, 2.0};
  CHECK_OK(datamunge_stats_dip_statistic(c, 4, &d));
  CHECK(d.statistic == 0.125);
  /* An evenly spaced sample is unimodal: dip = 1/(2n) at most a little more. */
  double u[100], b[100];
  for (int i = 0; i < 100; ++i) u[i] = i;
  CHECK_OK(datamunge_stats_dip_statistic(u, 100, &d));
  CHECK_NEAR(d.statistic, 1.0 / 200.0, 1e-12);
  /* Two well-separated clusters: large dip. */
  for (int i = 0; i < 100; ++i) b[i] = (i < 50 ? 0.0 : 100.0) + (i % 50) * 0.01;
  CHECK_OK(datamunge_stats_dip_statistic(b, 100, &d));
  CHECK(d.statistic > 0.2);
  CHECK(d.modal_lower <= d.modal_upper);
  /* Order does not matter. */
  double r[100];
  for (int i = 0; i < 100; ++i) r[i] = b[(i * 37) % 100];
  datamunge_stats_DipStatistic d2;
  CHECK_OK(datamunge_stats_dip_statistic(r, 100, &d2));
  CHECK(d2.statistic == d.statistic && d2.modal_lower == d.modal_lower && d2.modal_upper == d.modal_upper);

  datamunge_stats_DipTestOptions o = {200, 1};
  datamunge_stats_DipTestResult t, t2;
  CHECK_OK(datamunge_stats_dip_test(b, 100, &o, &t));
  CHECK(t.replicates == 200);
  CHECK_NEAR(t.p_value, 1.0 / 201.0, 1e-15); /* no uniform sample is that bimodal */
  CHECK_OK(datamunge_stats_dip_test(u, 100, &o, &t));
  CHECK(t.p_value > 0.5);
  CHECK_OK(datamunge_stats_dip_test(u, 100, &o, &t2));
  CHECK(t.p_value == t2.p_value); /* reproducible for a seed */

  const double bad[] = {1.0, NAN, 2.0, 3.0};
  CHECK_STATUS(datamunge_stats_dip_statistic(bad, 4, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dip_statistic: need nonempty finite values");
  CHECK_STATUS(datamunge_stats_dip_statistic(bad, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_dip_test(u, 3, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dip_test: need at least four observations");
  o.replicates = 0;
  CHECK_STATUS(datamunge_stats_dip_test(u, 10, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dip_test: need at least one replicate");
  return check_finish();
}
