/* C tests for datamunge/stats/equivalence.h. */
#include <datamunge/stats/equivalence.h>

#include "../check.h"

#include <math.h>

int main(void) {
  datamunge_stats_TostOptions o = {-1.0, 1.0, .05, 0};
  datamunge_stats_TostResult t;
  const double x[] = {0.1, -0.2, 0.3, 0.0, -0.1, 0.2, 0.1, -0.2};
  CHECK_OK(datamunge_stats_tost_mean(x, 8, &o, &t));
  CHECK_NEAR(t.estimate, 0.025, 1e-15);
  CHECK(t.df == 7.0);
  CHECK_NEAR(t.t_lower, (t.estimate + 1) / t.std_error, 1e-12);
  CHECK(t.p_value == fmax(t.p_lower, t.p_upper));
  CHECK(t.equivalent);
  CHECK(t.conf_low < t.estimate && t.estimate < t.conf_high);
  CHECK_NEAR(t.estimate - t.conf_low, t.conf_high - t.estimate, 1e-15);
  /* Two samples, pooled: df = nx + ny - 2. */
  const double y[] = {0.5, 0.7, 0.4, 0.6};
  o.equal_variance = 1;
  CHECK_OK(datamunge_stats_tost_mean_difference(x, 8, y, 4, &o, &t));
  CHECK(t.df == 10.0);
  CHECK_NEAR(t.estimate, 0.025 - 0.55, 1e-15);
  o.equal_variance = 0;
  CHECK_OK(datamunge_stats_tost_mean_difference(x, 8, y, 4, &o, &t));
  CHECK(t.df > 3.0 && t.df < 10.0);
  /* Errors. */
  CHECK_STATUS(datamunge_stats_tost_mean(x, 1, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tost: each sample needs at least two finite values");
  const double c[] = {2, 2, 2};
  CHECK_STATUS(datamunge_stats_tost_mean(c, 3, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tost: standard error must be positive");
  o.alpha = .5;
  CHECK_STATUS(datamunge_stats_tost_mean(x, 8, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tost: alpha must be in (0, 0.5)");
  o.alpha = .05;
  o.upper_margin = -1.0;
  CHECK_STATUS(datamunge_stats_tost_mean(x, 8, &o, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "tost: need finite margins with lower < upper");

  /* Noninferiority. */
  datamunge_stats_RiskDifferenceTest r;
  CHECK_OK(datamunge_stats_noninferiority_risk_difference(80, 100, 78, 100, .1, .025,
                                                         DATAMUNGE_STATS_RISK_DIFFERENCE_WALD, &r));
  CHECK_NEAR(r.estimate, .02, 1e-15);
  const double v = .8 * .2 / 100 + .78 * .22 / 100;
  CHECK_NEAR(r.statistic, .12 / sqrt(v), 1e-12);
  CHECK(r.restricted_p1 == .8 && r.restricted_p2 == .78);
  CHECK(r.noninferior);
  CHECK_OK(datamunge_stats_noninferiority_risk_difference(80, 100, 78, 100, .1, .025,
                                                         DATAMUNGE_STATS_RISK_DIFFERENCE_FARRINGTON_MANNING, &r));
  CHECK_NEAR(r.restricted_p2 - r.restricted_p1, .1, 1e-15);
  CHECK(r.conf_low < r.estimate && r.estimate < r.conf_high);
  CHECK(r.p_value > 0 && r.p_value < .025);
  CHECK_STATUS(datamunge_stats_noninferiority_risk_difference(5, 4, 1, 4, .1, .025,
                                                             DATAMUNGE_STATS_RISK_DIFFERENCE_WALD, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "noninferiority_risk_difference: need positive sizes and counts not above them");
  CHECK_STATUS(datamunge_stats_noninferiority_risk_difference(4, 4, 0, 4, .1, .025,
                                                             DATAMUNGE_STATS_RISK_DIFFERENCE_WALD, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "noninferiority_risk_difference: Wald variance is zero");
  CHECK_STATUS(datamunge_stats_noninferiority_risk_difference(4, 4, 0, 4, 1.0, .025,
                                                             DATAMUNGE_STATS_RISK_DIFFERENCE_WALD, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "noninferiority_risk_difference: margin must be in (0, 1) and alpha in (0, 0.5)");
  return check_finish();
}
