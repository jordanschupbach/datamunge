/** @file nelson_aalen_test.c
 *  @brief C tests of the Nelson-Aalen cumulative hazard (stats/nelson_aalen.h). */
#include "../check.h"

#include <datamunge/stats/nelson_aalen.h>

int main(void) {
  const datamunge_stats_SurvivalObservation obs[4] = {{1, true}, {2, true}, {2, false}, {3, true}};
  datamunge_stats_NelsonAalenPoint pts[4];
  datamunge_stats_NelsonAalenOptions o = datamunge_stats_NelsonAalenOptions_init();
  size_t m = 0;
  CHECK_OK(datamunge_stats_nelson_aalen(obs, 4, NULL, pts, &m));
  CHECK(m == 3);
  CHECK(pts[0].at_risk == 4 && pts[1].at_risk == 3 && pts[2].at_risk == 1);
  CHECK(pts[1].events == 1 && pts[1].censored == 1);
  CHECK_NEAR(pts[0].increment, 0.25, 1e-15);
  CHECK_NEAR(pts[2].cumulative_hazard, 0.25 + 1.0 / 3 + 1, 1e-14);
  CHECK_NEAR(pts[2].standard_error, sqrt(1.0 / 16 + 1.0 / 9 + 1), 1e-14);
  CHECK_NEAR(pts[2].survival, exp(-pts[2].cumulative_hazard), 1e-15);
  CHECK(pts[0].lower < pts[0].cumulative_hazard && pts[0].upper > pts[0].cumulative_hazard);

  /* Fleming-Harrington with two tied events among three at risk: 1/3 + 1/2. */
  {
    const datamunge_stats_SurvivalObservation tied[3] = {{1, true}, {1, true}, {4, false}};
    o.ties = DATAMUNGE_STATS_HAZARD_TIES_FLEMING_HARRINGTON;
    o.interval = DATAMUNGE_STATS_HAZARD_INTERVAL_PLAIN;
    CHECK_OK(datamunge_stats_nelson_aalen(tied, 3, &o, pts, &m));
    CHECK(m == 2);
    CHECK_NEAR(pts[0].increment, 1.0 / 3 + 0.5, 1e-15);
    CHECK_NEAR(pts[1].cumulative_hazard, 1.0 / 3 + 0.5, 1e-15);
    CHECK(pts[1].censored == 1 && pts[1].events == 0);
    CHECK(pts[0].lower >= 0);
  }

  /* Delayed entry: the second subject enters at 1.5 and is not at risk at time 1. */
  {
    const datamunge_stats_SurvivalObservation de[2] = {{1, true}, {2, true}};
    const double entry[2] = {0, 1.5};
    o = datamunge_stats_NelsonAalenOptions_init();
    o.entry = entry;
    o.n_entry = 2;
    CHECK_OK(datamunge_stats_nelson_aalen(de, 2, &o, pts, &m));
    CHECK(m == 2 && pts[0].at_risk == 1 && pts[1].at_risk == 1);
    CHECK_NEAR(pts[1].cumulative_hazard, 2.0, 1e-15);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_stats_nelson_aalen(obs, 0, NULL, pts, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nelson_aalen: no observations");
  o = datamunge_stats_NelsonAalenOptions_init();
  o.confidence = 1;
  CHECK_STATUS(datamunge_stats_nelson_aalen(obs, 4, &o, pts, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nelson_aalen: confidence must be in (0, 1)");
  o = datamunge_stats_NelsonAalenOptions_init();
  o.n_entry = 1;
  o.entry = &obs[0].time;
  CHECK_STATUS(datamunge_stats_nelson_aalen(obs, 4, &o, pts, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nelson_aalen: need one entry time per observation");
  {
    const datamunge_stats_SurvivalObservation bad[1] = {{-1, true}};
    const double entry[4] = {0, 0, 2, 0};
    CHECK_STATUS(datamunge_stats_nelson_aalen(bad, 1, NULL, pts, &m), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "nelson_aalen: times must be finite and nonnegative");
    o.entry = entry;
    o.n_entry = 4;
    CHECK_STATUS(datamunge_stats_nelson_aalen(obs, 4, &o, pts, &m), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "nelson_aalen: entry times must be finite and below exit times");
  }
  return check_finish();
}
