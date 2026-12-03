/* C tests for datamunge/stats/extremal_index.h. */
#include <datamunge/stats/extremal_index.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Exceedances of 0.5 at times 1, 2, 5, 6, 7, 12: gaps 1, 3, 1, 1, 5. */
  const double x[14] = {0, 0.9, 0.8, 0, 0, 0.7, 0.95, 0.6, 0, 0, 0, 0, 0.55, 0};
  datamunge_stats_ExtremalIndexOptions o = {DATAMUNGE_STATS_EXTREMAL_RUNS, 1, 0, 0.95, 1};
  datamunge_stats_ExtremalIndex e;
  CHECK_OK(datamunge_stats_extremal_index(x, 14, 0.5, &o, &e));
  CHECK(e.exceedances == 6 && e.clusters == 3 && e.theta == 0.5 && e.run_length == 1 && isnan(e.lower));
  o.method = DATAMUNGE_STATS_EXTREMAL_INTERVALS;
  CHECK_OK(datamunge_stats_extremal_index(x, 14, 0.5, &o, &e));
  /* Long-gap form: s1 = 0 + 2 + 0 + 0 + 4 = 6, s2 = 0 + 2 + 0 + 0 + 12 = 14 -> 72 / 70 -> 1. */
  CHECK(!e.all_gaps_short && e.theta == 1.0 && e.run_length == 0 && e.clusters == 6);
  o.method = DATAMUNGE_STATS_EXTREMAL_RUNS;
  o.bootstrap = 200;
  CHECK_OK(datamunge_stats_extremal_index(x, 14, 0.5, &o, &e));
  CHECK(e.bootstrap == 200 && e.lower <= e.theta + 0.5 && e.lower <= e.upper && e.upper <= 1);
  datamunge_stats_ExtremalIndex e2;
  CHECK_OK(datamunge_stats_extremal_index(x, 14, 0.5, &o, &e2));
  CHECK(e2.lower == e.lower && e2.upper == e.upper);

  CHECK_STATUS(datamunge_stats_extremal_index(x, 14, 0.92, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "extremal_index: need at least 2 exceedances");
  o.confidence = 1;
  CHECK_STATUS(datamunge_stats_extremal_index(x, 14, 0.5, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  o.confidence = 0.95;
  CHECK_STATUS(datamunge_stats_extremal_index(x, 14, NAN, &o, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "extremal_index: data and threshold must be finite");

  datamunge_stats_Declustered d;
  CHECK_OK(datamunge_stats_decluster(x, 14, 0.5, 1, &d));
  CHECK(d.exceedance_count == 6 && d.cluster_count == 3 && d.cluster[3] == 1 && d.cluster[5] == 2);
  CHECK(d.cluster_maxima[0] == 0.9 && d.cluster_maximum_index[1] == 6 && d.cluster_maxima[2] == 0.55);
  datamunge_stats_Declustered_free(&d);
  CHECK_OK(datamunge_stats_decluster(x, 14, 2, 1, &d));
  CHECK(d.exceedance_count == 0 && d.cluster_count == 0);
  datamunge_stats_Declustered_free(&d);
  return check_finish();
}
