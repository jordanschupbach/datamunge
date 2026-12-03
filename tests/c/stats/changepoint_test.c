/* C tests for datamunge/stats/changepoint.h. */
#include <datamunge/stats/changepoint.h>

#include "../check.h"

int main(void) {
  /* A clear mean shift at 50. */
  double x[100];
  for (int i = 0; i < 100; ++i) x[i] = (i < 50 ? 0.0 : 5.0) + 0.1 * ((i * 7919) % 11 - 5) / 5.0;
  datamunge_stats_PeltOptions o = datamunge_stats_pelt_options_default();
  CHECK(o.cost == DATAMUNGE_STATS_CHANGE_NORMAL_MEAN && o.penalty == DATAMUNGE_STATS_PENALTY_MBIC);
  datamunge_stats_ChangepointResult r;
  CHECK_OK(datamunge_stats_pelt_changepoints(x, 100, &o, &r));
  CHECK(r.changepoint_count == 1);
  if (r.changepoint_count == 1) CHECK(r.changepoints[0] == 50);
  CHECK_NEAR(r.means[0], 0.0, 0.05);
  CHECK_NEAR(r.means[1], 5.0, 0.05);
  CHECK_NEAR(r.penalty, 3 * log(100.0), 1e-12);
  datamunge_stats_ChangepointResult_free(&r);
  CHECK(r.changepoints == NULL);
  datamunge_stats_ChangepointResult_free(NULL);

  /* No penalty and minimum segment 1 for the mean cost: a constant series has no changes. */
  double c[10];
  for (int i = 0; i < 10; ++i) c[i] = 2.0;
  o.penalty = DATAMUNGE_STATS_PENALTY_BIC;
  CHECK_OK(datamunge_stats_pelt_changepoints(c, 10, &o, &r));
  CHECK(r.changepoint_count == 0 && r.means[0] == 2.0 && r.variances[0] == 0.0);
  datamunge_stats_ChangepointResult_free(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_pelt_changepoints(x, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pelt_changepoints: series is empty");
  o.cost = DATAMUNGE_STATS_CHANGE_POISSON;
  CHECK_STATUS(datamunge_stats_pelt_changepoints(x, 100, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pelt_changepoints: Poisson cost needs nonnegative integer counts");
  o.cost = DATAMUNGE_STATS_CHANGE_NORMAL_VARIANCE;
  o.min_segment_length = 1;
  CHECK_STATUS(datamunge_stats_pelt_changepoints(x, 100, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pelt_changepoints: variance costs need segments of at least 2");
  o = datamunge_stats_pelt_options_default();
  o.penalty = DATAMUNGE_STATS_PENALTY_MANUAL;
  o.penalty_value = -1;
  CHECK_STATUS(datamunge_stats_pelt_changepoints(x, 100, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pelt_changepoints: manual penalty must be finite and nonnegative");

  /* Penalty path: steps ordered by decreasing changes, contiguous penalty intervals. */
  o = datamunge_stats_pelt_options_default();
  datamunge_stats_ChangepointPathStep* steps = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_changepoint_penalty_path(x, 100, &o, 0.5, 2000.0, &steps, &count));
  CHECK(count >= 2);
  for (size_t i = 0; i + 1 < count; ++i) {
    CHECK(steps[i].changes > steps[i + 1].changes);
    CHECK(steps[i].penalty_high == steps[i + 1].penalty_low);
  }
  if (count) {
    CHECK(steps[count - 1].penalty_high == 2000.0);
    CHECK(steps[count - 1].changes == 0);
  }
  datamunge_stats_changepoint_path_free(steps, count);
  CHECK_STATUS(datamunge_stats_changepoint_penalty_path(x, 100, &o, 2.0, 1.0, &steps, &count),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "changepoint_penalty_path: need 0 <= min_penalty < max_penalty < infinity");
  return check_finish();
}
