/* C tests for stats/turnbull.h. */
#include <datamunge/stats/turnbull.h>

#include "../check.h"

int main(void) {
  const datamunge_stats_TurnbullOptions opt = datamunge_stats_TurnbullOptions_default();
  datamunge_stats_TurnbullEstimate e = {0};
  /* Exact times only: the estimator is the empirical distribution. */
  const datamunge_stats_CensoredTime exact[4] = {{1, 1}, {2, 2}, {2, 2}, {4, 4}};
  const datamunge_stats_CensoredTime bad[1] = {{2, 1}};
  const datamunge_stats_CensoredTime neg[1] = {{-1, 1}};
  /* Interval data with one support interval (1, 2]. */
  const datamunge_stats_CensoredTime iv[2] = {{0, 2}, {1, 3}};

  CHECK(opt.tolerance == 1e-10 && opt.max_iterations == 100000);
  CHECK_OK(datamunge_stats_turnbull(exact, 4, &opt, &e));
  CHECK(e.converged);
  CHECK(e.n_intervals == 3 && e.candidate_intervals == 3);
  CHECK(e.intervals[0].lower_closed && e.intervals[0].lower == 1 && e.intervals[0].upper == 1);
  CHECK_NEAR(e.intervals[0].mass, 0.25, 1e-9);
  CHECK_NEAR(e.intervals[1].mass, 0.5, 1e-9);
  CHECK_NEAR(e.log_likelihood, 2 * log(0.25) + 2 * log(0.5), 1e-8);
  CHECK_NEAR(datamunge_stats_turnbull_survival(e.intervals, e.n_intervals, 0.5), 1.0, 0.0);
  CHECK_NEAR(datamunge_stats_turnbull_survival(e.intervals, e.n_intervals, 1.0), 0.75, 1e-9);
  CHECK_NEAR(datamunge_stats_turnbull_survival(e.intervals, e.n_intervals, 3.0), 0.25, 1e-9);
  CHECK_NEAR(datamunge_stats_turnbull_survival(e.intervals, e.n_intervals, 4.0), 0.0, 1e-9);
  datamunge_stats_TurnbullEstimate_clear(&e);
  CHECK(e.intervals == NULL && e.n_intervals == 0);

  CHECK_OK(datamunge_stats_turnbull(iv, 2, &opt, &e));
  CHECK(e.n_intervals == 1 && e.intervals[0].lower == 1 && e.intervals[0].upper == 2 && !e.intervals[0].lower_closed);
  CHECK_NEAR(e.intervals[0].mass, 1.0, 1e-15);
  CHECK_NEAR(e.log_likelihood, 0.0, 1e-15);
  datamunge_stats_TurnbullEstimate_clear(&e);

  CHECK_STATUS(datamunge_stats_turnbull(exact, 0, &opt, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "turnbull: no observations");
  CHECK_STATUS(datamunge_stats_turnbull(bad, 1, &opt, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "turnbull: invalid censored time");
  CHECK_STATUS(datamunge_stats_turnbull(neg, 1, &opt, &e), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_TurnbullEstimate_clear(NULL);
  return check_finish();
}
