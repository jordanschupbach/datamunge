/** @file odds_algorithm_test.c
 *  @brief C tests for the odds algorithm. */
#include <datamunge/algorithms/odds_algorithm.h>

#include "../check.h"

int main(void) {
  double p[10];
  datamunge_algorithms_odds_algorithm_demo_probabilities(p);
  CHECK(p[0] == .10 && p[9] == .28);
  datamunge_algorithms_OddsRun r;
  CHECK_OK(datamunge_algorithms_odds_algorithm_run(p, 10, &r));
  CHECK(r.odds_sum >= 1 && r.result.threshold == 10 - r.visits + 1);
  datamunge_algorithms_OddsThresholdPoint rows[11];
  CHECK_OK(datamunge_algorithms_odds_threshold_curve(p, 10, 0, rows));
  CHECK(rows[10].threshold == 11 && rows[10].no_success_probability == 1);
  CHECK(rows[r.result.threshold - 1].win_probability == r.result.win_probability);
  /* the odds threshold is optimal among fixed thresholds */
  for (int i = 0; i < 11; ++i) CHECK(rows[i].win_probability <= r.result.win_probability + 1e-15);
  const double certain[3] = {0.2, 1.0, 0.1};
  CHECK_OK(datamunge_algorithms_odds_algorithm_run(certain, 3, &r));
  CHECK(r.certain && r.result.threshold == 2 && r.visits == 2);
  CHECK_NEAR(r.result.win_probability, 0.9, 1e-15);
  CHECK_OK(datamunge_algorithms_odds_algorithm_run(NULL, 0, &r));
  CHECK(r.result.threshold == 0 && r.result.win_probability == 0);
  double sec[100];
  CHECK_OK(datamunge_algorithms_odds_secretary_probabilities(100, 0, sec));
  CHECK_OK(datamunge_algorithms_odds_algorithm_run(sec, 100, &r));
  CHECK(r.result.threshold == 38);
  CHECK_NEAR(r.result.win_probability, 0.371, 2e-3);
  CHECK_STATUS(datamunge_algorithms_odds_secretary_probabilities(100, 50, sec), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_OddsTrace t;
  CHECK_OK(datamunge_algorithms_odds_algorithm_trace(p, 10, 0, &t));
  CHECK(t.captured_entries == 12 + t.run.visits && t.steps[0].event == 10 && t.steps[t.run.visits - 1].reached);
  datamunge_algorithms_OddsTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_odds_algorithm_trace(p, 10, 13, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "odds: capture quota");
  CHECK_STATUS(datamunge_algorithms_odds_algorithm_trace(p, 10, 11, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "odds: capture base");
  const double bad[2] = {0.5, 1.5};
  CHECK_STATUS(datamunge_algorithms_odds_algorithm_run(bad, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "odds: finite probabilities in[0,1] required");
  CHECK_STATUS(datamunge_algorithms_odds_threshold_curve(p, 10, 10, rows), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "odds: complete curve geometry");
  return check_finish();
}
