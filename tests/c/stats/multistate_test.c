/** @file multistate_test.c
 *  @brief C tests for the Aalen-Johansen estimator and Gray's test (multistate.h). */
#include <datamunge/stats/multistate.h>

#include "../check.h"

#include <math.h>

int main(void) {
  /* Two-state survival without censoring: Aalen-Johansen reduces to Kaplan-Meier. */
  const datamunge_stats_MultiStateRecord rec[4] = {
      {0, 1, 0, 1, -1}, {0, 2, 0, 1, -1}, {0, 3, 0, 0, -1}, {0, 4, 0, 1, -1}};
  datamunge_stats_AalenJohansenEstimate e;
  CHECK_OK(datamunge_stats_aalen_johansen(rec, 4, 0, &e));
  CHECK(e.states == 2 && e.time_count == 4);
  CHECK_NEAR(e.probabilities[0 * 2 + 0], 0.75, 1e-15);
  CHECK_NEAR(e.probabilities[1 * 2 + 0], 0.5, 1e-15);
  CHECK_NEAR(e.probabilities[3 * 2 + 0], 0.0, 1e-15);
  CHECK_NEAR(e.at_risk[2 * 2 + 0], 2, 0);
  double p[2];
  datamunge_stats_aalen_johansen_state_probabilities(2, e.initial, e.times, e.time_count, e.probabilities, 2.5, p);
  CHECK_NEAR(p[1], 0.5, 1e-15);
  double P[4];
  CHECK_OK(datamunge_stats_aalen_johansen_transition_matrix(2, e.times, e.time_count, e.increments, 0, 2, P));
  CHECK_NEAR(P[0], 0.5, 1e-15);
  CHECK_NEAR(P[3], 1.0, 0);
  CHECK_STATUS(datamunge_stats_aalen_johansen_transition_matrix(2, e.times, e.time_count, e.increments, 2, 1, P),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_AalenJohansenEstimate_clear(&e);
  CHECK_STATUS(datamunge_stats_aalen_johansen(rec, 4, 1, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "aalen_johansen: a state exceeds the state count");

  /* Competing risks: cumulative incidences plus survival sum to one. */
  const datamunge_stats_CompetingRiskObservation obs[8] = {{1, 1}, {2, 2}, {3, 1}, {4, 0},
                                                           {1.5, 2}, {2.5, 1}, {3.5, 1}, {5, 2}};
  CHECK_OK(datamunge_stats_cumulative_incidence(obs, 8, &e));
  CHECK(e.states == 3);
  const double* last = e.probabilities + (e.time_count - 1) * 3;
  CHECK_NEAR(last[0] + last[1] + last[2], 1.0, 1e-14);
  datamunge_stats_AalenJohansenEstimate_clear(&e);

  /* Gray's test: one statistic per cause, with one degree of freedom for two groups. */
  const int groups[8] = {0, 0, 0, 0, 1, 1, 1, 1};
  datamunge_stats_GrayTests t;
  CHECK_OK(datamunge_stats_gray_test(obs, 8, groups, 8, 0, NULL, 0, &t));
  CHECK(t.count == 2 && t.df == 1 && t.causes[0] == 1 && t.causes[1] == 2);
  CHECK(t.statistics[0] >= 0 && t.p_values[0] > 0 && t.p_values[0] <= 1);
  datamunge_stats_GrayTests_clear(&t);
  const int one_group[8] = {0};
  CHECK_STATUS(datamunge_stats_gray_test(obs, 8, one_group, 8, 0, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gray_test: need at least two groups");
  CHECK_STATUS(datamunge_stats_gray_test(obs, 8, groups, 8, -1, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
