/** @file survival_accuracy_test.c
 *  @brief C tests of the time-dependent AUC and Brier scores (stats/survival_accuracy.h). */
#include "../check.h"

#include <datamunge/stats/survival_accuracy.h>

int main(void) {
  /* No censoring: G = 1, so the AUC is the plain concordance of cases and controls. */
  const datamunge_stats_SurvivalObservation obs[4] = {{1, true}, {2, true}, {3, true}, {4, true}};
  const double risk_perfect[4] = {4, 3, 2, 1};
  const double risk_tied[4] = {1, 1, 1, 1};
  const double times[1] = {2.5};
  double auc[1], brier[1], null_brier[1];
  size_t cases[1], controls[1];
  datamunge_stats_BrierSummary s;

  CHECK_OK(datamunge_stats_time_dependent_auc(obs, 4, datamunge_cmat_f64_of(risk_perfect, 4, 1), times, 1, auc, cases,
                                              controls));
  CHECK_NEAR(auc[0], 1.0, 0);
  CHECK(cases[0] == 2 && controls[0] == 2);
  CHECK_OK(datamunge_stats_time_dependent_auc(obs, 4, datamunge_cmat_f64_of(risk_tied, 4, 1), times, 1, auc, cases,
                                              controls));
  CHECK_NEAR(auc[0], 0.5, 0);

  /* Perfect survival predictions at t = 2.5: events -> 0, survivors -> 1 gives a zero Brier score.
   * The Kaplan-Meier benchmark predicts 0.5 for all: score 0.25. */
  {
    const double perfect[4] = {0, 0, 1, 1};
    CHECK_OK(datamunge_stats_brier_score(obs, 4, datamunge_cmat_f64_of(perfect, 4, 1), times, 1, brier, null_brier, &s));
    CHECK_NEAR(brier[0], 0, 0);
    CHECK_NEAR(null_brier[0], 0.25, 1e-15);
    CHECK_NEAR(s.integrated, 0, 0);
    CHECK_NEAR(s.explained, 1, 1e-15);
  }
  /* Step average over a two-point grid uses the left value. */
  {
    const double grid[2] = {1.5, 3.5};
    const double pred[8] = {0, 0, 0, 0, 1, 0, 1, 1};
    double b2[2], n2[2];
    CHECK_OK(datamunge_stats_brier_score(obs, 4, datamunge_cmat_f64_of(pred, 4, 2), grid, 2, b2, n2, &s));
    CHECK_NEAR(s.integrated, b2[0], 1e-15);
    CHECK_NEAR(s.null_integrated, n2[0], 1e-15);
  }

  /* Errors. */
  CHECK_STATUS(datamunge_stats_time_dependent_auc(obs, 0, datamunge_cmat_f64_of(risk_perfect, 0, 1), times, 1, auc,
                                                  cases, controls),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "time_dependent_auc: need observations");
  CHECK_STATUS(datamunge_stats_time_dependent_auc(obs, 4, datamunge_cmat_f64_of(risk_perfect, 2, 2), times, 1, auc,
                                                  cases, controls),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "time_dependent_auc: need one prediction column per time and one row per observation");
  {
    const double late[1] = {0.5};
    CHECK_STATUS(datamunge_stats_time_dependent_auc(obs, 4, datamunge_cmat_f64_of(risk_perfect, 4, 1), late, 1, auc,
                                                    cases, controls),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "time_dependent_auc: every time needs cases and controls");
  }
  {
    const double bad[4] = {0, 2, 1, 1};
    CHECK_STATUS(datamunge_stats_brier_score(obs, 4, datamunge_cmat_f64_of(bad, 4, 1), times, 1, brier, null_brier, &s),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "brier_score: predicted survival must lie in [0, 1]");
  }
  {
    const datamunge_stats_SurvivalObservation cens[2] = {{1, false}, {2, true}};
    const double pred[2] = {0.5, 0.5}, t1[1] = {1.5};
    CHECK_STATUS(datamunge_stats_brier_score(cens, 2, datamunge_cmat_f64_of(pred, 2, 1), t1, 1, brier, null_brier, &s),
                 DATAMUNGE_OK);
    {
      const datamunge_stats_SurvivalObservation all_cens[1] = {{1, false}};
      CHECK_STATUS(datamunge_stats_brier_score(all_cens, 1, datamunge_cmat_f64_of(pred, 1, 1), t1, 1, brier,
                                               null_brier, &s),
                   DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "brier_score: time beyond the support of the censoring distribution");
    }
  }
  return check_finish();
}
