/** @file network_meta_analysis_test.c
 *  @brief C tests for contrast-based network meta-analysis. */
#include <datamunge/stats/network_meta_analysis.h>

#include "../check.h"

int main(void) {
  /* Arm-level construction: shared baseline variance off the diagonal. */
  const size_t arms[] = {2, 0, 1};
  const double est[] = {0.5, 0.2, 0.1}, var[] = {0.04, 0.05, 0.06};
  double eff[2], cov[4];
  CHECK_OK(datamunge_stats_network_study_from_arms(arms, 3, est, 3, var, 3, eff, cov));
  CHECK_NEAR(eff[0], -0.3, 1e-15);
  CHECK_NEAR(cov[1], 0.04, 0);
  CHECK_NEAR(cov[0], 0.09, 1e-15);
  CHECK_STATUS(datamunge_stats_network_study_from_arms(arms, 3, est, 2, var, 3, eff, cov), DATAMUNGE_INVALID_ARGUMENT);
  const size_t dup[] = {1, 1};
  CHECK_STATUS(datamunge_stats_network_study_from_arms(dup, 2, est, 2, var, 2, eff, cov), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network_study_from_arms: treatments must be distinct");

  /* Two studies of 1 vs 0 with unit variance: pooled effect 2, Q = 2 on 1 df. */
  const size_t tr[] = {0, 1};
  const double e1 = 1, e2 = 3, one = 1;
  datamunge_stats_NetworkStudy studies[2] = {{tr, 2, &e1, 1, datamunge_cmat_f64_of(&one, 1, 1)},
                                             {tr, 2, &e2, 1, datamunge_cmat_f64_of(&one, 1, 1)}};
  datamunge_stats_NetworkMetaOptions o = datamunge_stats_NetworkMetaOptions_default();
  datamunge_stats_NetworkMetaAnalysis r;
  CHECK_OK(datamunge_stats_network_meta_analysis(studies, 2, &o, &r));
  CHECK(r.treatments == 2 && r.studies == 2 && r.contrasts == 2 && r.designs == 1);
  CHECK_NEAR(r.common.estimate[2], 2, 1e-12);
  CHECK_NEAR(r.common.standard_error[2], sqrt(0.5), 1e-12);
  CHECK_NEAR(r.q, 2, 1e-12);
  CHECK_NEAR(r.q_df, 1, 0);
  CHECK_NEAR(r.q_within, 2, 1e-12);
  CHECK_NEAR(r.q_between, 0, 1e-12);
  CHECK_NEAR(r.tau2, 1, 1e-12); /* (Q - df) / tr(P Sigma) = 1 / 1 */
  CHECK_NEAR(r.i2, 50, 1e-9);
  CHECK(r.common.p_value[0] == 1 && r.common.p_scores[1] > 0.5);

  double prob[4], cum[4], sucra[2], mean_rank[2];
  CHECK_OK(datamunge_stats_network_rankings(datamunge_cmat_f64_of(r.random.estimate, 2, 2),
                                            datamunge_cmat_f64_of(r.random.standard_error, 2, 2), 1, 1000, 1,
                                            datamunge_mat_f64_of(prob, 2, 2), datamunge_mat_f64_of(cum, 2, 2),
                                            sucra, mean_rank));
  CHECK_NEAR(prob[0] + prob[1], 1, 1e-12);
  CHECK_NEAR(prob[0] + prob[2], 1, 1e-12);
  CHECK_NEAR(cum[1], 1, 1e-12);
  CHECK_NEAR(sucra[0] + sucra[1], 1, 1e-12);
  CHECK(mean_rank[1] < mean_rank[0]);
  CHECK_STATUS(datamunge_stats_network_rankings(datamunge_cmat_f64_of(r.random.estimate, 2, 2),
                                                datamunge_cmat_f64_of(r.random.standard_error, 2, 2), 1, 0, 1,
                                                datamunge_mat_f64_of(prob, 2, 2), datamunge_mat_f64_of(cum, 2, 2),
                                                sucra, mean_rank),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_NetworkMetaAnalysis_clear(&r);

  o.reference = 2;
  CHECK_STATUS(datamunge_stats_network_meta_analysis(studies, 2, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network_meta_analysis: need two or more treatments and a valid reference");
  /* Treatment 2 never observed: disconnected. */
  const size_t tr2[] = {0, 2};
  datamunge_stats_NetworkStudy gap[1] = {{tr2, 2, &e1, 1, datamunge_cmat_f64_of(&one, 1, 1)}};
  o.reference = 0;
  CHECK_STATUS(datamunge_stats_network_meta_analysis(gap, 1, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "network_meta_analysis: the network is disconnected");
  o.estimator = DATAMUNGE_STATS_NETWORK_TAU_REML;
  CHECK_OK(datamunge_stats_network_meta_analysis(studies, 2, &o, &r));
  CHECK(r.converged && r.iterations >= 1 && r.tau2 >= 0);
  datamunge_stats_NetworkMetaAnalysis_clear(&r);
  return check_finish();
}
