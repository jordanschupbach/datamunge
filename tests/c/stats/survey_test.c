/* C tests for datamunge/stats/survey.h. */
#include <datamunge/stats/survey.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_stats_SurveyDesign design_of(const double* w, size_t n) {
  datamunge_stats_SurveyDesign d = {w, n, NULL, 0, NULL, 0, NULL, 0, DATAMUNGE_STATS_LONELY_PSU_FAIL, 0.95};
  return d;
}

int main(void) {
  const double z975 = 1.959963984540054;
  /* Horvitz-Thompson with equal probabilities 1/2: total 2 * sum y. */
  const double y[] = {1, 2, 3, 4};
  const double pi[] = {0.5, 0.5, 0.5, 0.5};
  datamunge_stats_HorvitzThompsonOptions ho = {true, 8, 0.95};
  datamunge_stats_HorvitzThompsonResult r;
  CHECK_OK(datamunge_stats_horvitz_thompson(y, 4, pi, 4, &ho, &r));
  CHECK(r.total.estimate == 20 && r.estimated_population_size == 8 && r.sample_size == 4);
  CHECK(r.hajek_mean.estimate == 2.5 && r.has_ht_mean && r.ht_mean.estimate == 2.5);
  /* With-replacement variance of z = 2y: 4/3 * sum (z - 5)^2 = 4/3 * 20. */
  CHECK_NEAR(r.total.variance, 80.0 / 3.0, 1e-12);
  CHECK_NEAR(r.total.upper - r.total.estimate, z975 * sqrt(80.0 / 3.0), 1e-9);
  CHECK(!r.negative_variance);
  ho.confidence = 1;
  CHECK_STATUS(datamunge_stats_horvitz_thompson(y, 4, pi, 4, &ho, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "horvitz_thompson: confidence must lie in (0, 1)");

  /* Joint probabilities of simple random sampling, 4 of N = 8: pi_ij = 4*3/(8*7). */
  double joint[16];
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) joint[i * 4 + j] = i == j ? 0.5 : 12.0 / 56.0;
  datamunge_stats_JointInclusionOptions jo = {DATAMUNGE_STATS_SURVEY_VARIANCE_SEN_YATES_GRUNDY, false, 0, 0.95};
  CHECK_OK(datamunge_stats_horvitz_thompson_joint(y, 4, datamunge_cmat_f64_of(joint, 4, 4), &jo, &r));
  /* SRSWOR: N^2 (1 - n/N) s^2 / n = 64 * 0.5 * (5/3) / 4. */
  CHECK_NEAR(r.total.variance, 64 * 0.5 * (5.0 / 3.0) / 4, 1e-12);
  jo.method = DATAMUNGE_STATS_SURVEY_VARIANCE_HORVITZ_THOMPSON;
  CHECK_OK(datamunge_stats_horvitz_thompson_joint(y, 4, datamunge_cmat_f64_of(joint, 4, 4), &jo, &r));
  CHECK(isfinite(r.total.variance));
  joint[1] = 0.3;
  CHECK_STATUS(datamunge_stats_horvitz_thompson_joint(y, 4, datamunge_cmat_f64_of(joint, 4, 4), &jo, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "horvitz_thompson_joint: joint probabilities must be finite and symmetric");

  /* Unstratified, each unit its own PSU: total = sum w y, variance = n/(n-1) sum (z - zbar)^2. */
  const double w[] = {2, 2, 2, 2};
  datamunge_stats_SurveyDesign d = design_of(w, 4);
  datamunge_stats_SurveyEstimate e;
  CHECK_OK(datamunge_stats_survey_total(&d, y, 4, NULL, 0, &e));
  CHECK(e.estimate == 20);
  CHECK_NEAR(e.variance, 80.0 / 3.0, 1e-12);
  CHECK_OK(datamunge_stats_survey_mean(&d, y, 4, NULL, 0, &e));
  CHECK(e.estimate == 2.5);
  const bool dom[] = {true, true, false, false};
  CHECK_OK(datamunge_stats_survey_mean(&d, y, 4, dom, 4, &e));
  CHECK(e.estimate == 1.5);
  double df = 0;
  CHECK_OK(datamunge_stats_survey_degrees_of_freedom(&d, NULL, 0, &df));
  CHECK(df == 3);
  double* cov = NULL;
  CHECK_OK(datamunge_stats_survey_score_covariance(&d, datamunge_cmat_f64_of(y, 4, 1), &cov));
  CHECK_NEAR(cov[0], 4.0 / 3.0 * 5.0, 1e-12); /* unweighted scores: 4/3 * sum (y - 2.5)^2 */
  datamunge_free(cov);

  /* Strata with one PSU fail unless lonely PSUs are certainty units. */
  const int strata[] = {1, 1, 2, 3};
  d.strata = strata;
  d.strata_count = 4;
  CHECK_STATUS(datamunge_stats_survey_total(&d, y, 4, NULL, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey: stratum with a single PSU (set lonely_psu)");
  d.lonely_psu = DATAMUNGE_STATS_LONELY_PSU_CERTAINTY;
  CHECK_OK(datamunge_stats_survey_total(&d, y, 4, NULL, 0, &e));
  CHECK_NEAR(e.variance, 2.0 * 2.0, 1e-12); /* stratum 1: 2/1 * ((2-3)^2 + (4-3)^2) */
  CHECK_OK(datamunge_stats_survey_degrees_of_freedom(&d, NULL, 0, &df));
  CHECK(df == 1);

  /* Jackknife replicates of the unstratified design reproduce the linearized total variance. */
  d = design_of(w, 4);
  datamunge_stats_ReplicateOptions ro = {DATAMUNGE_STATS_REPLICATE_JK1, 0.5, false};
  datamunge_stats_ReplicateDesign rd;
  CHECK_OK(datamunge_stats_make_replicate_design(&d, &ro, &rd));
  CHECK(rd.units == 4 && rd.replicates == 4 && rd.rscale_count == 0);
  CHECK_NEAR(rd.scale, 0.75, 1e-15);
  CHECK(rd.replicate_weights[0] == 0);
  CHECK_NEAR(rd.replicate_weights[1], 8.0 / 3.0, 1e-15);
  datamunge_stats_ReplicateDesignView view = {rd.weights, rd.units, datamunge_cmat_f64_of(rd.replicate_weights, 4, 4),
                                              rd.scale, NULL, 0, rd.mse, rd.confidence};
  CHECK_OK(datamunge_stats_replicate_total(&view, y, 4, NULL, 0, &e));
  CHECK(e.estimate == 20);
  CHECK_NEAR(e.variance, 80.0 / 3.0, 1e-12);
  CHECK_OK(datamunge_stats_replicate_mean(&view, y, 4, NULL, 0, &e));
  CHECK(e.estimate == 2.5);
  datamunge_stats_ReplicateDesign_free(&rd);

  /* BRR with two strata of two PSUs: a 4 x 4 Hadamard design. */
  const int s2[] = {0, 0, 1, 1}, c2[] = {0, 1, 0, 1};
  d.strata = s2;
  d.strata_count = 4;
  d.clusters = c2;
  d.cluster_count = 4;
  ro.method = DATAMUNGE_STATS_REPLICATE_BRR;
  CHECK_OK(datamunge_stats_make_replicate_design(&d, &ro, &rd));
  CHECK(rd.replicates == 4);
  CHECK_NEAR(rd.scale, 0.25, 1e-15);
  for (size_t i = 0; i < 4; ++i) {
    double sum = 0;
    for (size_t k = 0; k < 4; ++k) sum += rd.replicate_weights[i * 4 + k];
    CHECK(sum == 8); /* each PSU is kept (weight 4) in half the replicates */
  }
  datamunge_stats_ReplicateDesign_free(&rd);
  ro.method = DATAMUNGE_STATS_REPLICATE_FAY;
  ro.fay_rho = 1;
  CHECK_STATUS(datamunge_stats_make_replicate_design(&d, &ro, &rd), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_replicate_design: the Fay factor must lie in [0, 1)");
  ro.method = DATAMUNGE_STATS_REPLICATE_JK1;
  CHECK_STATUS(datamunge_stats_make_replicate_design(&d, &ro, &rd), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_replicate_design: JK1 needs an unstratified design");
  ro.method = DATAMUNGE_STATS_REPLICATE_JKN;
  CHECK_OK(datamunge_stats_make_replicate_design(&d, &ro, &rd));
  CHECK(rd.replicates == 4 && rd.rscale_count == 4 && rd.rscales[0] == 0.5);
  datamunge_stats_ReplicateDesign_free(&rd);

  const double bad_w[] = {1, 0, 1, 1};
  d = design_of(bad_w, 4);
  CHECK_STATUS(datamunge_stats_survey_total(&d, y, 4, NULL, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey: weights must be finite and positive");
  d = design_of(w, 4);
  const bool none[] = {false, false, false, false};
  CHECK_STATUS(datamunge_stats_survey_total(&d, y, 4, none, 4, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey: the domain is empty");
  CHECK_STATUS(datamunge_stats_survey_total(&d, y, 3, NULL, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survey: design vectors must have one entry per unit");
  return check_finish();
}
