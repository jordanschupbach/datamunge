/* C tests for stats/conformal (quantile, coverage law, classification sets, regression intervals). */
#include <datamunge/stats/conformal.h>

#include "../check.h"

#include <math.h>

int main(void) {
  const double scores[9] = {0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6};
  double       q = 0, sc[4], cq[2], pv[2], iv[2], widths[3];
  datamunge_stats_ConformalCoverage c;
  datamunge_stats_ConformalScore    kind;
  char                              in[2], covered[3];

  /* n = 9, alpha = 0.2: k = ceil(10 * 0.8) = 8, the 8th smallest score. */
  CHECK_OK(datamunge_stats_conformal_quantile(scores, 9, 0.2, &q));
  CHECK(q == 0.8);
  CHECK_OK(datamunge_stats_conformal_quantile(scores, 9, 0.05, &q));
  CHECK(isinf(q) && q > 0);
  CHECK_STATUS(datamunge_stats_conformal_quantile(scores, 0, 0.2, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conformal: empty calibration set");
  CHECK_STATUS(datamunge_stats_conformal_quantile(scores, 9, 1.0, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conformal_quantile: alpha must be in (0, 1)");

  CHECK_OK(datamunge_stats_conformal_coverage(9, 0.2, &c));
  CHECK(c.rank == 8 && c.beta_a == 8 && c.beta_b == 2);
  CHECK_NEAR(c.mean, 0.8, 1e-15);
  CHECK_NEAR(c.sd, sqrt(16.0 / 1100.0), 1e-15);

  CHECK_OK(datamunge_stats_conformal_score_parse(datamunge_text_of("aps"), &kind));
  CHECK(kind == DATAMUNGE_STATS_CONFORMAL_APS);
  CHECK_STATUS(datamunge_stats_conformal_score_parse(datamunge_text_of("LAC"), &kind), DATAMUNGE_INVALID_ARGUMENT);
  {
    const double p[3] = {0.5, 0.3, 0.2};
    CHECK_OK(datamunge_stats_conformal_nonconformity(DATAMUNGE_STATS_CONFORMAL_APS, p, 3, 1, &q));
    CHECK_NEAR(q, 0.8, 1e-15);
    CHECK_OK(datamunge_stats_conformal_nonconformity(DATAMUNGE_STATS_CONFORMAL_LAC, p, 3, 1, &q));
    CHECK_NEAR(q, 0.7, 1e-15);
  }

  /* Four LAC calibration rows over two classes. */
  {
    const double         r0[2] = {0.9, 0.1}, r1[2] = {0.2, 0.8}, r2[2] = {0.6, 0.4}, r3[2] = {0.3, 0.7};
    const double* const  rows[4] = {r0, r1, r2, r3};
    const size_t         sizes[4] = {2, 2, 2, 2}, labels[4] = {0, 1, 0, 1}, bad_sizes[4] = {2, 3, 2, 2};
    const datamunge_text names[2] = {datamunge_text_of("yes"), datamunge_text_of("no")};
    datamunge_stats_ConformalClassifier           clf;
    datamunge_stats_ConformalClassifierEvaluation ev;
    const double test[4] = {0.5, 0.5, 0.95, 0.05};
    const size_t test_labels[2] = {1, 0};
    size_t       set_sizes[2], size_counts[3];
    double       class_cov[2];
    CHECK_OK(datamunge_stats_conformal_classifier_calibrate(0.2, datamunge_text_of("lac"), 0, names, 2, rows, sizes, 4,
                                                            labels, 4, sc, cq, &q));
    CHECK_NEAR(sc[0], 0.1, 1e-15);
    CHECK_NEAR(sc[2], 0.4, 1e-15);
    CHECK(q == sc[2] && cq[1] == q); /* k = ceil(5 * 0.8) = 4: the largest score */
    CHECK_STATUS(datamunge_stats_conformal_classifier_calibrate(0.2, datamunge_text_of("lac"), 0, names, 2, rows,
                                                                bad_sizes, 4, labels, 4, sc, cq, &q),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "SplitConformalClassifier: probability columns must match the number of classes");
    CHECK_OK(datamunge_stats_conformal_classifier_calibrate(0.4, datamunge_text_of("lac"), 0, names, 2, rows, sizes, 4,
                                                            labels, 4, sc, cq, &q));
    CHECK_NEAR(q, 0.3, 1e-15); /* k = ceil(5 * 0.6) = 3: scores {0.1, 0.2, 0.3, 0.4} */
    clf.alpha             = 0.4;
    clf.score             = DATAMUNGE_STATS_CONFORMAL_LAC;
    clf.class_conditional = 0;
    clf.nonempty          = 1;
    clf.class_count       = 2;
    clf.n_calibration     = 4;
    clf.class_quantiles   = cq;
    clf.scores            = sc;
    clf.labels            = labels;
    CHECK_OK(datamunge_stats_ConformalClassifier_membership(&clf, test, 2, in));
    CHECK(in[0] == 1 && in[1] == 0); /* empty set; nonempty adds the first most probable class */
    CHECK_OK(datamunge_stats_ConformalClassifier_p_values(&clf, test + 2, 2, pv));
    CHECK_NEAR(pv[0], 1.0, 1e-15);
    CHECK_NEAR(pv[1], 0.2, 1e-15);
    CHECK_STATUS(datamunge_stats_ConformalClassifier_p_values(&clf, test, 1, pv), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_stats_ConformalClassifier_evaluate(&clf, datamunge_cmat_f64_of(test, 2, 2), test_labels, 2, &ev,
                                                          set_sizes, class_cov, size_counts));
    CHECK(set_sizes[0] == 1 && set_sizes[1] == 1 && size_counts[1] == 2);
    CHECK(ev.coverage == 0.5 && class_cov[0] == 1.0 && class_cov[1] == 0.0);
    {
      const size_t one[4] = {0, 0, 0, 0};
      CHECK_STATUS(datamunge_stats_conformal_classifier_calibrate(0.4, datamunge_text_of("lac"), 1, names, 2, rows,
                                                                  sizes, 4, one, 4, sc, cq, &q),
                   DATAMUNGE_INVALID_ARGUMENT);
      CHECK_STR(datamunge_last_error(), "SplitConformalClassifier: class 'no' has no calibration rows");
    }
  }

  /* Absolute residual regression: scores |y - yhat| = {1, 2, 3, 4}, alpha 0.4 gives q = 3. */
  {
    const double pred[4] = {0, 0, 0, 0}, ones[4] = {1, 1, 1, 1}, truth[4] = {1, -2, 3, -4}, t3[3] = {2.5, -3.5, 0};
    datamunge_stats_ConformalRegressorEvaluation ev;
    CHECK_OK(datamunge_stats_conformal_regressor_calibrate(0.4, pred, 4, pred, 4, ones, 4, truth, 4, sc, &q));
    CHECK(q == 3 && sc[1] == 2);
    datamunge_stats_conformal_interval(q, 1, 2, 2, iv);
    CHECK(iv[0] == -5 && iv[1] == 8);
    CHECK_OK(datamunge_stats_conformal_regressor_evaluate(q, pred, 3, pred, 3, ones, 3, t3, 3, &ev, covered, widths));
    CHECK(covered[0] == 1 && covered[1] == 0 && widths[2] == 6);
    CHECK_NEAR(ev.coverage, 2.0 / 3.0, 1e-15);
    CHECK_STATUS(datamunge_stats_conformal_regressor_calibrate(0.4, pred, 4, pred, 4, truth, 4, truth, 4, sc, &q),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "SplitConformalRegressor: scales must be positive");
  }
  return check_finish();
}
