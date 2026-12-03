/** @file multinomial_logistic_test.c
 *  @brief C tests of multinomial logistic regression (datamunge/stats/multinomial_logistic.h).
 */
#include <datamunge/stats/multinomial_logistic.h>

#include "../check.h"

int main(void) {
  /* Intercept only: the MLE reproduces the class frequencies (2, 3, 5 of 10). */
  double design[10];
  int64_t labels[10];
  for (int i = 0; i < 10; ++i) {
    design[i] = 1;
    labels[i] = i < 2 ? 7 : (i < 5 ? -1 : 3);
  }
  datamunge_stats_MultinomialLogisticResult r;
  CHECK_OK(datamunge_stats_multinomial_logistic_labels(datamunge_cmat_f64_of(design, 10, 1), labels, 10, NULL, &r));
  CHECK(r.class_count == 3 && r.classes[0] == -1 && r.classes[1] == 3 && r.classes[2] == 7 && r.baseline == -1);
  CHECK(r.status == DATAMUNGE_STATS_MULTINOMIAL_LOGISTIC_CONVERGED && r.covariance != NULL);
  CHECK_NEAR(r.coefficients[0], log(5.0 / 3.0), 1e-9);
  CHECK_NEAR(r.coefficients[1], log(2.0 / 3.0), 1e-9);
  CHECK_NEAR(r.fitted_probabilities[0], 0.3, 1e-9);
  CHECK_NEAR(r.fitted_probabilities[1], 0.5, 1e-9);
  CHECK_NEAR(r.fitted_probabilities[2], 0.2, 1e-9);
  CHECK_NEAR(r.log_likelihood, 2 * log(0.2) + 3 * log(0.3) + 5 * log(0.5), 1e-9);
  CHECK_NEAR(r.covariance[0], 1.0 / 5 + 1.0 / 3, 1e-7); /* var log(n_b / n_a) = 1/n_a + 1/n_b */
  CHECK_NEAR(r.covariance[1], r.covariance[2], 1e-12);
  double probs[3];
  const double one = 1;
  CHECK_OK(datamunge_stats_multinomial_logistic_predict(r.classes, 3, r.baseline,
                                                        datamunge_cmat_f64_of(r.coefficients, 2, 1),
                                                        datamunge_cmat_f64_of(&one, 1, 1), probs));
  CHECK_NEAR(probs[0] + probs[1] + probs[2], 1.0, 1e-15);
  CHECK_STATUS(datamunge_stats_multinomial_logistic_predict(r.classes, 3, 42, datamunge_cmat_f64_of(r.coefficients, 2, 1),
                                                            datamunge_cmat_f64_of(&one, 1, 1), probs),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial_logistic: incompatible prediction design or coefficient layout");
  datamunge_stats_MultinomialLogisticResult_clear(&r);

  /* The equivalent count table with baseline 2. */
  const double counts[3] = {3, 5, 2};
  datamunge_stats_MultinomialLogisticOptions o = datamunge_stats_MultinomialLogisticOptions_default();
  o.has_baseline = 1;
  o.baseline = 2;
  CHECK_OK(datamunge_stats_multinomial_logistic_counts(datamunge_cmat_f64_of(design, 1, 1),
                                                       datamunge_cmat_f64_of(counts, 1, 3), &o, &r));
  CHECK_NEAR(r.coefficients[0], log(3.0 / 2.0), 1e-9);
  CHECK_NEAR(r.coefficients[1], log(5.0 / 2.0), 1e-9);
  datamunge_stats_MultinomialLogisticResult_clear(&r);

  o.baseline = 9;
  CHECK_STATUS(datamunge_stats_multinomial_logistic_counts(datamunge_cmat_f64_of(design, 1, 1),
                                                           datamunge_cmat_f64_of(counts, 1, 3), &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial_logistic: baseline must be an observed class label");
  for (int i = 0; i < 10; ++i) labels[i] = 4;
  CHECK_STATUS(datamunge_stats_multinomial_logistic_labels(datamunge_cmat_f64_of(design, 10, 1), labels, 10, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial_logistic: at least two classes are required");
  const double bad[3] = {3, 0.5, 2};
  CHECK_STATUS(datamunge_stats_multinomial_logistic_counts(datamunge_cmat_f64_of(design, 1, 1),
                                                           datamunge_cmat_f64_of(bad, 1, 3), NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial_logistic: counts must be nonnegative integers");
  return check_finish();
}
