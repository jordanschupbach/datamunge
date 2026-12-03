/** @file regularized_discriminant_test.c
 *  @brief C tests for regularized discriminant analysis. */
#include <datamunge/stats/regularized_discriminant.h>

#include "../check.h"

#include <string.h>

int main(void) {
  const double x[] = {0, 1, 2, 4, 6, 8};
  datamunge_text labels[6];
  const char* names[] = {"B", "B", "B", "A", "A", "A"};
  for (int i = 0; i < 6; ++i) labels[i] = datamunge_text_of(names[i]);
  datamunge_stats_RegularizedDiscriminantOptions o = datamunge_stats_RegularizedDiscriminantOptions_default();
  o.pooling = 1;
  datamunge_stats_RegularizedDiscriminantFit fit;
  CHECK_OK(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(x, 6, 1), labels, 6, &o, &fit));
  CHECK(fit.classes == 2 && fit.p == 1);
  CHECK(strcmp(fit.labels[0], "A") == 0 && strcmp(fit.labels[1], "B") == 0); /* sorted */
  CHECK_NEAR(fit.priors[0], 0.5, 1e-15);
  CHECK_NEAR(fit.means[0], 6, 1e-15);
  CHECK_NEAR(fit.means[1], 1, 1e-15);
  CHECK_NEAR(fit.covariances[0], 2.5, 1e-14); /* pooled scatter (8 + 2) / (6 - 2) */
  CHECK_NEAR(fit.covariances[1], 2.5, 1e-14);

  const double q[] = {6, 0, 3.5};
  size_t idx[3];
  double post[6];
  CHECK_OK(datamunge_stats_RegularizedDiscriminantFit_predict(&fit, datamunge_cmat_f64_of(q, 3, 1), idx,
                                                              datamunge_mat_f64_of(post, 3, 2)));
  CHECK(idx[0] == 0 && idx[1] == 1);
  CHECK_NEAR(post[0] + post[1], 1, 1e-15);
  CHECK_NEAR(post[4], 0.5, 1e-15); /* equidistant from both means with equal covariances */
  CHECK(idx[2] == 0);              /* tie resolved by label order */
  CHECK_STATUS(datamunge_stats_RegularizedDiscriminantFit_predict(&fit, datamunge_cmat_f64_of(q, 1, 3), idx,
                                                                  datamunge_mat_f64_of(post, 1, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discriminant analysis: incompatible prediction rows");
  datamunge_stats_RegularizedDiscriminantFit_clear(&fit);
  CHECK(fit.labels == NULL);

  /* Quadratic fit (no pooling): separate covariances 1 and 4. */
  CHECK_OK(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(x, 6, 1), labels, 6, NULL, &fit));
  CHECK_NEAR(fit.covariances[0], 4, 1e-14);
  CHECK_NEAR(fit.covariances[1], 1, 1e-14);
  datamunge_stats_RegularizedDiscriminantFit_clear(&fit);

  labels[5] = datamunge_text_of("");
  CHECK_STATUS(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(x, 6, 1), labels, 6, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discriminant analysis: class labels must be nonempty");
  labels[5] = datamunge_text_of("B");
  for (int i = 0; i < 6; ++i) labels[i] = datamunge_text_of("A");
  CHECK_STATUS(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(x, 6, 1), labels, 6, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "discriminant analysis: at least two observed classes are required");
  const double flat[] = {1, 1, 2, 3};
  const char* fl[] = {"A", "A", "B", "B"};
  for (int i = 0; i < 4; ++i) labels[i] = datamunge_text_of(fl[i]);
  CHECK_STATUS(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(flat, 4, 1), labels, 4, NULL, &fit),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "discriminant analysis: a class covariance has a constant direction");
  const double prior[] = {1};
  o.priors = prior;
  o.priors_size = 1;
  CHECK_STATUS(datamunge_stats_fit_regularized_discriminant(datamunge_cmat_f64_of(flat, 4, 1), labels, 4, &o, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
