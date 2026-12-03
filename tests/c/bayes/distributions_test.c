/** @file distributions_test.c
 *  @brief C tests for the plain double log densities (bayes/distributions.h). */
#include "../check.h"

#include <datamunge/bayes/distributions.h>
#include <float.h>

int main(void) {
  const double log_2pi = 1.8378770664093453, pi = 3.14159265358979323846;
  CHECK_NEAR(datamunge_bayes_normal_lpdf(0.0, 0.0, 1.0), -0.5 * log_2pi, 1e-15);
  CHECK_NEAR(datamunge_bayes_normal_lpdf(3.0, 1.0, 2.0), -log(2.0) - 0.5 * log_2pi - 0.5, 1e-15);
  CHECK_NEAR(datamunge_bayes_cauchy_lpdf(1.0, 0.0, 1.0), -log(pi) - log(2.0), 1e-15);
  CHECK_NEAR(datamunge_bayes_laplace_lpdf(-1.0, 1.0, 2.0), -log(4.0) - 1.0, 1e-15);
  CHECK_NEAR(datamunge_bayes_exponential_lpdf(2.0, 3.0), log(3.0) - 6.0, 1e-15);
  /* Gamma(1, rate) is exponential; Beta(1, 1) is uniform; Beta(2, 1) is 2x. */
  CHECK_NEAR(datamunge_bayes_gamma_lpdf(2.0, 1.0, 3.0), log(3.0) - 6.0, 1e-15);
  CHECK_NEAR(datamunge_bayes_beta_lpdf(0.3, 1.0, 1.0), 0.0, 1e-15);
  CHECK_NEAR(datamunge_bayes_beta_lpdf(0.3, 2.0, 1.0), log(0.6), 1e-15);
  /* Student t with nu = 1 is Cauchy. */
  CHECK_NEAR(datamunge_bayes_student_t_lpdf(2.0, 1.0, 1.0, 1.0), datamunge_bayes_cauchy_lpdf(2.0, 1.0, 1.0), 1e-14);
  CHECK_NEAR(datamunge_bayes_softplus(0.0), log(2.0), 1e-15);
  CHECK(datamunge_bayes_softplus(1000.0) == 1000.0);
  CHECK(datamunge_bayes_softplus(-1000.0) == 0.0);
  CHECK_NEAR(datamunge_bayes_log_add_exp(log(2.0), log(3.0)), log(5.0), 1e-15);
  CHECK(datamunge_bayes_log_add_exp(-INFINITY, 1.5) == 1.5);
  CHECK_NEAR(datamunge_bayes_bernoulli_logit_lpmf(1.0, 0.0), log(0.5), 1e-15);
  CHECK_NEAR(datamunge_bayes_bernoulli_logit_lpmf(0.0, log(3.0)), log(0.25), 1e-15);
  CHECK_NEAR(datamunge_bayes_poisson_log_lpmf(2.0, log(3.0)), 2.0 * log(3.0) - 3.0 - log(2.0), 1e-14);
  /* Binomial(2, 0.5) at 1: probability 0.5. */
  CHECK_NEAR(datamunge_bayes_binomial_logit_lpmf(1.0, 2.0, 0.0), log(0.5), 1e-15);
  /* NB2 with precision -> inf approaches Poisson. */
  CHECK_NEAR(datamunge_bayes_neg_binomial_2_log_lpmf(2.0, log(3.0), 1e9), datamunge_bayes_poisson_log_lpmf(2.0, log(3.0)),
             1e-5);
  /* Gamma with shape 1 and mean m is exponential with rate 1/m. */
  CHECK_NEAR(datamunge_bayes_gamma_log_mean_lpdf(2.0, log(4.0), 1.0), datamunge_bayes_exponential_lpdf(2.0, 0.25), 1e-15);
  /* Zero-inflated Poisson: pi = 1/2 structural zeros. */
  CHECK_NEAR(datamunge_bayes_zero_inflated_poisson_log_lpmf(0.0, 0.0, 0.0), log(0.5 + 0.5 * exp(-1.0)), 1e-15);
  CHECK_NEAR(datamunge_bayes_zero_inflated_poisson_log_lpmf(1.0, 0.0, 0.0), log(0.5) - 1.0, 1e-15);
  CHECK(datamunge_bayes_zero_inflated_poisson_log_lpmf(0.0, 1000.0, 0.0) == datamunge_bayes_bernoulli_logit_lpmf(1.0, 0.0));
  CHECK(isnan(datamunge_bayes_normal_lpdf(0.0, 0.0, -1.0)));
  return check_finish();
}
