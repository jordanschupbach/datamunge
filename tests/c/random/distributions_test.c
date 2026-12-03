/* C tests for random/distributions.h, count_distributions.h, noncentral_distributions.h and
 * matrix_distributions.h: closed forms, cross-checks between functions and error messages. */
#include <datamunge/random/count_distributions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/matrix_distributions.h>
#include <datamunge/random/noncentral_distributions.h>

#include "../check.h"

static datamunge_status exponential_cdf_callback(void* context, double x, double* out) {
  return datamunge_random_exponential_cdf(x, *(const double*)context, out);
}

static void test_continuous(void) {
  double v = 0;
  CHECK_OK(datamunge_random_normal_cdf(0, 0, 1, &v));
  CHECK(v == 0.5);
  CHECK_OK(datamunge_random_normal_quantile(0.975, 0, 1, &v));
  CHECK_NEAR(v, 1.959963984540054, 1e-12);
  CHECK_OK(datamunge_random_normal_pdf(1, 1, 2, &v));
  CHECK_NEAR(v, 0.19947114020071635, 1e-16);
  CHECK_STATUS(datamunge_random_normal_pdf(0, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_pdf: sd must be > 0");
  CHECK_OK(datamunge_random_beta_cdf(0.5, 2, 2, &v));
  CHECK_NEAR(v, 0.5, 1e-15);
  CHECK_STATUS(datamunge_random_beta_quantile(1.5, 2, 2, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "beta_quantile: probability must be in [0, 1]");
  CHECK_OK(datamunge_random_chi_squared_cdf(3, 2, &v));
  CHECK_NEAR(v, 1 - exp(-1.5), 1e-14);
  CHECK_OK(datamunge_random_chi_squared_survival(3, 2, &v));
  CHECK_NEAR(v, exp(-1.5), 1e-14);
  CHECK_OK(datamunge_random_student_t_cdf(0, 5, &v));
  CHECK_NEAR(v, 0.5, 1e-15);
  /* gamma: quantile inverts the cdf in both tails */
  double q = 0, p = 0;
  CHECK_OK(datamunge_random_gamma_quantile(0.3, 2.5, 1.5, 1, &q));
  CHECK_OK(datamunge_random_gamma_cdf(q, 2.5, 1.5, 1, &p));
  CHECK_NEAR(p, 0.3, 1e-12);
  CHECK_OK(datamunge_random_gamma_quantile(0.3, 2.5, 1.5, 0, &q));
  CHECK_OK(datamunge_random_gamma_cdf(q, 2.5, 1.5, 0, &p));
  CHECK_NEAR(p, 0.3, 1e-12);
  CHECK_STATUS(datamunge_random_check_gamma_parameters(-1, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gamma distribution: shape and scale must be positive and finite");
  /* special functions */
  CHECK_NEAR(datamunge_random_digamma(1), -0.5772156649015329, 1e-14);
  CHECK_NEAR(datamunge_random_trigamma(1), 1.6449340668482264, 1e-13);
  CHECK(isnan(datamunge_random_digamma(-2)));
  CHECK_OK(datamunge_random_regularized_lower_incomplete_gamma(1, 2, &v));
  CHECK_NEAR(v, 1 - exp(-2), 1e-14);
  /* bisection inversion through a callback */
  const double rate = 2;
  CHECK_OK(datamunge_random_invert_cdf(0.5, exponential_cdf_callback, (void*)&rate, 0, 1, &v));
  CHECK_NEAR(v, log(2) / 2, 1e-10);
}

static void test_discrete(void) {
  double v = 0, total = 0;
  size_t k = 0;
  for (size_t i = 0; i <= 10; ++i) {
    CHECK_OK(datamunge_random_binomial_pdf(i, 10, 0.3, &v));
    total += v;
  }
  CHECK_NEAR(total, 1, 1e-14);
  CHECK_OK(datamunge_random_binomial_quantile(0.5, 10, 0.5, &k));
  CHECK(k == 5);
  CHECK_OK(datamunge_random_poisson_pdf(0, 2, &v));
  CHECK_NEAR(v, exp(-2), 1e-16);
  CHECK_OK(datamunge_random_geometric_cdf(0, 0.25, &v));
  CHECK_NEAR(v, 0.25, 1e-16);
  total = 0;
  for (size_t i = 0; i <= 5; ++i) total += datamunge_random_hypergeometric_pdf(i, 20, 7, 5);
  CHECK_NEAR(total, 1, 1e-14);
  CHECK(datamunge_random_hypergeometric_pdf(1, 5, 7, 2) == 0); /* invalid counts */

  /* Poisson binomial: two fair coins and one sure success */
  const double probabilities[] = {0.5, 1.0, 0.5};
  long double mass[4];
  size_t mass_size = 0, minimum = 0;
  long double sum = 0;
  CHECK_OK(datamunge_random_poisson_binomial_init(probabilities, 3, mass, &mass_size, &minimum, &sum));
  CHECK(minimum == 1);
  CHECK_NEAR(datamunge_random_poisson_binomial_pmf(mass, mass_size, minimum, sum, 0), 0, 0);
  CHECK_NEAR(datamunge_random_poisson_binomial_pmf(mass, mass_size, minimum, sum, 2), 0.5, 1e-16);
  CHECK_NEAR(datamunge_random_poisson_binomial_cdf(mass, mass_size, minimum, sum, 1, 1), 0.25, 1e-16);
  CHECK_OK(datamunge_random_poisson_binomial_quantile(mass, mass_size, minimum, sum, 0.6, &k));
  CHECK(k == 2);
  const double bad[] = {1.5};
  CHECK_STATUS(datamunge_random_poisson_binomial_init(bad, 1, mass, &mass_size, &minimum, &sum),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PoissonBinomial: probability must be in [0, 1]");

  /* count distributions */
  total = 0;
  for (size_t i = 0; i < 400; ++i) {
    CHECK_OK(datamunge_random_negative_binomial_pmf(i, 4, 2.5, &v));
    total += v;
  }
  CHECK_NEAR(total, 1, 1e-12);
  CHECK_OK(datamunge_random_negative_binomial_cdf(399, 4, 2.5, 1, &v));
  CHECK_NEAR(v, total, 1e-12);
  for (size_t i = 0; i <= 6; ++i) { /* Beta(1, 1) mixing: uniform on 0..6 */
    CHECK_OK(datamunge_random_beta_binomial_pmf(i, 6, 1, 1, &v));
    CHECK_NEAR(v, 1.0 / 7, 1e-14);
  }
  CHECK_OK(datamunge_random_beta_binomial_quantile(0.5, 6, 1, 1, &k));
  CHECK(k == 3);
}

static void test_noncentral(void) {
  double a = 0, b = 0;
  /* zero noncentrality reduces to the central laws */
  CHECK_OK(datamunge_random_noncentral_t_cdf(1.3, 7, 0, 1, &a));
  CHECK_OK(datamunge_random_student_t_cdf(1.3, 7, &b));
  CHECK_NEAR(a, b, 1e-12);
  CHECK_OK(datamunge_random_noncentral_chi_square_cdf(4, 3, 0, 1, &a));
  CHECK_OK(datamunge_random_chi_squared_cdf(4, 3, &b));
  CHECK_NEAR(a, b, 1e-12);
  CHECK_OK(datamunge_random_noncentral_f_cdf(1.7, 3, 9, 0, 1, &a));
  CHECK_OK(datamunge_random_f_cdf(1.7, 3, 9, &b));
  CHECK_NEAR(a, b, 1e-12);
  /* quantile and noncentrality solvers invert the distribution function */
  CHECK_OK(datamunge_random_noncentral_chi_square_quantile(0.4, 3, 2.5, 1, &a));
  CHECK_OK(datamunge_random_noncentral_chi_square_cdf(a, 3, 2.5, 1, &b));
  CHECK_NEAR(b, 0.4, 1e-9);
  CHECK_OK(datamunge_random_noncentral_t_noncentrality(0.2, 1.5, 10, 1, &a));
  CHECK_OK(datamunge_random_noncentral_t_cdf(1.5, 10, a, 1, &b));
  CHECK_NEAR(b, 0.2, 1e-9);
  CHECK_STATUS(datamunge_random_noncentral_t_cdf(1, -1, 0, 1, &a), DATAMUNGE_INVALID_ARGUMENT);
}

static void test_wishart(void) {
  /* 1 x 1 Wishart(df, s) is Gamma(df / 2, 2 s) */
  const double value = 2.5, scale = 0.7, df = 4.5;
  double v = 0, gamma = 0;
  CHECK_OK(datamunge_random_wishart_log_pdf(datamunge_cmat_f64_of(&value, 1, 1), df,
                                            datamunge_cmat_f64_of(&scale, 1, 1), &v));
  CHECK_OK(datamunge_random_gamma_pdf(value, df / 2, 2 * scale, &gamma));
  CHECK_NEAR(v, log(gamma), 1e-12);
  /* 1 x 1 inverse-Wishart(df, s) at x: Gamma(df / 2, 2 / s) density of 1 / x times 1 / x^2 */
  CHECK_OK(datamunge_random_inverse_wishart_log_pdf(datamunge_cmat_f64_of(&value, 1, 1), df,
                                                    datamunge_cmat_f64_of(&scale, 1, 1), &v));
  CHECK_OK(datamunge_random_gamma_pdf(1 / value, df / 2, 2 / scale, &gamma));
  CHECK_NEAR(v, log(gamma) - 2 * log(value), 1e-12);

  const double s2[] = {2, 0.5, 0.5, 1}, asym[] = {2, 0.5, 0.4, 1}, indef[] = {1, 2, 2, 1};
  CHECK_STATUS(datamunge_random_wishart_log_pdf(datamunge_cmat_f64_of(s2, 2, 2), 0.5,
                                                datamunge_cmat_f64_of(s2, 2, 2), &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "Wishart: degrees of freedom must be finite and greater than dimension minus one");
  CHECK_STATUS(datamunge_random_wishart_log_pdf(datamunge_cmat_f64_of(asym, 2, 2), 3,
                                                datamunge_cmat_f64_of(s2, 2, 2), &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wishart: matrices must have finite symmetric entries");
  CHECK_STATUS(datamunge_random_wishart_log_pdf(datamunge_cmat_f64_of(s2, 2, 2), 3,
                                                datamunge_cmat_f64_of(indef, 2, 2), &v),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Wishart: matrices must be positive definite");

  /* draws are symmetric positive definite; the sample mean approaches df * scale */
  datamunge_random_SplitMix64 engine;
  datamunge_random_SplitMix64_seed(&engine, 99);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&engine);
  double draw[4], mean[4] = {0, 0, 0, 0};
  const int n = 4000;
  for (int i = 0; i < n; ++i) {
    CHECK_OK(datamunge_random_wishart_sample(&source, 5, datamunge_cmat_f64_of(s2, 2, 2),
                                             datamunge_mat_f64_of(draw, 2, 2)));
    for (int j = 0; j < 4; ++j) mean[j] += draw[j] / n;
  }
  CHECK(draw[1] == draw[2] && draw[0] > 0 && draw[0] * draw[3] > draw[1] * draw[2]);
  CHECK_NEAR(mean[0], 10, 0.4);
  CHECK_NEAR(mean[1], 2.5, 0.2);
  CHECK_NEAR(mean[3], 5, 0.2);
  CHECK_OK(datamunge_random_inverse_wishart_sample(&source, 5, datamunge_cmat_f64_of(s2, 2, 2),
                                                   datamunge_mat_f64_of(draw, 2, 2)));
  CHECK(draw[1] == draw[2] && draw[0] > 0 && draw[0] * draw[3] > draw[1] * draw[2]);
}

int main(void) {
  test_continuous();
  test_discrete();
  test_noncentral();
  test_wishart();
  return check_finish();
}
