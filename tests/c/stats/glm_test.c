/** @file glm_test.c
 *  @brief Native prepared-design GLM fitting, grouped likelihood and cancellation.
 */
#include "../check.h"

#include <datamunge/stats/glm.h>

/** @brief Asserts the trace shape and counts accepted updates.
 *  @param coefficients Current coefficients.
 *  @param deviance Weighted deviance.
 *  @param change Relative change.
 *  @param step Accepted fraction.
 *  @param data Pointer to the update counter.
 *  @return DATAMUNGE_OK. */
static datamunge_status trace(datamunge_cvec_f64 coefficients, double deviance,
                              double change, double step, void* data) {
  ++*(size_t*)data;
  CHECK(coefficients.size == 2);
  CHECK(isfinite(deviance) && isfinite(change) && step > 0 && step <= 1);
  return DATAMUNGE_OK;
}

/** @brief Stops immediately to exercise cleanup after a callback failure. */
static datamunge_status cancel(datamunge_cvec_f64 coefficients, double deviance,
                               double change, double step, void* data) {
  (void)coefficients;
  (void)deviance;
  (void)change;
  (void)step;
  (void)data;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "test stopped");
}

/** @brief Tests strided Gaussian fits, weighted covariance and the callback contract. */
static void gaussian(void) {
  const double x[] = {0, 1, 2, 3, 4, 5, 1, 1, 1, 1, 1, 1}, y[] = {1, 4, 4, 8, 8, 11};
  const double unit_weights[] = {1};
  const datamunge_cmat_f64 design = {x + 6, 6, 2, 1, -6};
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 6);
  const datamunge_cvec_f64 weights = {unit_weights, 6, 0};
  datamunge_stats_GLMResult fit = {0};
  datamunge_stats_GLMOptions options = datamunge_stats_GLMOptions_default();
  size_t iterations = 0;
  options.iteration = trace;
  options.userdata = &iterations;
  CHECK_OK(datamunge_stats_glm_fit(design, response, weights, (datamunge_cvec_f64){0}, &options, &fit));
  CHECK(fit.converged && !fit.boundary && fit.iterations == iterations);
  CHECK(fit.observations == 6 && fit.coefficients_count == 2);
  if (fit.coefficients) {
    CHECK_NEAR(fit.coefficients[0], 9.0 / 7, 1e-13);
    CHECK_NEAR(fit.coefficients[1], 66.0 / 35, 1e-13);
    CHECK_NEAR(fit.covariance[3], fit.dispersion / 17.5, 1e-13);
    CHECK_NEAR(fit.fitted[2], fit.coefficients[0] + 2 * fit.coefficients[1], 1e-13);
    CHECK(fit.deviance < fit.null_deviance);
    CHECK_NEAR(fit.leverage[0], 11.0 / 21, 1e-13);
  }
  if (fit.coefficients) {
    const datamunge_cvec_f64 beta = datamunge_cvec_f64_of(fit.coefficients, 2);
    double mean[6], se[6], lo[6], hi[6], link[6], irls_weights[6], z[6], mu[6];
    const datamunge_stats_GLMMeanInterval interval = {
      datamunge_cmat_f64_of(fit.information_inverse, 2, 2), fit.dispersion, 4, .95,
      datamunge_vec_f64_of(se, 6), datamunge_vec_f64_of(lo, 6), datamunge_vec_f64_of(hi, 6)};
    CHECK_OK(datamunge_stats_glm_predict(design, beta, options.family, options.link,
                                        datamunge_vec_f64_of(mean, 6), &interval));
    CHECK_NEAR(mean[3], fit.fitted[3], 0);
    CHECK_NEAR(se[3], sqrt(fit.dispersion * fit.leverage[3]), 1e-15);
    CHECK(lo[3] < mean[3] && hi[3] > mean[3]);
    CHECK_OK(datamunge_stats_glm_coefficient_intervals(beta, datamunge_cvec_f64_of(fit.standard_errors, 2),
      options.family, 4, .95, datamunge_vec_f64_of(lo, 2), datamunge_vec_f64_of(hi, 2)));
    CHECK_NEAR((lo[1] + hi[1]) / 2, fit.coefficients[1], 1e-15);
    const datamunge_stats_GLMWorkingState state = {datamunge_vec_f64_of(mu, 6), datamunge_vec_f64_of(link, 6),
        datamunge_vec_f64_of(irls_weights, 6), datamunge_vec_f64_of(z, 6)};
    CHECK_OK(datamunge_stats_glm_working_state(design, response, weights, beta, options.family, options.link, state));
    CHECK_NEAR(mu[4], fit.fitted[4], 0);
    CHECK_NEAR(z[4], y[4], 0);
    CHECK_NEAR(irls_weights[4], 1, 0);
  }
  datamunge_stats_GLMResult_clear(&fit);
  CHECK(!fit.fitted && !fit.covariance);
  options.iteration = cancel;
  CHECK_STATUS(datamunge_stats_glm_fit(design, response, weights, (datamunge_cvec_f64){0}, &options, &fit),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "test stopped");
  CHECK(!fit.fitted && !fit.covariance);
}

/** @brief Tests grouped likelihood at huge counts, and validation of invalid counts. */
static void grouped(void) {
  const double design[] = {1, 0, 1, 1}, y[] = {.25e18, .75e18}, n[] = {1e18, 1e18};
  datamunge_stats_GLMResult fit = {0};
  datamunge_stats_GLMOptions opt = datamunge_stats_GLMOptions_default();
  opt.family = DATAMUNGE_STATS_GLM_BINOMIAL;
  CHECK_OK(datamunge_stats_glm_fit(datamunge_cmat_f64_of(design, 2, 2), datamunge_cvec_f64_of(y, 2),
    (datamunge_cvec_f64){0}, datamunge_cvec_f64_of(n, 2), &opt, &fit));
  CHECK(fit.converged);
  if (fit.coefficients) CHECK_NEAR(fit.coefficients[1], 2 * log(3), 1e-12);
  CHECK_NEAR(fit.aic, 87.22086461346112, 1e-10);
  datamunge_stats_GLMResult_clear(&fit);
  const double bad[] = {1, 1};
  CHECK_STATUS(datamunge_stats_glm_fit(datamunge_cmat_f64_of(design, 2, 2), datamunge_cvec_f64_of(y, 2),
    (datamunge_cvec_f64){0}, datamunge_cvec_f64_of(bad, 2), &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GLM: grouped counts must be integers with 0 <= successes <= trials");
}

/** @brief Checks native binomial scoring and its empty-input convention. */
static void scores(void) {
  const double y[] = {0, 1}, p[] = {.2, .8};
  double score[3];
  CHECK_OK(datamunge_stats_glm_binomial_score(datamunge_cvec_f64_of(y, 2), datamunge_cvec_f64_of(p, 2), .5, score));
  CHECK_NEAR(score[0], 1, 0);
  CHECK_NEAR(score[1], .04, 1e-16);
  CHECK_NEAR(score[2], -log(.8), 1e-16);
  CHECK_OK(datamunge_stats_glm_binomial_score((datamunge_cvec_f64){0}, (datamunge_cvec_f64){0}, .5, score));
  CHECK(isnan(score[0]) && isnan(score[1]) && isnan(score[2]));
}

int main(void) {
  gaussian();
  grouped();
  scores();
  return check_finish();
}
