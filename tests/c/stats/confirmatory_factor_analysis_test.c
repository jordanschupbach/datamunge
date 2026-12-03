/** @file confirmatory_factor_analysis_test.c
 *  @brief C tests for confirmatory factor analysis (confirmatory_factor_analysis.h). */
#include <datamunge/stats/confirmatory_factor_analysis.h>

#include "../check.h"

#include <math.h>
#include <stdint.h>

int main(void) {
  /* An exact one-factor covariance L L' + Psi with L = (0.8, 0.7, 0.6), Psi = 1 - L^2 is recovered with
   * zero discrepancy and zero degrees of freedom. */
  const double l[3] = {0.8, 0.7, 0.6};
  double s[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) s[i * 3 + j] = l[i] * l[j] + (i == j ? 1 - l[i] * l[i] : 0);
  const double start_l[3] = {0.5, 0.5, 0.5};
  const uint8_t free_l[3] = {1, 1, 1};
  const double phi[1] = {1};
  const double psi[9] = {0.5, 0, 0, 0, 0.5, 0, 0, 0, 0.5};
  const uint8_t free_psi[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  datamunge_stats_CFASpecification spec = {
      {datamunge_cmat_f64_of(start_l, 3, 1), datamunge_cmat_u8_of(free_l, 3, 1)},
      {datamunge_cmat_f64_of(phi, 1, 1), datamunge_cmat_u8_of(NULL, 0, 0)},
      {datamunge_cmat_f64_of(psi, 3, 3), datamunge_cmat_u8_of(free_psi, 3, 3)}};
  const datamunge_stats_CFAOptions o = {600, 1e-9};
  datamunge_stats_CFAFit fit;
  CHECK_OK(datamunge_stats_fit_confirmatory_factor_analysis(datamunge_cmat_f64_of(s, 3, 3), &spec, &o, &fit));
  CHECK(fit.p == 3 && fit.k == 1 && fit.degrees_of_freedom == 0 && fit.status == DATAMUNGE_STATS_CFA_CONVERGED);
  for (int i = 0; i < 3; ++i) CHECK_NEAR(fabs(fit.loadings[i]), l[i], 1e-6);
  CHECK_NEAR(fit.residual_covariance[4], 1 - 0.49, 1e-6);
  CHECK(fit.discrepancy < 1e-12);
  for (int i = 0; i < 9; ++i) CHECK_NEAR(fit.covariance_residuals[i], 0, 1e-7);
  datamunge_stats_CFAFit_clear(&fit);

  /* Every entry fixed: a single evaluation at the start. */
  spec.loadings.free_entries = datamunge_cmat_u8_of(NULL, 0, 0);
  spec.residual_covariance.free_entries = datamunge_cmat_u8_of(NULL, 0, 0);
  CHECK_OK(datamunge_stats_fit_confirmatory_factor_analysis(datamunge_cmat_f64_of(s, 3, 3), &spec, &o, &fit));
  CHECK(fit.degrees_of_freedom == 6 && fit.discrepancy > 0 && fit.loadings[0] == 0.5);
  datamunge_stats_CFAFit_clear(&fit);

  /* Errors. */
  double asym[9];
  for (int i = 0; i < 9; ++i) asym[i] = s[i];
  asym[1] += 0.1;
  CHECK_STATUS(datamunge_stats_fit_confirmatory_factor_analysis(datamunge_cmat_f64_of(asym, 3, 3), &spec, &o, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "confirmatory factor analysis: covariance must be symmetric");
  const uint8_t bad_mask[9] = {1, 1, 0, 0, 1, 0, 0, 0, 1};
  spec.residual_covariance.free_entries = datamunge_cmat_u8_of(bad_mask, 3, 3);
  CHECK_STATUS(datamunge_stats_fit_confirmatory_factor_analysis(datamunge_cmat_f64_of(s, 3, 3), &spec, &o, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "confirmatory factor analysis: covariance mask must be symmetric");
  return check_finish();
}
