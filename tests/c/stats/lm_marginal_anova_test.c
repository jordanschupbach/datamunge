/* C tests of datamunge/stats/lm_marginal_anova.h. */
#include "../check.h"

#include <datamunge/stats/lm_marginal_anova.h>

#include <math.h>

int main(void) {
  /* Intercept plus two terms with diagonal covariance: each sum of squares is b_j^2 / v_j * sigma2. */
  const double beta[3] = {1, 2, -3};
  const double xtx[9] = {1, 0, 0, 0, 0.5, 0, 0, 0, 0.25};
  const double sigma2 = 2;
  double cov[9];
  const size_t col_a[1] = {0}, col_b[1] = {1}, col_ab[2] = {0, 1};
  const size_t fac_a[1] = {0}, fac_b[1] = {1}, fac_ab[2] = {0, 1};
  datamunge_stats_LmTermGroup terms[2] = {{col_a, 1, fac_a, 1}, {col_b, 1, fac_b, 1}};
  datamunge_stats_AnovaRow rows[3];
  size_t i;
  for (i = 0; i < 9; ++i) cov[i] = sigma2 * xtx[i];

  CHECK_OK(datamunge_stats_lm_marginal_anova(beta, 3, cov, xtx, sigma2, 10, 20, 1, terms, 2,
                                             DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III, rows));
  CHECK(rows[0].degrees_of_freedom == 1);
  CHECK_NEAR(rows[0].sum_sq, 4 / 0.5, 1e-13);
  CHECK_NEAR(rows[1].sum_sq, 9 / 0.25, 1e-13);
  CHECK_NEAR(rows[1].f_value, 36 / 2.0, 1e-13);
  CHECK(rows[1].p_value > 0 && rows[1].p_value < 0.01);
  CHECK(rows[2].degrees_of_freedom == 10);
  CHECK_NEAR(rows[2].sum_sq, 20, 0);
  CHECK_NEAR(rows[2].mean_sq, 2, 0);
  CHECK_NEAR(rows[2].f_value, 0, 0);

  /* Type II: an a:b term contains both main effects; with diagonal covariance results agree. */
  {
    const double beta4[4] = {1, 2, -3, 4};
    const double xtx4[16] = {1, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0.25, 0, 0, 0, 0, 0.5};
    double cov4[16];
    const size_t col_c[1] = {2};
    datamunge_stats_LmTermGroup t3[3] = {{col_a, 1, fac_a, 1}, {col_b, 1, fac_b, 1}, {col_c, 1, fac_ab, 2}};
    datamunge_stats_AnovaRow r4[4];
    for (i = 0; i < 16; ++i) cov4[i] = sigma2 * xtx4[i];
    CHECK_OK(datamunge_stats_lm_marginal_anova(beta4, 4, cov4, xtx4, sigma2, 10, 20, 1, t3, 3,
                                               DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_II, r4));
    CHECK_NEAR(r4[0].sum_sq, 8, 1e-13);
    CHECK_NEAR(r4[1].sum_sq, 36, 1e-13);
    CHECK_NEAR(r4[2].sum_sq, 32, 1e-12);
    CHECK(r4[3].degrees_of_freedom == 10);
  }

  /* Zero sigma2 falls back on (X'X)^-1 and gives an infinite F statistic. */
  CHECK_OK(datamunge_stats_lm_marginal_anova(beta, 3, cov, xtx, 0, 10, 0, 1, terms, 2,
                                             DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III, rows));
  CHECK_NEAR(rows[0].sum_sq, 8, 1e-13);
  CHECK(isinf(rows[0].f_value));

  /* No terms: no rows. */
  CHECK_OK(datamunge_stats_lm_marginal_anova(beta, 3, cov, xtx, sigma2, 10, 20, 1, terms, 0,
                                             DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_II, rows));

  CHECK_STATUS(datamunge_stats_lm_marginal_anova(beta, 3, cov, xtx, sigma2, 10, 20, 1, terms, 2,
                                                 (datamunge_stats_MarginalAnovaType)5, rows),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LM::marginal_anova: unknown ANOVA type");

  {
    double degenerate[9];
    for (i = 0; i < 9; ++i) degenerate[i] = cov[i];
    degenerate[4] = 0;
    CHECK_STATUS(datamunge_stats_lm_marginal_anova(beta, 3, degenerate, xtx, sigma2, 10, 20, 1, terms, 2,
                                                   DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III, rows),
                 DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "LM::marginal_anova: degenerate coefficient information");
  }
  {
    /* Perfectly correlated columns lose estimability. */
    const double singular[9] = {1, 0, 0, 0, 1, 1, 0, 1, 1};
    datamunge_stats_LmTermGroup both[1] = {{col_ab, 2, fac_ab, 2}};
    CHECK_STATUS(datamunge_stats_lm_marginal_anova(beta, 3, singular, xtx, sigma2, 10, 20, 1, both, 1,
                                                   DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III, rows),
                 DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "LM::marginal_anova: hypothesis lost numerical estimability");
  }
  {
    const double huge[3] = {1, 1e200, 1};
    CHECK_STATUS(datamunge_stats_lm_marginal_anova(huge, 3, cov, xtx, sigma2, 10, 20, 1, terms, 2,
                                                   DATAMUNGE_STATS_MARGINAL_ANOVA_TYPE_III, rows),
                 DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "LM::marginal_anova: nonfinite term sum of squares");
  }
  return check_finish();
}
