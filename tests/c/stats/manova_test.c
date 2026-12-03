/** @file manova_test.c
 *  @brief C tests of MANOVA (datamunge/stats/manova.h).
 */
#include <datamunge/stats/manova.h>

#include "../check.h"

int main(void) {
  /* One outcome: one-way MANOVA is the one-way ANOVA (SSB 50/3, SSW 20/3, F = 10). */
  const double y[] = {1, 2, 3, 4, 5, 7};
  const int64_t g[] = {9, 9, 9, -2, -2, -2};
  datamunge_stats_MANOVAResult r;
  CHECK_OK(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(y, 6, 1), g, 6, &r));
  CHECK(r.dimension == 1 && r.roots_size == 1 && r.hypothesis_df == 1 && r.error_df == 4);
  CHECK_NEAR(r.hypothesis[0], 50.0 / 3.0, 1e-12);
  CHECK_NEAR(r.error[0], 20.0 / 3.0, 1e-12);
  CHECK_NEAR(r.roots[0], 2.5, 1e-12);
  CHECK_NEAR(r.wilks.statistic, 1 / 3.5, 1e-12);
  CHECK_NEAR(r.pillai.statistic, 2.5 / 3.5, 1e-12);
  CHECK(r.pillai.has_reference && r.wilks.has_reference && r.roy.has_reference);
  CHECK_NEAR(r.pillai.reference.statistic, 10.0, 1e-10);
  CHECK_NEAR(r.wilks.reference.statistic, 10.0, 1e-10);
  CHECK_NEAR(r.hotelling_lawley.reference.statistic, 10.0, 1e-10);
  CHECK_NEAR(r.roy.reference.statistic, 10.0, 1e-10);
  CHECK_NEAR(r.roy.reference.df_denominator, 4.0, 0);
  const double one_way_p = r.wilks.reference.p_value;
  datamunge_stats_MANOVAResult_clear(&r);
  CHECK(r.roots == NULL);

  /* The same test through designs: intercept + indicator versus intercept. */
  const double full[] = {1, 1, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0};
  datamunge_cmat_f64 fv = datamunge_cmat_f64_of(full, 6, 2);
  CHECK_OK(datamunge_stats_manova(datamunge_cmat_f64_of(y, 6, 1), fv, datamunge_cmat_f64_of(full, 6, 1), &r));
  CHECK_NEAR(r.roots[0], 2.5, 1e-12);
  CHECK_NEAR(r.wilks.reference.p_value, one_way_p, 1e-12);
  datamunge_stats_MANOVAResult_clear(&r);

  /* Two outcomes. */
  const double y2[] = {1, 2, 2, 1, 3, 5, 4, 3, 5, 6, 7, 9, 2, 2, 8, 6};
  const int64_t g2[] = {0, 0, 0, 1, 1, 1, 2, 2};
  CHECK_OK(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(y2, 8, 2), g2, 8, &r));
  CHECK(r.roots_size == 2 && r.roots[0] >= r.roots[1] && r.roots[1] >= 0);
  CHECK(r.hypothesis[1] == r.hypothesis[2] && r.error[1] == r.error[2]);
  CHECK(r.pillai.statistic > 0 && r.pillai.statistic < 2 && r.wilks.statistic > 0 && r.wilks.statistic < 1);
  datamunge_stats_MANOVAResult_clear(&r);

  CHECK_STATUS(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(y, 6, 1), g, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MANOVA: incompatible groups or nonfinite response");
  const int64_t same[] = {1, 1, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(y, 6, 1), same, 6, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MANOVA: insufficient groups or residual degrees of freedom");
  const double flat[] = {3, 3, 3, 3, 3, 3};
  CHECK_STATUS(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(flat, 6, 1), g, 6, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "MANOVA: zero residual outcome variance");
  CHECK_STATUS(datamunge_stats_manova(datamunge_cmat_f64_of(y, 6, 1), fv, fv, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "MANOVA: incompatible models, nonfinite input or insufficient residual degrees of freedom");
  const double big[] = {1e200, -1e200, 1e200, 1, 2, 3};
  CHECK_STATUS(datamunge_stats_one_way_manova(datamunge_cmat_f64_of(big, 6, 1), g, 6, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "MANOVA: cross-product exceeds the finite reporting range");
  datamunge_stats_MANOVAResult_clear(NULL);
  return check_finish();
}
