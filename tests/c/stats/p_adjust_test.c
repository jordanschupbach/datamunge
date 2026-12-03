/* C tests for datamunge/stats/p_adjust.h (values from R's p.adjust). */
#include <datamunge/stats/p_adjust.h>

#include "../check.h"

int main(void) {
  const double p[] = {0.01, 0.04, 0.03, 0.005};
  double out[4];
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_BONFERRONI, out));
  CHECK_NEAR(out[0], 0.04, 1e-15);
  CHECK_NEAR(out[1], 0.16, 1e-15);
  CHECK_NEAR(out[3], 0.02, 1e-15);
  /* p.adjust(c(.01,.04,.03,.005), "holm") = 0.03 0.06 0.06 0.02 */
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_HOLM, out));
  CHECK_NEAR(out[0], 0.03, 1e-15);
  CHECK_NEAR(out[1], 0.06, 1e-15);
  CHECK_NEAR(out[2], 0.06, 1e-15);
  CHECK_NEAR(out[3], 0.02, 1e-15);
  /* "hochberg" = 0.03 0.04 0.04 0.02 */
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_HOCHBERG, out));
  CHECK_NEAR(out[0], 0.03, 1e-15);
  CHECK_NEAR(out[1], 0.04, 1e-15);
  CHECK_NEAR(out[2], 0.04, 1e-15);
  CHECK_NEAR(out[3], 0.02, 1e-15);
  /* "BH" = 0.02 0.04 0.04 0.02 */
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_BH, out));
  CHECK_NEAR(out[0], 0.02, 1e-15);
  CHECK_NEAR(out[1], 0.04, 1e-15);
  CHECK_NEAR(out[2], 0.04, 1e-15);
  CHECK_NEAR(out[3], 0.02, 1e-15);
  /* "BY" = BH * (1 + 1/2 + 1/3 + 1/4) */
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_BY, out));
  CHECK_NEAR(out[0], 0.02 * 25.0 / 12.0, 1e-15);
  /* "hommel" = 0.03 0.04 0.04 0.02 */
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_HOMMEL, out));
  CHECK_NEAR(out[0], 0.03, 1e-15);
  CHECK_NEAR(out[1], 0.04, 1e-15);
  CHECK_NEAR(out[3], 0.02, 1e-15);
  CHECK_OK(datamunge_stats_p_adjust(p, 4, DATAMUNGE_STATS_P_ADJUST_NONE, out));
  CHECK(out[2] == 0.03);
  CHECK_OK(datamunge_stats_p_adjust(p, 1, DATAMUNGE_STATS_P_ADJUST_BONFERRONI, out));
  CHECK(out[0] == 0.01);

  datamunge_stats_PAdjustMethod m;
  CHECK_OK(datamunge_stats_p_adjust_method(datamunge_text_of("FDR"), &m));
  CHECK(m == DATAMUNGE_STATS_P_ADJUST_BH);
  CHECK_OK(datamunge_stats_p_adjust_method(datamunge_text_of("Hommel"), &m));
  CHECK(m == DATAMUNGE_STATS_P_ADJUST_HOMMEL);
  CHECK_STATUS(datamunge_stats_p_adjust_method(datamunge_text_of("Sidak"), &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "p_adjust: unknown method 'Sidak'; use holm, hochberg, hommel, bonferroni, BH, BY, fdr or none");

  /* Resampling adjustments: 4 resamples of 2 hypotheses. */
  const double r0[] = {0.5, 0.02}, r1[] = {0.01, 0.9}, r2[] = {0.3, 0.4}, r3[] = {0.04, 0.03};
  const double* rows[] = {r0, r1, r2, r3};
  const double sorted[] = {0.02, 0.35};
  double adj[2];
  CHECK_OK(datamunge_stats_westfall_young_adjust(rows, 4, sorted, 2, adj));
  CHECK(adj[0] == 0.5 && adj[1] == 1.0); /* minima .02 .01 .3 .03 */
  CHECK_OK(datamunge_stats_romano_wolf_adjust(rows, 4, sorted, 2, adj));
  CHECK(adj[0] == 0.5 && adj[1] == 0.5); /* column 2 alone: .02 .9 .4 .03 <= .35 twice */
  CHECK_STATUS(datamunge_stats_westfall_young_adjust(rows, 0, sorted, 2, adj), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "westfall_young_adjust: at least one resample is required");
  CHECK_OK(datamunge_stats_romano_wolf_adjust(rows, 0, sorted, 0, adj));
  return check_finish();
}
