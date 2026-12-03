/* C tests for datamunge/stats/generalizability.h. */
#include <datamunge/stats/generalizability.h>

#include "../check.h"

int main(void) {
  /* p x i design, 3 persons x 2 items: x = person effect + item effect (no interaction). */
  const double x[] = {1, 3, 2, 4, 6, 8};
  const size_t levels[] = {3, 2};
  datamunge_stats_GStudy g;
  CHECK_OK(datamunge_stats_g_study(x, 6, levels, 2, &g));
  CHECK(g.level_count == 2 && g.component_count == 3);
  CHECK_NEAR(g.grand_mean, 4.0, 1e-15);
  /* Components: p, i, pi. Person means 2, 3, 7; item means 3, 5. */
  CHECK(g.components[0].factor_count == 1 && g.components[0].factors[0] == 0);
  CHECK(g.components[1].factor_count == 1 && g.components[1].factors[0] == 1);
  CHECK(g.components[2].factor_count == 2);
  CHECK_NEAR(g.components[0].sum_of_squares, 2 * (4 + 1 + 9), 1e-12);
  CHECK_NEAR(g.components[1].sum_of_squares, 3 * (1 + 1), 1e-12);
  CHECK_NEAR(g.components[2].sum_of_squares, 0.0, 1e-12);
  CHECK(g.components[0].df == 2 && g.components[1].df == 1 && g.components[2].df == 2);
  /* sigma2_p = (MS_p - MS_pi) / n_i = 14 / 2 = 7; sigma2_i = (MS_i - MS_pi) / n_p = 2. */
  CHECK_NEAR(g.components[0].raw_variance, 7.0, 1e-12);
  CHECK_NEAR(g.components[1].raw_variance, 2.0, 1e-12);
  CHECK_NEAR(g.components[0].percent + g.components[1].percent + g.components[2].percent, 100.0, 1e-12);

  datamunge_stats_DStudy d;
  const double sizes[] = {2.0};
  CHECK_OK(datamunge_stats_d_study(&g, sizes, 1, &d));
  CHECK_NEAR(d.universe_variance, 7.0, 1e-12);
  CHECK_NEAR(d.relative_error, 0.0, 1e-12);
  CHECK_NEAR(d.absolute_error, 1.0, 1e-12);
  CHECK_NEAR(d.generalizability, 1.0, 1e-12);
  CHECK_NEAR(d.dependability, 7.0 / 8.0, 1e-12);
  CHECK_NEAR(d.absolute_sem, 1.0, 1e-12);
  const double bad_sizes[] = {0.0};
  CHECK_STATUS(datamunge_stats_d_study(&g, bad_sizes, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "d_study: need one positive size per facet");
  CHECK_STATUS(datamunge_stats_d_study(&g, sizes, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_GStudy_free(&g);
  CHECK(g.components == NULL);
  datamunge_stats_GStudy_free(NULL);

  CHECK_STATUS(datamunge_stats_g_study(x, 6, levels, 1, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "g_study: need between 2 and 16 factors");
  const size_t one_level[] = {6, 1};
  CHECK_STATUS(datamunge_stats_g_study(x, 6, one_level, 2, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "g_study: every factor needs at least two levels");
  CHECK_STATUS(datamunge_stats_g_study(x, 5, levels, 2, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "g_study: need one finite score per cell of the crossed design");
  return check_finish();
}
