/* C tests for datamunge/stats/hypothesis_diagnostics.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/hypothesis_diagnostics.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static void test_ranks(void) {
  const double x[] = {1, 2, 2}, y[] = {3, 4, 5}, bad[] = {NAN};
  double values[6], ranks[6];
  CHECK_OK(datamunge_stats_rank_sum_table(x, 3, y, 3, values, ranks));
  CHECK(values[3] == 3 && ranks[0] == 1 && ranks[1] == 2.5 && ranks[2] == 2.5 && ranks[5] == 6);
  CHECK_STATUS(datamunge_stats_rank_sum_table(x, 0, y, 3, values, ranks), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  CHECK_STATUS(datamunge_stats_rank_sum_table(x, 3, bad, 1, values, ranks), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: observations must be finite");
}

static void test_binomial(void) {
  double* t = NULL;
  double oc[10];
  const size_t sizes[2] = {10, 20};
  double total = 0;
  size_t x;
  CHECK_OK(datamunge_stats_binomial_rejection_table(10, 0.5, 0.05, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1, &t));
  for (x = 0; x <= 10; ++x) total += t[11 + x];
  CHECK_NEAR(total, 1.0, 1e-14);
  CHECK(t[10] == 10);
  CHECK(t[4 * 11 + 0] == 1 && t[4 * 11 + 5] == 0); /* exact rejects 0, not 5 */
  CHECK_NEAR(t[2 * 11 + 0], 2.0 / 1024.0, 1e-15);
  datamunge_free(t);
  /* R: exact size of the two-sided 10-trial test at .05 is P(X <= 1) + P(X >= 9) = 22/1024. */
  CHECK_OK(datamunge_stats_binomial_operating_characteristics(sizes, 2, 0.5, 0.7, 0.05,
                                                             DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 1, oc));
  CHECK(oc[0] == 10 && oc[1] == 20);
  CHECK_NEAR(oc[2], 22.0 / 1024.0, 1e-15);
  CHECK(oc[6] > oc[2]); /* power above size */
  CHECK_STATUS(datamunge_stats_binomial_rejection_table(0, 0.5, 0.05, DATAMUNGE_STATS_ALTERNATIVE_LESS, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "binomial_rejection_table: positive n and 0<p<1 required");
  CHECK_STATUS(datamunge_stats_binomial_rejection_table(5, 0.5, 1.5, DATAMUNGE_STATS_ALTERNATIVE_LESS, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_binomial_rejection_table(5, 0.5, 0.05, (datamunge_stats_Alternative)7, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: invalid alternative");
  CHECK_STATUS(datamunge_stats_binomial_operating_characteristics(sizes, 0, 0.5, 0.5, 0.05,
                                                                 DATAMUNGE_STATS_ALTERNATIVE_LESS, 1, oc),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "binomial_operating_characteristics: nonempty sizes and 0<=p_true<=1 required");
}

static void test_fisher(void) {
  double* t = NULL;
  size_t n = 0, i;
  double total = 0;
  CHECK_OK(datamunge_stats_fisher_exact_support(0, 3, 3, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &t, &n));
  CHECK(n == 4);
  for (i = 0; i < n; ++i) total += t[n + i];
  CHECK_NEAR(total, 1.0, 1e-14);
  CHECK_NEAR(t[n + 0], 1.0 / 20.0, 1e-15); /* choose(3,0) choose(3,3) / choose(6,3) */
  CHECK(t[2 * n + 0] == 1 && t[2 * n + 1] == 0 && t[2 * n + 3] == 1);
  datamunge_free(t);
  CHECK_OK(datamunge_stats_fisher_exact_support(2, 1, 1, 2, DATAMUNGE_STATS_ALTERNATIVE_LESS, &t, &n));
  CHECK(n == 4 && t[0] == 0 && t[2 * n + 2] == 1 && t[2 * n + 3] == 0);
  datamunge_free(t);
  CHECK_OK(datamunge_stats_fisher_exact_support(0, 0, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &t, &n));
  CHECK(n == 1 && t[n] == 1);
  datamunge_free(t);
  CHECK_STATUS(datamunge_stats_fisher_exact_support(SIZE_MAX, 1, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &t, &n),
               DATAMUNGE_INVALID_ARGUMENT);
}

static void test_plot(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_t_test_reference_plot(&b, 2.0, 5, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 4); /* two tails, density, statistic */
  CHECK(view.series[0].nx == 131 && view.series[2].nx == 513);
  CHECK(view.settings->x_min == -5 && view.settings->x_max == 5);
  CHECK_STATUS(datamunge_stats_t_test_reference_plot(&b, NAN, 5, DATAMUNGE_STATS_ALTERNATIVE_LESS),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t_test_reference_plot: finite statistic and positive finite df required");
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  test_ranks();
  test_binomial();
  test_fisher();
  test_plot();
  return check_finish();
}
