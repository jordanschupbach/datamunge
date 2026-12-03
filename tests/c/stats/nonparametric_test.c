/** @file nonparametric_test.c
 *  @brief C tests for datamunge/stats/nonparametric.h. */
#include "../check.h"

#include <datamunge/stats/nonparametric.h>

#include <math.h>

/** @brief A contiguous view of @p n values. */
static datamunge_cvec_f64 view(const double* x, size_t n) {
  datamunge_cvec_f64 v = {x, n, 1};
  return v;
}

static void test_sign_and_signed_rank(void) {
  const double x[] = {1, 2, 3, 4, 5}, same[] = {2, 2}, y[] = {0, 0, 0, 0, 0};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_sign_test(x, 5, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.statistic == 5 && r.parameter1 == 5 && r.estimate1 == 1);
  CHECK_NEAR(r.p_value, 1.0 / 32, 1e-15);
  CHECK_STR(r.method, "Exact sign test");
  CHECK_STATUS(datamunge_stats_sign_test(same, 2, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sign test: every value equals the null median");
  CHECK_STATUS(datamunge_stats_sign_test(x, 5, NAN, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sign test: median must be finite");
  CHECK_STR(r.method, "Exact sign test"); /* unchanged on failure */

  CHECK_OK(datamunge_stats_paired_sign_test(x, 5, y, 5, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_STR(r.method, "Paired exact sign test");
  CHECK_STATUS(datamunge_stats_paired_sign_test(x, 5, y, 4, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "paired test: lengths differ");

  /* {1, 2, 3} about 0: all 8 sign patterns equally likely; W+ = 6 only for all positive. */
  CHECK_OK(datamunge_stats_wilcoxon_signed_rank_exact_test(x, 3, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.statistic == 6 && r.parameter1 == 3);
  CHECK_NEAR(r.p_value, 0.125, 1e-15);
  CHECK_STR(r.method, "Wilcoxon signed rank test (exact conditional sign flips)");
  CHECK_STATUS(datamunge_stats_wilcoxon_signed_rank_exact_test(same, 2, 2, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: too few observations");
  CHECK_STATUS(datamunge_stats_wilcoxon_signed_rank_exact_test(x, 5, INFINITY, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "exact signed rank: invalid null location");
  CHECK_OK(datamunge_stats_wilcoxon_paired_test(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.p_value, 0.125, 1e-15);
  {
    double many[101];
    for (int i = 0; i < 101; ++i) many[i] = i + 1;
    CHECK_STATUS(datamunge_stats_wilcoxon_signed_rank_exact_test(many, 101, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "exact signed rank: need at most 100 finite nonzero differences");
  }
  datamunge_stats_HypothesisTestResult_clear(&r);
}

static void test_association(void) {
  const double a[] = {1, 2, 3, 4}, c[] = {3, 3, 3, 3};
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  CHECK_OK(datamunge_stats_kendall_correlation_test(a, 4, a, 4, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.statistic == 6 && r.parameter1 == 4 && r.estimate1 == 1);
  CHECK_NEAR(r.p_value, 1.0 / 24, 1e-15);
  CHECK_STR(r.method, "Kendall rank correlation (exact permutation)");
  CHECK_STATUS(datamunge_stats_kendall_correlation_test(a, 4, c, 4, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Kendall test: both margins must vary");
  CHECK_STATUS(datamunge_stats_kendall_correlation_test(a, 4, a, 4, (datamunge_stats_Alternative)7, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  {
    const double t[] = {1, 1, 2, 3, 4, 4};
    CHECK_OK(datamunge_stats_kendall_correlation_test(t, 6, t, 6, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
    CHECK_STR(r.method, "Kendall rank correlation (tie-corrected normal approximation)");
    CHECK(r.p_value > 0 && r.p_value < 0.05);
  }

  CHECK_OK(datamunge_stats_quadrant_test(a, 4, a, 4, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.parameter1 == 4 && r.estimate1 == 1);
  CHECK_STR(r.method, "Median quadrant association (conditional Fisher exact)");
  CHECK_STATUS(datamunge_stats_quadrant_test(a, 4, a, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quadrant test: lengths differ");
  datamunge_stats_HypothesisTestResult_clear(&r);
}

static void test_groups(void) {
  const double g1[] = {1, 2}, g2[] = {3, 4}, g3[] = {5, 6, 7}, same[] = {1, 1};
  const double strided[] = {3, -1, 4, -1};
  datamunge_cvec_f64 groups[3], flat[2];
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  groups[0] = view(g1, 2), groups[1] = view(g2, 2), groups[2] = view(g3, 3);
  CHECK_OK(datamunge_stats_jonckheere_terpstra_test(groups, 2, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK(r.statistic == 4 && r.parameter1 == 4 && r.parameter2 == 4 && r.estimate1 == 1);
  CHECK_STR(r.method, "Jonckheere\xe2\x80\x93Terpstra ordered-groups test");
  /* Strided views read every other element. */
  {
    datamunge_stats_HypothesisTestResult s = datamunge_stats_HypothesisTestResult_init();
    datamunge_cvec_f64 alt[2];
    alt[0] = view(g1, 2);
    alt[1].data = strided, alt[1].size = 2, alt[1].stride = 2;
    CHECK_OK(datamunge_stats_jonckheere_terpstra_test(alt, 2, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &s));
    CHECK(s.statistic == r.statistic && s.p_value == r.p_value);
    datamunge_stats_HypothesisTestResult_clear(&s);
  }
  flat[0] = view(same, 2), flat[1] = view(same, 2);
  CHECK_OK(datamunge_stats_jonckheere_terpstra_test(flat, 2, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.p_value == 1 && r.statistic == 2 && r.estimate1 == 0.5);
  CHECK_STATUS(datamunge_stats_jonckheere_terpstra_test(groups, 1, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nonparametric test: need at least two groups");

  CHECK_OK(datamunge_stats_median_test(groups, 3, &r));
  CHECK(r.estimate1 == 4);
  CHECK_STR(r.method, "Mood median test (Pearson chi-square)");
  CHECK_OK(datamunge_stats_van_der_waerden_test(groups, 3, &r));
  CHECK(r.parameter1 == 2 && r.statistic > 0 && r.p_value > 0 && r.p_value < 1);
  CHECK_STR(r.method, "van der Waerden normal scores test");
  CHECK_STATUS(datamunge_stats_van_der_waerden_test(flat, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "van der Waerden test: no score variation");
  CHECK_OK(datamunge_stats_kruskal_wallis_test_groups(groups, 3, &r));
  CHECK(r.parameter1 == 2);
  datamunge_stats_HypothesisTestResult_clear(&r);
}

static void test_friedman(void) {
  const double b[] = {1, 2, 3}, ragged[] = {1, 2}, tied[] = {1, 1, 1};
  datamunge_cvec_f64 blocks[3];
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  blocks[0] = blocks[1] = blocks[2] = view(b, 3);
  CHECK_OK(datamunge_stats_friedman_test(blocks, 3, &r));
  CHECK_NEAR(r.statistic, 6, 1e-14);
  CHECK(r.parameter1 == 2 && r.parameter2 == 3);
  CHECK_NEAR(r.p_value, exp(-3.0), 1e-12);
  CHECK_STR(r.method, "Friedman rank sum test");
  blocks[2] = view(ragged, 2);
  CHECK_STATUS(datamunge_stats_friedman_test(blocks, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Friedman test: ragged blocks");
  blocks[0] = blocks[1] = blocks[2] = view(tied, 3);
  CHECK_STATUS(datamunge_stats_friedman_test(blocks, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Friedman test: no within-block variation");
  CHECK_STATUS(datamunge_stats_friedman_test(blocks, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Friedman test: need at least two blocks and treatments");
  datamunge_stats_HypothesisTestResult_clear(&r);
}

static void test_ecdf_plot(void) {
  const double x[] = {2, 1, 2, 3}, y[] = {0, 5}, bad[] = {NAN};
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_stats_empirical_cdf_plot(&b, bad, 1, y, 2, datamunge_text_of("x"), datamunge_text_of("y")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_empirical_cdf_plot(&b, x, 4, y, 2, datamunge_text_of("x"), datamunge_text_of("y")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.title.size == 23 && memcmp(v.title.data, "Empirical distributions", 23) == 0);
  CHECK(v.n_series == 2);
  if (v.n_series == 2) {
    /* x: (0,0) (1,0) (1,.25) (2,.25) (2,.75) (3,.75) (3,1) (5,1). */
    const double ex[] = {0, 1, 1, 2, 2, 3, 3, 5}, ey[] = {0, 0, .25, .25, .75, .75, 1, 1};
    CHECK(v.series[0].nx == 8 && v.series[0].ny == 8);
    for (size_t i = 0; i < 8 && v.series[0].nx == 8; ++i) CHECK(v.series[0].x[i] == ex[i] && v.series[0].y[i] == ey[i]);
    CHECK(v.series[1].nx == 6 && v.series[1].color.r == 182);
    CHECK(v.series[0].stroke_width == 2.0);
  }
  CHECK(v.settings->has_y_limits && v.settings->y_min == 0 && v.settings->y_max == 1.17);
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_sign_and_signed_rank();
  test_association();
  test_groups();
  test_friedman();
  test_ecdf_plot();
  return check_finish();
}
