/* C tests for stats/additional_tests.h. */
#include <datamunge/stats/additional_tests.h>

#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
  const double x[3] = {1, 2, 3}, y[1] = {0}, flat[4] = {2, 2, 2, 2};
  const size_t obs[2] = {1, 1}, obs2[2] = {2, 0}, obs3[2] = {0, 1};
  const double half[2] = {.5, .5}, sure[2] = {1, 0};
  const double lil[8] = {-1.2, 0.3, 0.8, -0.4, 2.1, 0.0, -0.7, 1.1};
  const double g1[2] = {1, 2}, g2[2] = {3, 4};
  const size_t t0[2] = {3, 1}, t1[2] = {1, 3}, t2[1] = {1}, big[2] = {200, 100};
  const double xd[8] = {1, 0, 1, 1, 1, 2, 1, 3}, zd[8] = {1, 4, 1, 5, 1, 6, 1, 7};
  const double yd[4] = {0.1, 0.9, 2.2, 2.8}, wd[4] = {4.0, 5.2, 5.9, 7.1};
  datamunge_cvec_f64 groups[2];
  datamunge_cvec_sz table[2];
  double p1, p2;

  /* z tests. */
  CHECK_OK(datamunge_stats_z_test_one_sample(x, 3, 1, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.statistic, 2 * sqrt(3.0), 1e-14);
  CHECK_NEAR(r.estimate1, 2, 0);
  CHECK_STR(r.method, "One-sample z test");
  CHECK_STATUS(datamunge_stats_z_test_one_sample(x, 3, 1, INFINITY, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "z test: null mean must be finite");
  CHECK_STATUS(datamunge_stats_z_test_one_sample(x, 3, 0, 0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "z test: standard deviation must be positive and finite");
  CHECK_OK(datamunge_stats_z_test_two_sample(x, 3, y, 1, 1, 1, 0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  CHECK_NEAR(r.statistic, sqrt(3.0), 1e-14);
  CHECK(r.estimate1 == 2 && r.estimate2 == 0 && r.alternative == DATAMUNGE_STATS_ALTERNATIVE_GREATER);
  CHECK_STATUS(datamunge_stats_z_test_two_sample(x, 3, y, 1, 1, 1, NAN, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "z test: null difference must be finite");

  /* Multinomial: n = 2 over (.5, .5) has masses .25, .5, .25. */
  CHECK_OK(datamunge_stats_multinomial_test(obs, 2, half, 2, 1000000, &r));
  CHECK_NEAR(r.statistic, .5, 1e-15);
  CHECK_NEAR(r.p_value, 1, 1e-15);
  CHECK_OK(datamunge_stats_multinomial_test(obs2, 2, half, 2, 1000000, &r));
  CHECK_NEAR(r.statistic, .25, 1e-15);
  CHECK_NEAR(r.p_value, .5, 1e-15);
  CHECK_OK(datamunge_stats_multinomial_test(obs3, 2, sure, 2, 1000000, &r));
  CHECK(r.statistic == 0 && r.p_value == 0);
  CHECK_STR(r.method, "Exact multinomial goodness-of-fit test");
  CHECK_STATUS(datamunge_stats_multinomial_test(obs, 2, half, 2, 2, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "multinomial test: state limit exceeded");
  CHECK_STATUS(datamunge_stats_multinomial_test(obs, 2, half, 1, 10, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multinomial test: mismatched counts and probabilities or invalid state limit");

  /* Chow test on two lines with different slopes. */
  CHECK_OK(datamunge_stats_chow_test(datamunge_cmat_f64_of(xd, 4, 2), yd, 4, datamunge_cmat_f64_of(zd, 4, 2), wd, 4,
                                     &r));
  CHECK(r.parameter1 == 2 && r.parameter2 == 4 && r.statistic > 0 && r.p_value > 0 && r.p_value < 1);
  CHECK_STR(r.method, "Chow test");
  CHECK_STATUS(datamunge_stats_chow_test(datamunge_cmat_f64_of(xd, 4, 2), yd, 3, datamunge_cmat_f64_of(zd, 4, 2), wd,
                                         4, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Chow test: incompatible designs or no residual degrees of freedom");

  /* Barnard is symmetric in the two samples; Boschloo's statistic is a Fisher p-value. */
  CHECK_OK(datamunge_stats_barnard_exact_test(7, 2, 3, 8, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  p1 = r.p_value;
  CHECK(r.statistic > 0 && p1 > 0 && p1 < 0.1);
  CHECK_OK(datamunge_stats_barnard_exact_test(2, 7, 8, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.p_value, p1, 1e-12);
  CHECK_STATUS(datamunge_stats_barnard_exact_test(0, 2, 0, 8, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(),
            "unconditional exact test: need two nonempty samples with at most 256 total observations");
  CHECK_OK(datamunge_stats_boschloo_exact_test(7, 2, 3, 8, DATAMUNGE_STATS_ALTERNATIVE_GREATER, &r));
  p2 = r.p_value;
  CHECK(p2 > 0 && p2 < 0.05 && r.statistic > 0 && r.statistic < 0.05);
  CHECK_OK(datamunge_stats_boschloo_exact_test(7, 2, 3, 8, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK_NEAR(r.p_value, 2 * p2, 1e-12);
  CHECK_STR(r.method, "Boschloo unconditional exact test");

  /* Shapiro-Wilk of three equally spaced values: W = 1, p = 1. */
  CHECK_OK(datamunge_stats_shapiro_wilk_test(x, 3, &r));
  CHECK_NEAR(r.statistic, 1, 1e-12);
  CHECK_NEAR(r.p_value, 1, 1e-9);
  CHECK_OK(datamunge_stats_shapiro_wilk_test(lil, 8, &r));
  CHECK(r.statistic > 0.8 && r.statistic < 1 && r.p_value > 0.05);
  CHECK_STATUS(datamunge_stats_shapiro_wilk_test(x, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_shapiro_wilk_test(flat, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shapiro–Wilk test: sample must have finite positive variance");

  /* Lilliefors: deterministic per seed. */
  CHECK_OK(datamunge_stats_lilliefors_test(lil, 8, 199, 7, &r));
  p1 = r.p_value;
  CHECK(r.parameter1 == 199 && p1 > 0.05 && p1 <= 1 && r.statistic > 0);
  CHECK_OK(datamunge_stats_lilliefors_test(lil, 8, 199, 7, &r));
  CHECK(r.p_value == p1);
  CHECK_STATUS(datamunge_stats_lilliefors_test(lil, 8, 0, 7, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lilliefors test: invalid simulation count");
  CHECK_STATUS(datamunge_stats_lilliefors_test(flat, 4, 10, 7, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lilliefors test: sample must have finite positive variance");

  /* Exact relabeling of {1, 2} | {3, 4}: scores 4, 1, 0, 0, 1, 4. */
  groups[0] = datamunge_cvec_f64_of(g1, 2), groups[1] = datamunge_cvec_f64_of(g2, 2);
  CHECK_OK(datamunge_stats_permutation_test_exact(groups, 2, 100, &r));
  CHECK_NEAR(r.statistic, 4, 1e-15);
  CHECK_NEAR(r.p_value, 1.0 / 3, 1e-15);
  CHECK(r.parameter1 == 6);
  CHECK_OK(datamunge_stats_kruskal_wallis_test_exact(groups, 2, 100, &r));
  CHECK_NEAR(r.statistic, 2.4, 1e-14);
  CHECK_NEAR(r.p_value, 1.0 / 3, 1e-15);
  CHECK_STR(r.method, "Exact Kruskal–Wallis permutation test");
  CHECK_STATUS(datamunge_stats_permutation_test_exact(groups, 2, 3, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "exact relabeling: state limit exceeded");
  CHECK_STATUS(datamunge_stats_permutation_test_exact(groups, 1, 3, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Fisher-Freeman-Halton on [[3, 1], [1, 3]]: masses (1, 16, 36, 16, 1) / 70. */
  table[0] = datamunge_cvec_sz_of(t0, 2), table[1] = datamunge_cvec_sz_of(t1, 2);
  CHECK_OK(datamunge_stats_fisher_exact_test_table(table, 2, 100, &r));
  CHECK_NEAR(r.statistic, 16.0 / 70, 1e-14);
  CHECK_NEAR(r.p_value, 34.0 / 70, 1e-14);
  CHECK(r.parameter1 == 5);
  CHECK_STR(r.method, "Fisher–Freeman–Halton exact test");
  CHECK_STATUS(datamunge_stats_fisher_exact_test_table(table, 2, 4, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fisher exact test: state limit exceeded");
  table[1] = datamunge_cvec_sz_of(t2, 1);
  CHECK_STATUS(datamunge_stats_fisher_exact_test_table(table, 2, 100, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fisher exact test: ragged table");
  table[1] = datamunge_cvec_sz_of(big, 2);
  CHECK_STATUS(datamunge_stats_fisher_exact_test_table(table, 2, 100, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fisher exact test: at most 256 observations");

  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
