/* C tests for datamunge/stats/permanova.h. */
#include <datamunge/stats/permanova.h>

#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* Bray-Curtis: rows (1, 0) and (0, 1) are 1 apart; identical rows 0. */
  const double ab[6] = {1, 0, 0, 1, 1, 0};
  double d3[9];
  CHECK_OK(datamunge_stats_bray_curtis_distances(datamunge_cmat_f64_of(ab, 3, 2), d3));
  CHECK(d3[1] == 1 && d3[2] == 0 && d3[3] == 1 && d3[0] == 0);
  const double neg[2] = {-1, 0};
  CHECK_STATUS(datamunge_stats_bray_curtis_distances(datamunge_cmat_f64_of(neg, 1, 2), d3), DATAMUNGE_INVALID_ARGUMENT);

  /* Factor columns: sorted levels a < b < c, baseline a. */
  const datamunge_text labels[6] = {{"b", 1}, {"a", 1}, {"c", 1}, {"a", 1}, {"b", 1}, {"c", 1}};
  double* cols = NULL;
  size_t k = 0;
  CHECK_OK(datamunge_stats_factor_term_columns(labels, 6, &cols, &k));
  CHECK(k == 2);
  CHECK(cols[0] == 1 && cols[1] == 0 && cols[2] == 0 && cols[3] == 0 && cols[4] == 0 && cols[5] == 1);
  datamunge_free(cols);
  CHECK_STATUS(datamunge_stats_factor_term_columns(labels, 0, &cols, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "factor_term: no labels");

  /* Points 0, 0.1, 0.2 (group a) and 10, 10.1, 10.2 (group b) on a line: strong group effect. */
  const double pos[6] = {0, 0.1, 0.2, 10, 10.1, 10.2};
  double d[36];
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) d[i * 6 + j] = fabs(pos[i] - pos[j]);
  const double group[6] = {0, 0, 0, 1, 1, 1};
  datamunge_stats_PermanovaTerm term = {{"g", 1}, datamunge_cmat_f64_of(group, 6, 1)};
  datamunge_stats_PermanovaOptions opt = {DATAMUNGE_STATS_PERMANOVA_BY_TERMS, 199, 1, NULL, 0, {NULL, NULL, 0}};
  datamunge_stats_Permanova p;
  CHECK_OK(datamunge_stats_permanova(datamunge_cmat_f64_of(d, 6, 6), &term, 1, &opt, &p));
  CHECK(p.row_count == 3 && p.permutations == 199);
  CHECK(p.rows[0].df == 1 && p.rows[1].df == 4 && p.rows[2].df == 5);
  CHECK(p.rows[0].term.size == 1 && p.rows[0].term.data[0] == 'g');
  CHECK(p.rows[1].term.size == 8 && memcmp(p.rows[1].term.data, "Residual", 8) == 0);
  /* SS total = sum of squared deviations from the mean (Euclidean distances). */
  CHECK_NEAR(p.rows[2].sum_of_squares, 150.04, 1e-9);
  CHECK_NEAR(p.rows[0].r_squared + p.rows[1].r_squared, 1.0, 1e-12);
  /* Only the 2 * 3! * 3! = 72 of 720 relabellings that keep the groups reach F; p small. */
  CHECK(p.rows[0].p_value < 0.2);
  CHECK(isnan(p.rows[1].f) && isnan(p.rows[2].p_value));
  datamunge_stats_Permanova_clear(&p);
  /* Explicit identity permutation: p-value (1 + 1) / 2. */
  const size_t ident[6] = {0, 1, 2, 3, 4, 5};
  const size_t* rows[1] = {ident};
  const size_t sizes[1] = {6};
  opt.permutation_matrix.rows = rows;
  opt.permutation_matrix.sizes = sizes;
  opt.permutation_matrix.count = 1;
  CHECK_OK(datamunge_stats_permanova(datamunge_cmat_f64_of(d, 6, 6), &term, 1, &opt, &p));
  CHECK(p.rows[0].p_value == 1.0 && p.permutations == 1);
  datamunge_stats_Permanova_clear(&p);
  const size_t bad[6] = {0, 0, 2, 3, 4, 5};
  rows[0] = bad;
  CHECK_STATUS(datamunge_stats_permanova(datamunge_cmat_f64_of(d, 6, 6), &term, 1, &opt, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "permutation_matrix rows must be permutations of 0..n-1");

  /* Dispersion: both groups have the same spread -> F = 0, equal mean distances. */
  const datamunge_text gl[6] = {{"x", 1}, {"x", 1}, {"x", 1}, {"y", 1}, {"y", 1}, {"y", 1}};
  datamunge_stats_DispersionOptions dop = {DATAMUNGE_STATS_DISPERSION_CENTER_CENTROID, false, 0, 1, {NULL, NULL, 0}};
  datamunge_stats_Dispersion disp;
  CHECK_OK(datamunge_stats_dispersion_test(datamunge_cmat_f64_of(d, 6, 6), gl, 6, &dop, &disp));
  CHECK(disp.group_count == 2 && disp.group_rows[0] == 0 && disp.group_rows[1] == 3);
  CHECK_NEAR(disp.distances[0], 0.1, 1e-9);
  CHECK_NEAR(disp.distances[1], 0.0, 1e-7);
  CHECK_NEAR(disp.group_mean_distances[0], disp.group_mean_distances[1], 1e-9);
  CHECK(disp.df_groups == 1 && disp.df_residual == 4);
  CHECK(isnan(disp.permutation_p_value) && disp.permutations == 0);
  datamunge_stats_Dispersion_clear(&disp);
  CHECK_STATUS(datamunge_stats_dispersion_test(datamunge_cmat_f64_of(d, 6, 6), gl, 5, &dop, &disp),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dispersion_test: one group label per observation");
  CHECK_STATUS(datamunge_stats_dispersion_test(datamunge_cmat_f64_of(d, 1, 1), gl, 1, &dop, &disp),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dispersion_test: distances must be a square matrix with n >= 2");
  return check_finish();
}
