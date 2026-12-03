/* C tests for stats/compositional (log-ratio transforms, Aitchison geometry, zero replacement). */
#include <datamunge/stats/compositional.h>

#include "../check.h"

#include <math.h>

int main(void) {
  const double x[6] = {1, 2, 5, 2, 2, 4}, counts[9] = {0, 3, 7, 4, 1, 5, 2, 2, 2};
  double       out[9], back[6], basis[6], d = 0, center[3];
  datamunge_stats_CountZeroOptions o = datamunge_stats_CountZeroOptions_default();
  const datamunge_cmat_f64 X = datamunge_cmat_f64_of(x, 2, 3);
  size_t i;

  CHECK(o.method == DATAMUNGE_STATS_COUNT_ZERO_GEOMETRIC_BAYESIAN && o.fraction == 0.65 && o.adjust == 1);
  CHECK_OK(datamunge_stats_closure(X, 1.0, out));
  CHECK_NEAR(out[0], 0.125, 1e-15);
  CHECK_NEAR(out[2], 0.625, 1e-15);
  CHECK_STATUS(datamunge_stats_closure(X, 0.0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "closure: total must be positive");

  /* clr rows sum to zero and invert to the closed composition. */
  CHECK_OK(datamunge_stats_clr(X, out));
  CHECK_NEAR(out[0] + out[1] + out[2], 0.0, 1e-15);
  CHECK_OK(datamunge_stats_clr_inverse(datamunge_cmat_f64_of(out, 2, 3), back));
  CHECK_NEAR(back[3], 0.25, 1e-15);
  CHECK_NEAR(back[5], 0.5, 1e-15);

  /* alr against the last part: log(1/5), log(2/5). */
  CHECK_OK(datamunge_stats_alr(X, DATAMUNGE_STATS_LAST_PART, out));
  CHECK_NEAR(out[0], log(0.2), 1e-15);
  CHECK_NEAR(out[1], log(0.4), 1e-15);
  CHECK_OK(datamunge_stats_alr_inverse(datamunge_cmat_f64_of(out, 2, 2), DATAMUNGE_STATS_LAST_PART, back));
  CHECK_NEAR(back[2], 0.625, 1e-15);
  CHECK_STATUS(datamunge_stats_alr(X, 7, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alr: reference part out of range");

  /* Helmert basis columns are orthonormal; ilr round-trips. */
  CHECK_OK(datamunge_stats_ilr_basis(3, DATAMUNGE_STATS_ILR_HELMERT, basis));
  CHECK_NEAR(basis[0] * basis[0] + basis[2] * basis[2] + basis[4] * basis[4], 1.0, 1e-15);
  CHECK_NEAR(basis[0] * basis[1] + basis[2] * basis[3] + basis[4] * basis[5], 0.0, 1e-15);
  CHECK_OK(datamunge_stats_ilr(X, datamunge_cmat_f64_of(basis, 3, 2), out));
  CHECK_OK(datamunge_stats_ilr_inverse(datamunge_cmat_f64_of(out, 2, 2), datamunge_cmat_f64_of(basis, 3, 2), back));
  CHECK_NEAR(back[1], 0.25, 1e-15);
  CHECK_STATUS(datamunge_stats_ilr_basis(1, DATAMUNGE_STATS_ILR_PIVOT, basis), DATAMUNGE_INVALID_ARGUMENT);
  {
    const double partition[2] = {1, -1};
    CHECK_OK(datamunge_stats_balance_basis(datamunge_cmat_f64_of(partition, 2, 1), out));
    CHECK_NEAR(out[0], sqrt(0.5), 1e-15);
    CHECK_NEAR(out[1], -sqrt(0.5), 1e-15);
  }

  /* Distances are scale-invariant: row 2 is row 1 perturbed, the matrix is symmetric. */
  {
    const double a[3] = {1, 2, 5}, b[3] = {10, 20, 50};
    CHECK_OK(datamunge_stats_aitchison_distance(a, 3, b, 3, &d));
    CHECK_NEAR(d, 0.0, 1e-14);
    CHECK_STATUS(datamunge_stats_aitchison_distance(a, 3, b, 2, &d), DATAMUNGE_INVALID_ARGUMENT);
  }
  CHECK_OK(datamunge_stats_aitchison_distances(X, out));
  CHECK(out[0] == 0 && out[1] == out[2] && out[1] > 0);

  CHECK_OK(datamunge_stats_compositional_center(X, center));
  CHECK_NEAR(center[0] + center[1] + center[2], 1.0, 1e-15);
  CHECK_OK(datamunge_stats_variation_matrix(X, out));
  CHECK(out[0] == 0 && out[1] == out[3]);
  CHECK_OK(datamunge_stats_total_variance(X, &d));
  CHECK(d > 0);
  CHECK_STATUS(datamunge_stats_variation_matrix(datamunge_cmat_f64_of(x, 1, 3), out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "variation_matrix: need at least 2 rows");

  /* Zero replacement keeps nonzero ratios and removes zeros. */
  {
    const double limits[3] = {1, 1, 1};
    CHECK_OK(datamunge_stats_multiplicative_replacement(datamunge_cmat_f64_of(counts, 2, 3), limits, 3, 0.65, out));
    CHECK(out[0] > 0);
    CHECK_NEAR(out[2] / out[1], 7.0 / 3.0, 1e-14);
  }
  for (i = 0; i < 4; ++i) {
    double row = 0;
    size_t j;
    o.method = (datamunge_stats_CountZeroMethod)i;
    CHECK_OK(datamunge_stats_count_zero_replacement(datamunge_cmat_f64_of(counts, 3, 3), &o, out));
    for (j = 0; j < 3; ++j) row += out[j];
    CHECK(out[0] > 0);
    CHECK_NEAR(row, 1.0, 1e-14);
  }
  CHECK_STATUS(datamunge_stats_count_zero_replacement(datamunge_cmat_f64_of(counts, 1, 3), &o, out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "count_zero_replacement: need at least 2 rows and 2 columns");
  return check_finish();
}
