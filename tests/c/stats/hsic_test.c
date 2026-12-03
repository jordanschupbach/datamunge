/* C tests for datamunge/stats/hsic.h. */
#include <datamunge/stats/hsic.h>

#include "../check.h"

#include <math.h>

int main(void) {
  double x[12], y[12], z[12];
  for (int i = 0; i < 12; ++i) {
    x[i] = i;
    y[i] = (i - 5.5) * (i - 5.5); /* dependent on x */
    z[i] = (i * 7) % 12;
  }
  datamunge_cmat_f64 v[2] = {datamunge_cmat_f64_of(x, 12, 1), datamunge_cmat_f64_of(y, 12, 1)};
  datamunge_stats_HsicOptions o = {DATAMUNGE_STATS_HSIC_GAUSSIAN, 1.0, 1.0, 0, 1};
  double bw[3];
  datamunge_stats_Hsic r;
  CHECK_OK(datamunge_stats_hsic(v, 2, &o, bw, &r));
  CHECK(r.n == 12 && r.statistic > 0);
  CHECK_NEAR(r.scaled_statistic, 12 * r.statistic, 1e-15);
  CHECK(bw[0] > 0 && bw[1] > 0);
  CHECK(r.gamma_p_value >= 0 && r.gamma_p_value <= 1);
  CHECK(isnan(r.permutation_p_value) && r.permutations == 0);
  /* Median heuristic of 0..11: upper median squared distance 16 (66 pairs), bw = sqrt(8). */
  CHECK_NEAR(bw[0], sqrt(16.0 / 2), 1e-15);
  /* Symmetric in the variables. */
  datamunge_cmat_f64 w[2] = {v[1], v[0]};
  datamunge_stats_Hsic r2;
  CHECK_OK(datamunge_stats_hsic(w, 2, &o, bw, &r2));
  CHECK_NEAR(r2.statistic, r.statistic, 1e-15);
  /* Permutation test with a fixed bandwidth and the discrete kernel. */
  o.kernel = DATAMUNGE_STATS_HSIC_GAUSSIAN_FIXED;
  o.bandwidth = 2;
  o.permutations = 49;
  CHECK_OK(datamunge_stats_hsic(v, 2, &o, bw, &r));
  CHECK(bw[0] == 2 && r.permutations == 49 && r.permutation_p_value > 0 && r.permutation_p_value <= 1);
  o.kernel = DATAMUNGE_STATS_HSIC_DISCRETE;
  datamunge_cmat_f64 three[3] = {v[0], v[1], datamunge_cmat_f64_of(z, 12, 1)};
  o.permutations = 0;
  CHECK_OK(datamunge_stats_hsic(three, 3, &o, bw, &r));
  CHECK(isnan(bw[2]));
  /* Errors. */
  CHECK_STATUS(datamunge_stats_hsic(v, 1, &o, bw, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hsic: need at least two variables");
  datamunge_cmat_f64 small[2] = {datamunge_cmat_f64_of(x, 3, 1), datamunge_cmat_f64_of(y, 3, 1)};
  CHECK_STATUS(datamunge_stats_hsic(small, 2, &o, bw, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hsic: need n >= 2d observations");
  datamunge_cmat_f64 uneven[2] = {datamunge_cmat_f64_of(x, 12, 1), datamunge_cmat_f64_of(y, 11, 1)};
  CHECK_STATUS(datamunge_stats_hsic(uneven, 2, &o, bw, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hsic: variables need the same number of rows");
  o.bandwidth = 0;
  CHECK_STATUS(datamunge_stats_hsic(v, 2, &o, bw, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hsic: bandwidth and bandwidth_scale must be positive");
  y[3] = INFINITY;
  o.bandwidth = 1;
  CHECK_STATUS(datamunge_stats_hsic(v, 2, &o, bw, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hsic: values must be finite");
  return check_finish();
}
