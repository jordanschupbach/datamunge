/* C tests for datamunge/stats/knockoffs.h. */
#include <datamunge/stats/knockoffs.h>

#include <math.h>

#include "../check.h"

/* W_j = |x_j . y| - |k_j . y|. */
static datamunge_status stat(datamunge_cmat_f64 x, datamunge_cmat_f64 k, const double* y, size_t n, double* w,
                             void* user) {
  (void)user;
  for (size_t j = 0; j < x.cols; ++j) {
    double a = 0, b = 0;
    for (size_t i = 0; i < n; ++i) {
      a += x.data[i * x.row_stride + j * x.col_stride] * y[i];
      b += k.data[i * k.row_stride + j * k.col_stride] * y[i];
    }
    w[j] = fabs(a) - fabs(b);
  }
  return DATAMUNGE_OK;
}

int main(void) {
  /* Identity covariance: equicorrelated s = min(1, 2) = 1, shrunk by 1e-8 so 2I - diag(s) stays PD. */
  const double id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  double s[3];
  CHECK_OK(datamunge_stats_knockoff_diagonal(datamunge_cmat_f64_of(id, 3, 3), DATAMUNGE_STATS_KNOCKOFF_SCALE_EQUICORRELATED,
                                             s));
  CHECK_NEAR(s[0], 1.0, 1e-7);
  CHECK(s[0] < 1.0);
  /* SDP on an equicorrelated matrix (rho = 0.5): optimum s = min(1, 2 (1 - rho)) = 1. */
  const double eq[4] = {1, 0.5, 0.5, 1};
  CHECK_OK(datamunge_stats_knockoff_diagonal(datamunge_cmat_f64_of(eq, 2, 2), DATAMUNGE_STATS_KNOCKOFF_SCALE_SDP, s));
  CHECK_NEAR(s[0], 1.0, 1e-4);
  CHECK_NEAR(s[1], 1.0, 1e-4);
  const double asym[4] = {1, 0.5, 0.4, 1};
  CHECK_STATUS(datamunge_stats_knockoff_diagonal(datamunge_cmat_f64_of(asym, 2, 2), DATAMUNGE_STATS_KNOCKOFF_SCALE_SDP, s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knockoffs: covariance must be symmetric");
  const double indef[4] = {1, 2, 2, 1};
  CHECK_STATUS(datamunge_stats_knockoff_diagonal(datamunge_cmat_f64_of(indef, 2, 2), DATAMUNGE_STATS_KNOCKOFF_SCALE_SDP,
                                                 s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knockoffs: covariance must be positive definite");

  /* With s = 0 the knockoffs equal the predictors (conditional covariance 0). */
  const double x[6] = {1, 2, 3, 4, 5, 6};
  const double mean[2] = {0, 0};
  const double zero[2] = {0, 0};
  datamunge_stats_GaussianKnockoffOptions o = {DATAMUNGE_STATS_KNOCKOFF_SCALE_SDP, zero, 2, 3};
  datamunge_stats_GaussianKnockoffs d;
  CHECK_OK(datamunge_stats_gaussian_knockoffs(datamunge_cmat_f64_of(x, 3, 2), mean, 2, datamunge_cmat_f64_of(eq, 2, 2),
                                              &o, &d));
  CHECK(d.rows == 3 && d.cols == 2);
  for (int i = 0; i < 6; ++i) CHECK(d.knockoffs[i] == x[i]);
  datamunge_stats_GaussianKnockoffs_clear(&d);
  o.diagonal = NULL;
  o.diagonal_size = 0;
  CHECK_OK(datamunge_stats_gaussian_knockoffs(datamunge_cmat_f64_of(x, 3, 2), mean, 2, datamunge_cmat_f64_of(eq, 2, 2),
                                              &o, &d));
  CHECK(d.knockoffs[0] != x[0]);
  datamunge_stats_GaussianKnockoffs_clear(&d);
  CHECK_STATUS(datamunge_stats_gaussian_knockoffs(datamunge_cmat_f64_of(x, 3, 2), mean, 1,
                                                  datamunge_cmat_f64_of(eq, 2, 2), &o, &d),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knockoffs: predictors, mean and covariance dimensions disagree");

  /* Threshold: W = {5, 4, 3, -1}; knockoff+ at fdr 0.5: t = 3 gives (1 + 0) / 3. */
  const double w[4] = {5, 4, 3, -1};
  double t = 0;
  CHECK_OK(datamunge_stats_knockoff_threshold(w, 4, 0.5, true, &t));
  CHECK(t == 3);
  CHECK_OK(datamunge_stats_knockoff_threshold(w, 4, 0.1, true, &t));
  CHECK(isinf(t));
  CHECK_OK(datamunge_stats_knockoff_threshold(w, 4, 0.3, false, &t));
  CHECK(t == 3);
  CHECK_STATUS(datamunge_stats_knockoff_threshold(w, 4, 1.0, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knockoffs: statistics must be finite and fdr in (0, 1)");

  /* Filter: one call through the callback, selected indices ascending. */
  const double y[3] = {1, -1, 2};
  datamunge_stats_KnockoffFilterOptions fo = {0.5, true, o};
  datamunge_stats_KnockoffFilterResult r;
  CHECK_OK(datamunge_stats_knockoff_filter(datamunge_cmat_f64_of(x, 3, 2), y, 3, mean, 2,
                                           datamunge_cmat_f64_of(eq, 2, 2), stat, NULL, &fo, &r));
  CHECK(r.draw.rows == 3 && r.selected_count <= 2);
  datamunge_stats_KnockoffFilterResult_clear(&r);
  CHECK_STATUS(datamunge_stats_knockoff_filter(datamunge_cmat_f64_of(x, 3, 2), y, 3, mean, 2,
                                               datamunge_cmat_f64_of(eq, 2, 2), NULL, NULL, &fo, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "knockoffs: statistic is empty or response is invalid");
  return check_finish();
}
