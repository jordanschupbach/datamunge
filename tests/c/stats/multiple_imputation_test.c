/** @file multiple_imputation_test.c
 *  @brief C tests for MICE, Rubin's rules and tipping-point analysis (multiple_imputation.h). */
#include <datamunge/stats/multiple_imputation.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

#include <math.h>
#include <string.h>

/* Analysis: mean of column 0 with its squared standard error. */
static datamunge_status mean_analysis(void* user, datamunge_cmat_f64 d, double** est, size_t* count, double** cov,
                                      size_t* rows, size_t* cols) {
  (void)user;
  double s = 0, s2 = 0;
  for (size_t i = 0; i < d.rows; ++i) {
    const double v = d.data[(ptrdiff_t)i * d.row_stride];
    s += v;
    s2 += v * v;
  }
  const double n = (double)d.rows, mean = s / n;
  *est = (double*)datamunge_alloc(sizeof(double));
  *cov = (double*)datamunge_alloc(sizeof(double));
  (*est)[0] = mean;
  (*cov)[0] = (s2 / n - mean * mean) / n + 1e-6;
  *count = *rows = *cols = 1;
  return DATAMUNGE_OK;
}

int main(void) {
  /* Two correlated columns with missing values in each. */
  enum { N = 12, P = 2 };
  double data[N * P];
  for (int i = 0; i < N; ++i) {
    data[i * P] = i;
    data[i * P + 1] = 2 * i + (i % 3) * 0.1;
  }
  data[3 * P] = NAN;
  data[7 * P + 1] = NAN;
  data[10 * P + 1] = NAN;
  datamunge_random_SplitMix64 e;
  datamunge_random_SplitMix64_seed(&e, 7);
  datamunge_random_Source src = datamunge_random_SplitMix64_source(&e);
  const datamunge_stats_MiceOptions o = {3, 4, 3, NULL, 0, NULL, 0, NULL, 0, 1e-5};
  datamunge_stats_MiceResult r;
  CHECK_OK(datamunge_stats_mice_impute(datamunge_cmat_f64_of(data, N, P), &src, &o, &r));
  CHECK(r.imputations == 3 && r.incomplete_count == 2 && r.incomplete_columns[0] == 0);
  /* pmm imputes observed values only. */
  int observed = 0;
  for (int i = 0; i < N; ++i)
    if (i != 3 && r.completed[3 * P] == data[i * P]) observed = 1;
  CHECK(observed);
  CHECK(isnan(r.chain_means[0 * P + 0]) == 0 && !isnan(r.completed[2 * N * P + 7 * P + 1]));
  CHECK(r.completed[0] == 0 && r.completed[N * P + 5 * P + 1] == data[5 * P + 1]);
  datamunge_stats_MiceResult_clear(&r);
  const datamunge_stats_MiceOptions bad = {0, 4, 3, NULL, 0, NULL, 0, NULL, 0, 1e-5};
  CHECK_STATUS(datamunge_stats_mice_impute(datamunge_cmat_f64_of(data, N, P), &src, &bad, &r), DATAMUNGE_INVALID_ARGUMENT);

  /* Rubin's rules: identical estimates give zero between-variance and infinite df. */
  const double e1[2] = {1, 2}, e2[2] = {1, 2}, e3[2] = {3, 2};
  const double c[4] = {0.5, 0.1, 0.1, 0.4};
  const double* est[3] = {e1, e2, e3};
  const size_t sizes[3] = {2, 2, 2};
  const datamunge_cmat_f64 covs[3] = {datamunge_cmat_f64_of(c, 2, 2), datamunge_cmat_f64_of(c, 2, 2),
                                      datamunge_cmat_f64_of(c, 2, 2)};
  datamunge_stats_RubinPooling pool;
  CHECK_OK(datamunge_stats_pool_rubin(est, sizes, 3, covs, 3, INFINITY, 0.95, &pool));
  CHECK_NEAR(pool.parameters[0].estimate, 5.0 / 3, 1e-15);
  CHECK_NEAR(pool.parameters[0].between, 4.0 / 3, 1e-15);
  CHECK_NEAR(pool.parameters[0].total, 0.5 + (4.0 / 3) * (4.0 / 3), 1e-14);
  CHECK(pool.parameters[1].between == 0 && isinf(pool.parameters[1].df));
  datamunge_stats_PooledWaldTest w;
  const size_t idx[1] = {0};
  CHECK_OK(datamunge_stats_pooled_wald_test(pool.estimate, pool.within, pool.between, 2, 3, INFINITY, idx, 1, &w));
  CHECK(w.df1 == 1 && w.p_value > 0 && w.p_value < 1);
  const size_t dup[2] = {0, 0};
  CHECK_STATUS(datamunge_stats_pooled_wald_test(pool.estimate, pool.within, pool.between, 2, 3, INFINITY, dup, 2, &w),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_RubinPooling_clear(&pool);
  CHECK_STATUS(datamunge_stats_pool_rubin(est, sizes, 1, covs, 1, INFINITY, 0.95, &pool), DATAMUNGE_INVALID_ARGUMENT);

  /* Tipping point: shifting the imputed column-0 values moves the pooled mean upward. */
  const double deltas[3] = {0, 5, 10};
  datamunge_stats_TippingPointOptions to;
  memset(&to, 0, sizeof to);
  to.column = 0;
  to.deltas = deltas;
  to.delta_count = 3;
  to.alpha = 0.05;
  to.complete_df = INFINITY;
  to.mice = o;
  to.seed = 1;
  datamunge_stats_TippingPointResult tp;
  CHECK_OK(datamunge_stats_tipping_point_analysis(datamunge_cmat_f64_of(data, N, P), mean_analysis, NULL, &to, &tp));
  CHECK(tp.count == 3 && tp.results[2].estimate > tp.results[0].estimate);
  CHECK(!tp.has_null_delta);
  datamunge_stats_TippingPointResult_clear(&tp);
  CHECK_STATUS(datamunge_stats_tipping_point_analysis(datamunge_cmat_f64_of(data, N, P), NULL, NULL, &to, &tp),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
