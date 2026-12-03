/** @file delong_test.c
 *  @brief C tests of the DeLong AUC covariance and paired test. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/delong.h>

#include <math.h>
#include <stddef.h>

int main(void) {
  const int truth[] = {0, 0, 1, 1, 0, 1};
  const double perfect[] = {0.1, 0.2, 0.8, 0.9, 0.3, 0.7};
  const double reversed[] = {0.9, 0.8, 0.2, 0.1, 0.7, 0.3};
  const double flat[] = {1, 1, 1, 1, 1, 1};
  const double mixed[] = {0.1, 0.5, 0.4, 0.9, 0.3, 0.7};
  const double* curves[] = {perfect, reversed, flat, mixed};
  const size_t lengths[] = {6, 6, 6, 6};
  const int bad[] = {0, 0, 1, 2, 0, 1};
  double *areas = NULL, *cov = NULL;
  datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();

  CHECK_OK(datamunge_stats_delong_auc_covariance(truth, 6, curves, lengths, 4, &areas, &cov));
  CHECK_NEAR(areas[0], 1.0, 0);
  CHECK_NEAR(areas[1], 0.0, 0);
  CHECK_NEAR(areas[2], 0.5, 0);
  CHECK_NEAR(areas[3], 8.0 / 9.0, 1e-15);
  CHECK_NEAR(cov[0], 0.0, 0);
  CHECK_NEAR(cov[2 * 4 + 2], 0.0, 0);
  CHECK(cov[3 * 4 + 3] > 0);
  CHECK(cov[1 * 4 + 3] == cov[3 * 4 + 1]);
  datamunge_free(areas);
  datamunge_free(cov);

  CHECK_OK(datamunge_stats_delong_auc_test(truth, 6, mixed, 6, mixed, 6, 0.95, &r));
  CHECK_NEAR(r.statistic, 0.0, 0);
  CHECK_NEAR(r.p_value, 1.0, 0);
  CHECK_STR(r.method, "Paired DeLong ROC AUC test");
  CHECK_OK(datamunge_stats_delong_auc_test(truth, 6, perfect, 6, mixed, 6, 0.95, &r));
  CHECK_NEAR(r.estimate1, 1.0, 0);
  CHECK_NEAR(r.estimate2, 8.0 / 9.0, 1e-15);
  CHECK(r.statistic > 0);
  CHECK(r.conf_int_lower < 1.0 / 9.0 && r.conf_int_upper > 1.0 / 9.0 && r.conf_int_upper <= 1.0);

  CHECK_STATUS(datamunge_stats_delong_auc_covariance(truth, 6, curves, lengths, 0, &areas, &cov),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeLong AUC: need at least one score vector");
  CHECK(areas == NULL && cov == NULL);
  CHECK_STATUS(datamunge_stats_delong_auc_covariance(bad, 6, curves, lengths, 1, &areas, &cov),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeLong AUC: labels must be 0 or 1");
  CHECK_STATUS(datamunge_stats_delong_auc_test(truth, 3, mixed, 3, mixed, 3, 0.95, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeLong AUC: need at least two cases and two controls");
  CHECK_STATUS(datamunge_stats_delong_auc_test(truth, 6, mixed, 5, mixed, 6, 0.95, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DeLong AUC: score length must equal the number of labels");
  datamunge_stats_HypothesisTestResult_clear(&r);
  return check_finish();
}
