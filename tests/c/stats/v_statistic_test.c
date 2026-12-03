/* C tests for datamunge/stats/v_statistic.h. */
#include <datamunge/stats/v_statistic.h>

#include <math.h>

#include "../check.h"

static datamunge_status product(const double* args, size_t m, double* out, void* user) {
  (void)user;
  double p = 1;
  for (size_t i = 0; i < m; ++i) p *= args[i];
  *out = p;
  return DATAMUNGE_OK;
}

int main(void) {
  const double x[4] = {1, 2, 3, 6};
  datamunge_stats_VStatistic v;
  const datamunge_stats_VStatisticOptions exact = {0, 42};
  CHECK_OK(datamunge_stats_VStatistic_init(&v, 2, exact));
  datamunge_stats_VStatisticResult r;
  CHECK_OK(datamunge_stats_VStatistic_run(&v, x, 4, datamunge_stats_empirical_variance_kernel, NULL, &r));
  /* Population variance of {1, 2, 3, 6}: mean 3, squares 4 + 1 + 0 + 9 = 14 -> 3.5. */
  CHECK(r.exact && r.num_terms == 16 && r.degree == 2);
  CHECK_NEAR(r.estimate, 3.5, 1e-12);
  CHECK_OK(datamunge_stats_VStatistic_run(&v, x, 4, product, NULL, &r));
  CHECK_NEAR(r.estimate, 9, 1e-12); /* mean^2 */

  datamunge_stats_VStatisticTrace t;
  CHECK_OK(datamunge_stats_VStatistic_trace(&v, x, 4, product, NULL, 3, &t));
  CHECK(t.term_count == 3 && t.indices[0] == 0 && t.indices[1] == 0 && t.indices[5] == 2 && t.values[2] == 3);
  CHECK(t.arguments[3] == 2 && t.result.num_terms == 16);
  datamunge_stats_VStatisticTrace_free(&t);

  const datamunge_stats_VStatisticOptions mc = {5000, 7};
  CHECK_OK(datamunge_stats_VStatistic_init(&v, 2, mc));
  CHECK_OK(datamunge_stats_VStatistic_run(&v, x, 4, datamunge_stats_empirical_variance_kernel, NULL, &r));
  CHECK(!r.exact && r.num_terms == 5000);
  CHECK_NEAR(r.estimate, 3.5, 0.3);

  CHECK_STATUS(datamunge_stats_VStatistic_init(&v, 0, exact), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_stats_VStatisticOptions huge = {5000001, 1};
  CHECK_STATUS(datamunge_stats_VStatistic_init(&v, 2, huge), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_stats_VStatistic_init(&v, 2, exact));
  CHECK_STATUS(datamunge_stats_VStatistic_run(&v, x, 0, product, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "VStatistic empty sample/kernel");
  const double pair[2] = {1, 3};
  double k = 0;
  CHECK_OK(datamunge_stats_empirical_variance_kernel(pair, 2, &k, NULL));
  CHECK(k == 2);
  CHECK_STATUS(datamunge_stats_empirical_variance_kernel(pair, 1, &k, NULL), DATAMUNGE_INVALID_ARGUMENT);

  double s[2000];
  CHECK_OK(datamunge_stats_v_statistic_example_sample(2000, 20240915, s));
  double m = 0, q = 0;
  for (size_t i = 0; i < 2000; ++i) m += s[i] / 2000;
  for (size_t i = 0; i < 2000; ++i) q += (s[i] - m) * (s[i] - m) / 2000;
  CHECK(fabs(m) < 0.2 && fabs(q - 4) < 0.5);
  CHECK_STATUS(datamunge_stats_v_statistic_example_sample(1000001, 1, NULL), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
