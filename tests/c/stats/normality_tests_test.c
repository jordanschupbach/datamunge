/* C tests for stats/normality_tests.h. */
#include <datamunge/stats/normality_tests.h>

#include "../check.h"

int main(void) {
  const double sym[5] = {-2, -1, 0, 1, 2};
  const double ten[10] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
  const double flat[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  datamunge_stats_MomentNormalityResult r;

  /* Symmetric data: zero skewness; excess kurtosis -1.3 so JB = 5 * 1.69 / 24. */
  CHECK_OK(datamunge_stats_jarque_bera_test(sym, 5, &r));
  CHECK_NEAR(r.skewness_contribution, 0.0, 1e-15);
  CHECK_NEAR(r.kurtosis_contribution, 5.0 * 1.69 / 24.0, 1e-12);
  CHECK_NEAR(r.statistic, r.skewness_contribution + r.kurtosis_contribution, 1e-15);
  CHECK_NEAR(r.p_value, exp(-r.statistic / 2), 1e-15);

  CHECK_OK(datamunge_stats_dagostino_pearson_test(ten, 10, &r));
  CHECK_NEAR(r.skewness_contribution, 0.0, 1e-15);
  CHECK(r.kurtosis_contribution > 0 && r.p_value > 0 && r.p_value < 1);
  CHECK_NEAR(r.p_value, exp(-r.statistic / 2), 1e-15);

  CHECK_STATUS(datamunge_stats_dagostino_pearson_test(sym, 5, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dagostino_pearson_test: need at least eight observations");
  CHECK_STATUS(datamunge_stats_dagostino_pearson_test(flat, 8, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_jarque_bera_test(sym, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
