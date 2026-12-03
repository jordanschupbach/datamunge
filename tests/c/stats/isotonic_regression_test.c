/* C tests for datamunge/stats/isotonic_regression.h. */
#include <datamunge/stats/isotonic_regression.h>

#include "../check.h"

int main(void) {
  const double x[] = {1, 2, 3, 4, 5};
  const double y[] = {1, 3, 2, 4, 3.5};
  datamunge_stats_IsotonicModel m;
  CHECK_OK(datamunge_stats_fit_isotonic(x, y, 5, DATAMUNGE_STATS_ISOTONIC_INCREASING, NULL, 0, &m));
  /* PAVA: 1 | 2.5 2.5 | 3.75 3.75 */
  CHECK(m.fitted_count == 5 && m.block_count == 3);
  CHECK(m.fitted[0] == 1 && m.fitted[1] == 2.5 && m.fitted[2] == 2.5 && m.fitted[3] == 3.75 && m.fitted[4] == 3.75);
  CHECK(m.blocks[1].first_x == 2 && m.blocks[1].last_x == 3 && m.blocks[1].observations == 2);
  double p = 0;
  CHECK_OK(datamunge_stats_isotonic_predict(m.blocks, m.block_count, 0.0, &p));
  CHECK(p == 1);
  CHECK_OK(datamunge_stats_isotonic_predict(m.blocks, m.block_count, 3.9, &p));
  CHECK(p == 2.5);
  CHECK_OK(datamunge_stats_isotonic_predict(m.blocks, m.block_count, 100.0, &p));
  CHECK(p == 3.75);
  CHECK_STATUS(datamunge_stats_isotonic_predict(m.blocks, m.block_count, NAN, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "isotonic regression: query must be finite");
  CHECK_STATUS(datamunge_stats_isotonic_predict(m.blocks, 0, 1.0, &p), DATAMUNGE_LOGIC_ERROR);
  CHECK_STR(datamunge_last_error(), "isotonic regression: model has no fitted blocks");
  datamunge_stats_IsotonicModel_free(&m);
  CHECK(m.blocks == NULL);

  /* Weighted, decreasing: (2*1 + 1*3)/3 pooled with order violation. */
  const double w[] = {2, 1, 1, 1, 1};
  const double yd[] = {1, 3, 0, 0, -1};
  CHECK_OK(datamunge_stats_fit_isotonic(x, yd, 5, DATAMUNGE_STATS_ISOTONIC_DECREASING, w, 5, &m));
  CHECK_NEAR(m.fitted[0], 5.0 / 3.0, 1e-15);
  CHECK_NEAR(m.fitted[1], 5.0 / 3.0, 1e-15);
  CHECK(m.fitted[2] == 0 && m.fitted[4] == -1);
  CHECK(m.block_count == 3 && m.blocks[1].observations == 2);
  datamunge_stats_IsotonicModel_free(&m);

  /* Tied predictors are pooled first. */
  const double xt[] = {1, 1, 2};
  const double yt[] = {0, 4, 1};
  CHECK_OK(datamunge_stats_fit_isotonic(xt, yt, 3, DATAMUNGE_STATS_ISOTONIC_INCREASING, NULL, 0, &m));
  CHECK(m.fitted[0] == 5.0 / 3.0 && m.fitted[2] == 5.0 / 3.0 && m.block_count == 1);
  datamunge_stats_IsotonicModel_free(&m);

  CHECK_STATUS(datamunge_stats_fit_isotonic(x, y, 0, DATAMUNGE_STATS_ISOTONIC_INCREASING, NULL, 0, &m),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "isotonic regression: invalid data, weights or direction");
  const double wbad[] = {1, 1, 0, 1, 1};
  CHECK_STATUS(datamunge_stats_fit_isotonic(x, y, 5, DATAMUNGE_STATS_ISOTONIC_INCREASING, wbad, 5, &m),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_fit_isotonic(x, y, 5, (datamunge_stats_IsotonicDirection)7, NULL, 0, &m),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
