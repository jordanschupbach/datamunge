/** @file forecast_evaluation_test.c
 *  @brief Forecast geometry, chronology, and an independent ensemble score. */
#include <datamunge/nn/forecast_evaluation.h>

#include "../check.h"

/** @brief Check a heap-sized ensemble against direct pairwise CRPS. */
static void test_ensemble(void) {
  enum { draws = 140, origin = 155, size = 160, leads = 3 };
  double values[size], actual[leads], points[2 * leads], scale[1], ensemble[2 * leads * draws];
  double mase[2 * leads], smape[2 * leads], crps[2 * leads];
  datamunge_nn_NaiveForecastBacktest out = {actual, points, scale, ensemble, mase, smape, crps};
  for (int i = 0; i < size; ++i) values[i] = (double)i + (i % 8) / 4.0;
  CHECK_OK(datamunge_nn_naive_forecast_backtest(values, size, (int64_t[]){origin}, 1, 4, leads, draws, &out));
  for (int model = 0; model < 2; ++model) {
    for (int lead = 0; lead < leads; ++lead) {
      const int score = model * leads + lead;
      const double* members = ensemble + score * draws;
      double deviation = 0.0, spread = 0.0;
      for (int i = 0; i < draws; ++i) {
        const int historical = origin - lead - draws + i;
        const int before = model ? historical - 4 + lead : historical - 1;
        CHECK(members[i] == points[score] + (values[historical + lead] - values[before]));
        deviation += fabs(members[i] - actual[lead]);
        for (int j = 0; j < draws; ++j) spread += fabs(members[i] - members[j]);
      }
      CHECK_NEAR(crps[score], deviation / draws - spread / (2 * draws * draws), 1e-12);
    }
  }
  for (int i = origin; i < size; ++i) values[i] += 350.0;
  double new_ensemble[2 * leads * draws];
  out.draws = new_ensemble;
  CHECK_OK(datamunge_nn_naive_forecast_backtest(values, size, (int64_t[]){origin}, 1, 4, leads, draws, &out));
  CHECK(memcmp(ensemble, new_ensemble, sizeof ensemble) == 0);
}

int main(void) {
  const double values[] = {0,1,2,3,4,5,6};
  const int64_t origins[] = {5};
  double actual[2], point[4], scale[1], draws[8], mase[4], smape[4], crps[4];
  const datamunge_nn_NaiveForecastBacktest out = {actual, point, scale, draws, mase, smape, crps};
  CHECK_OK(datamunge_nn_naive_forecast_check_windows(7, origins, 1, 2, 2, 2));
  CHECK_OK(datamunge_nn_naive_forecast_check_series(values, 7));
  CHECK_OK(datamunge_nn_naive_forecast_backtest(values, 7, origins, 1, 2, 2, 2, &out));
  CHECK(actual[0] == 5 && actual[1] == 6);
  CHECK(point[0] == 4 && point[1] == 4 && point[2] == 3 && point[3] == 4);
  CHECK(scale[0] == 2);
  CHECK(mase[0] == 0.5 && mase[1] == 1 && mase[2] == 1 && mase[3] == 1);
  CHECK_NEAR(smape[0], 200.0 / 9.0, 1e-14);
  CHECK(smape[1] == 40 && smape[2] == 50 && smape[3] == 40);
  for (int i = 0; i < 4; ++i) CHECK(crps[i] == 0);
  CHECK_STATUS(datamunge_nn_naive_forecast_check_windows(7, (int64_t[]){5,5}, 2, 2, 2, 2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "naive_forecast_backtest: invalid series or window specification");
  CHECK_STATUS(datamunge_nn_naive_forecast_check_windows(7, origins, 1, 2, 2, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "naive_forecast_backtest: origin has insufficient history or targets");
  CHECK_STATUS(datamunge_nn_naive_forecast_check_series((double[]){0, INFINITY}, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "naive_forecast_backtest: expected finite observations");
  CHECK_STATUS(datamunge_nn_naive_forecast_backtest(
                   (double[]){1,1,1,1,1,1,1}, 7, origins, 1, 2, 2, 2, &out),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "naive_forecast_backtest: undefined MASE scale");
  test_ensemble();
  return check_finish();
}
