/** @file forecast_evaluation.c
 *  @brief Leakage-free rolling-origin forecasts and residual ensemble scores. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/forecast_evaluation.h>

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "shape_impl.h"

datamunge_status datamunge_nn_naive_forecast_check_windows(
    int64_t size, const int64_t* origins, size_t origin_count, int64_t season, int64_t leads, int64_t draws) {
  if (size < 0 || !origins || origin_count == 0 || origin_count > INT64_MAX ||
      origin_count > SIZE_MAX / sizeof *origins || season <= 0 || leads <= 0 || leads > season || draws <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: invalid series or window specification");
  for (size_t r = 1; r < origin_count; ++r)
    if (origins[r - 1] >= origins[r])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: invalid series or window specification");
  for (size_t r = 0; r < origin_count; ++r) {
    const int64_t origin = origins[r];
    if (origin <= season || origin > size - leads || draws > origin - season - (leads - 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: origin has insufficient history or targets");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_naive_forecast_check_series(const double* values, int64_t size) {
  if (size < 0 || (size && !values))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: invalid series or window specification");
  if ((uint64_t)size > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "naive_forecast_backtest: buffer extent overflow");
  for (int64_t i = 0; i < size; ++i)
    if (!isfinite(values[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: expected finite observations");
  return DATAMUNGE_OK;
}

/** @brief Read a point forecast from the observation history available at origin. */
static double predict(const double* values, int model, int64_t origin, int64_t lead, int64_t season) {
  return values[model == 0 ? origin - 1 : origin - season + lead];
}

/** @brief Compare finite ensemble members numerically. */
static int compare_draws(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief In-place numeric partition sort with a bounded fallback on uneven splits. */
static void sort_draw_range(double* values, int64_t count, unsigned depth) {
  while (count > 16) {
    if (depth == 0) {
      qsort(values, (size_t)count, sizeof *values, compare_draws);
      return;
    }
    --depth;
    const double first = values[0], middle = values[count / 2], last = values[count - 1];
    const double low = first < last ? first : last;
    const double high = first < last ? last : first;
    const double pivot = middle < low ? low : middle > high ? high : middle;

    int64_t left = 0, right = count - 1;
    for (;;) {
      while (values[left] < pivot) ++left;
      while (pivot < values[right]) --right;
      if (left >= right) break;
      const double swap = values[left];
      values[left++] = values[right];
      values[right--] = swap;
    }
    const int64_t split = right + 1;
    if (split < count - split) {
      sort_draw_range(values, split, depth);
      values += split;
      count -= split;
    } else {
      sort_draw_range(values + split, count - split, depth);
      count = split;
    }
  }
  for (int64_t i = 1; i < count; ++i) {
    const double x = values[i];
    int64_t j = i;
    while (j > 0 && x < values[j - 1]) {
      values[j] = values[j - 1];
      --j;
    }
    values[j] = x;
  }
}

/** @brief Sort finite draws while limiting stack depth and worst-case partition work. */
static void sort_draws(double* values, int64_t count) {
  unsigned depth = 0;
  for (int64_t n = count; n > 1; n /= 2) depth += 2;
  sort_draw_range(values, count, depth);
}

/** @brief Generate residual draws and compute the empirical CRPS from their sorted gaps. */
static datamunge_status score_ensemble(
    const double* values, int model, int64_t origin, int64_t lead, int64_t season, int64_t draws,
    double forecast, double actual, double* sorted, double* ensemble, double* crps) {
  double deviation = 0.0;
  for (int64_t j = 0; j < draws; ++j) {
    const int64_t past = origin - lead - draws + j;
    const double sample = forecast + (values[past + lead] - predict(values, model, past, lead, season));
    if (!isfinite(sample))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: nonfinite residual draw");
    sorted[j] = sample;
    ensemble[j] = sample;
    deviation += fabs(sample - actual);
  }
  sort_draws(sorted, draws);
  double spread = 0.0;
  for (int64_t j = 1; j < draws; ++j)
    spread += (sorted[j] - sorted[j - 1]) * (double)j * (double)(draws - j);
  const double count = (double)draws;
  const double empirical = deviation / count - spread / count / count;
  if (!isfinite(empirical))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: undefined CRPS");
  *crps += empirical > 0.0 ? empirical : 0.0;
  return DATAMUNGE_OK;
}

/** @brief Traverse origins chronologically, reusing the expanding seasonal scale. */
static datamunge_status evaluate_origins(
    const double* values, const int64_t* origins, size_t rows, int64_t season,
    int64_t leads, int64_t draws, double* scratch, const datamunge_nn_NaiveForecastBacktest* out) {
  int64_t cursor = season;
  double seasonal_error = 0.0;
  const int64_t width = 2 * leads;
  const size_t score_bytes = (size_t)width * sizeof(double);
  memset(out->mase, 0, score_bytes);
  memset(out->smape, 0, score_bytes);
  memset(out->crps, 0, score_bytes);
  for (size_t r = 0; r < rows; ++r) {
    const int64_t row = (int64_t)r, origin = origins[r];
    for (; cursor < origin; ++cursor)
      seasonal_error += fabs(values[cursor] - values[cursor - season]);
    const double denominator = seasonal_error / (double)(origin - season);
    if (!(denominator > 0.0 && isfinite(denominator)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: undefined MASE scale");
    out->scale[r] = denominator;
    for (int64_t lead = 0; lead < leads; ++lead) {
      const double y = values[origin + lead];
      out->actual[row * leads + lead] = y;
      for (int model = 0; model < 2; ++model) {
        const int64_t score = model * leads + lead, pos = row * width + score;
        const double forecast = predict(values, model, origin, lead, season);
        const double error = fabs(forecast - y), magnitude = fabs(forecast) + fabs(y);
        out->point[pos] = forecast;
        out->mase[score] += error / denominator;
        if (magnitude > 0.0) out->smape[score] += 200.0 * (error / magnitude);
        DATAMUNGE_TRY(score_ensemble(values, model, origin, lead, season, draws, forecast, y, scratch,
                                     out->draws + pos * draws, &out->crps[score]));
      }
    }
  }
  for (int64_t i = 0; i < width; ++i) {
    out->mase[i] /= (double)rows;
    out->smape[i] /= (double)rows;
    out->crps[i] /= (double)rows;
    if (!isfinite(out->mase[i]) || !isfinite(out->smape[i]) || !isfinite(out->crps[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: nonfinite score");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_naive_forecast_backtest(
    const double* values, int64_t size, const int64_t* origins, size_t origin_count,
    int64_t season, int64_t leads, int64_t draws, const datamunge_nn_NaiveForecastBacktest* out) {
  DATAMUNGE_TRY(datamunge_nn_naive_forecast_check_windows(size, origins, origin_count, season, leads, draws));
  if (!values || !out || !out->actual || !out->point || !out->scale || !out->draws ||
      !out->mase || !out->smape || !out->crps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "naive_forecast_backtest: missing input or output buffers");
  int64_t entries = 0;
  const int64_t shape[] = {(int64_t)origin_count, 2, leads, draws};
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(shape, 4, &entries));
  if ((uint64_t)entries > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "naive_forecast_backtest: buffer extent overflow");
  DATAMUNGE_TRY(datamunge_nn_naive_forecast_check_series(values, size));
  double local[128];
  double* sorted = draws <= 128 ? local : datamunge_alloc((size_t)draws * sizeof(double));
  if (!sorted)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "naive_forecast_backtest: cannot allocate draw workspace");
  const datamunge_status status = evaluate_origins(values, origins, origin_count, season, leads, draws, sorted, out);
  if (sorted != local) datamunge_free(sorted);
  return status;
}
