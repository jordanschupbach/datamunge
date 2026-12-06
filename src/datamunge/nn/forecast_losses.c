/** @file forecast_losses.c
 *  @brief Native validation and formulas for ordered forecasts and pinball loss. */

#include <datamunge/nn/forecast_losses.h>
#include <datamunge/nn/host_storage.h>

#include "dtype_impl.h"
#include "ops_impl.h"

/** @brief Validate each probability in a CPU view without rounding or clamping it. */
static datamunge_status check_levels(const void* levels, datamunge_nn_TensorLayout layout) {
  const size_t                  width = datamunge_nn_dtype_size(layout.dtype);
  const datamunge_nn_HostLayout host  = {layout.storage_bytes, layout.strides, layout.offset};
  size_t                        begin, end;
  DATAMUNGE_TRY(datamunge_nn_view_interval(host, width, layout.shape, 1, &begin, &end));
  const int64_t        stride = layout.strides ? layout.strides[0] : 1;
  const size_t         step   = (size_t)stride * width;
  size_t               offset = (size_t)layout.offset * width;
  const unsigned char* data   = levels;
  for (int64_t i = 0; i < layout.shape[0]; ++i, offset += step) {
    const double value = datamunge_nn_dtype_read_f64_inline(data + offset, layout.dtype);
    if (!(value > 0 && value < 1))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "quantile_forecast_loss: invalid quantile forecast or levels");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_ordered_quantile_forecast(
    const datamunge_nn_ForecastBackend* backend,
    bool                                host) {
  if (!backend || !backend->column || !backend->join)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ordered_quantile_forecast: incomplete backend");
  const datamunge_nn_FormulaBackend* tensor = &backend->tensor;
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(tensor));
  enum {
    raw    = DATAMUNGE_NN_FORMULA_INPUT,
    middle = DATAMUNGE_NN_FORMULA_TEMP,
    lower  = DATAMUNGE_NN_FORMULA_RESULT,
    upper  = DATAMUNGE_NN_FORMULA_AUX
  };
  datamunge_nn_FormulaLayout input;
  DATAMUNGE_TRY(tensor->layout(tensor->user, raw, &input));
  if (!host || !datamunge_nn_dtype_is_floating(input.dtype) || input.shape.rank != 2 ||
      !input.shape.dims || input.shape.dims[0] < 1 || input.shape.dims[1] != 3)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "ordered_quantile_forecast: expected CPU float matrix [rows,3]");
  const int64_t rows = input.shape.dims[0];

  DATAMUNGE_TRY(backend->column(tensor->user, middle, raw, rows, 0));
  DATAMUNGE_TRY(backend->column(tensor->user, lower, raw, rows, 1));
  const datamunge_nn_FormulaStep below = {DATAMUNGE_NN_FORMULA_SOFTPLUS, lower, lower, lower, 0};
  DATAMUNGE_TRY(datamunge_nn_formula_run(tensor, &below, 1));
  DATAMUNGE_TRY(backend->column(tensor->user, upper, raw, rows, 2));
  const datamunge_nn_FormulaStep gaps[] = {
      {DATAMUNGE_NN_FORMULA_SOFTPLUS, upper, upper, upper, 0},
      {DATAMUNGE_NN_FORMULA_SUBTRACT, lower, middle, lower, 0},
      {DATAMUNGE_NN_FORMULA_ADD, upper, middle, upper, 0},
  };
  DATAMUNGE_TRY(datamunge_nn_formula_run(tensor, gaps, DATAMUNGE_NN_FORMULA_COUNT(gaps)));
  return backend->join(tensor->user, lower, lower, middle, upper);
}

datamunge_status datamunge_nn_quantile_forecast_loss(
    const datamunge_nn_FormulaBackend* backend,
    bool                               host,
    const void*                        levels,
    datamunge_nn_TensorLayout          level_layout) {
  DATAMUNGE_TRY(datamunge_nn_formula_check_backend(backend));
  enum {
    forecast = DATAMUNGE_NN_FORMULA_INPUT,
    actual,
    level,
    out   = DATAMUNGE_NN_FORMULA_RESULT,
    error = DATAMUNGE_NN_FORMULA_TEMP,
    other = DATAMUNGE_NN_FORMULA_AUX
  };
  datamunge_nn_FormulaLayout prediction, observed, probabilities;
  DATAMUNGE_TRY(backend->layout(backend->user, forecast, &prediction));
  DATAMUNGE_TRY(backend->layout(backend->user, actual, &observed));
  DATAMUNGE_TRY(backend->layout(backend->user, level, &probabilities));
  if (!host || !levels || !datamunge_nn_dtype_is_floating(prediction.dtype) ||
      prediction.dtype != observed.dtype || prediction.dtype != probabilities.dtype ||
      (int)level_layout.dtype != probabilities.dtype || prediction.shape.rank != 2 ||
      observed.shape.rank != 2 || probabilities.shape.rank != 1 || level_layout.rank != 1 ||
      !prediction.shape.dims || !observed.shape.dims || !probabilities.shape.dims ||
      !level_layout.shape || prediction.shape.dims[0] <= 0 || prediction.shape.dims[1] <= 0 ||
      observed.shape.dims[0] != prediction.shape.dims[0] || observed.shape.dims[1] != 1 ||
      probabilities.shape.dims[0] != prediction.shape.dims[1] ||
      level_layout.shape[0] != probabilities.shape.dims[0])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "quantile_forecast_loss: invalid quantile forecast or levels");
  DATAMUNGE_TRY(check_levels(levels, level_layout));

  const datamunge_nn_FormulaStep steps[] = {
      {DATAMUNGE_NN_FORMULA_SUBTRACT, error, actual, forecast, 0},
      {DATAMUNGE_NN_FORMULA_MULTIPLY, out, level, error, 0},
      {DATAMUNGE_NN_FORMULA_SUB_SCALAR, other, level, level, 1},
      {DATAMUNGE_NN_FORMULA_MULTIPLY, other, other, error, 0},
      {DATAMUNGE_NN_FORMULA_MAXIMUM, out, out, other, 0},
      {DATAMUNGE_NN_FORMULA_MEAN, out, out, out, 0},
  };
  return datamunge_nn_formula_run(backend, steps, DATAMUNGE_NN_FORMULA_COUNT(steps));
}
