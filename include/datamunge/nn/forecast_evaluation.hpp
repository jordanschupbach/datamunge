#pragma once

/// @file forecast_evaluation.hpp
/// @brief Leakage-free rolling-origin scores for naive forecasts.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/forecast_evaluation.h>
#include <datamunge/nn/tensor.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace datamunge::nn {

/// @brief Point forecasts, residual ensembles, and mean scores by model and lead.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto fit = n::naive_forecast_backtest(n::arange(0,10).to(n::DType::Float64), {5}, 2, 2, 2);
/// std::println("{}",fit.mase.size(0)); // 2
/// @endcode
/// @see naive_forecast_backtest()
struct NaiveForecastBacktest {
  Tensor actual; ///< Observations [origins, 1, leads].
  Tensor point; ///< Persistence, then seasonal naive [origins, 2, leads].
  Tensor scale; ///< Expanding seasonal absolute error [origins, 1, 1].
  Tensor draws; ///< Predictions plus prior residuals [origins, 2, leads, draws].
  Tensor mase; ///< Mean absolute scaled error [2, leads].
  Tensor smape; ///< Mean symmetric absolute percentage error in [0, 200] [2, leads].
  Tensor crps; ///< Mean equally weighted ensemble CRPS [2, leads].
};

/// @brief Evaluate persistence and seasonal-naive forecasts at chronological origins.
///
/// Each origin is the first unobserved index. A residual draw uses a
/// same-lead hindcast whose target occurs strictly before that origin.
/// MASE uses its expanding seasonal scale. A zero-over-zero sMAPE term
/// contributes zero. CRPS includes the diagonal of the empirical pair sum.
/// @param series Finite rank-one CPU Float32 or Float64 observations.
/// @param origins Nonempty strictly increasing indices of the first target values.
/// @param season Positive seasonal lag.
/// @param leads Positive forecast horizon, at most the season.
/// @param draws Positive number of hindcast errors per predictive ensemble.
/// @return Float64 predictions, ensembles and scores with model order persistence then seasonal naive.
/// @throws std::invalid_argument Invalid input, insufficient history, or undefined scores.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const auto fit = n::naive_forecast_backtest(n::from_vector(std::vector<double>{0,1,2,3,4,5,6}),
///                                            {5}, 2, 2, 2);
/// std::println("{}", fit.mase.to_vector<double>()[0]); // 0.5
/// @endcode
/// @par References
/// - Hyndman and Koehler (2006), https://doi.org/10.1016/j.ijforecast.2006.03.001
/// - Gneiting and Raftery (2007), https://doi.org/10.1198/016214506000001437
/// @see ForecastWindows()
[[nodiscard]] inline NaiveForecastBacktest naive_forecast_backtest(
    const Tensor& series, const std::vector<std::int64_t>& origins,
    std::int64_t season, std::int64_t leads, std::int64_t draws) {
  if (!series.defined() || series.dim() != 1 || series.device().backend != compute::Backend::CPU ||
      !is_floating(series.dtype()))
    throw std::invalid_argument("naive_forecast_backtest: invalid series or window specification");
  const auto size = series.size(0);
  base::check(datamunge_nn_naive_forecast_check_windows(size, origins.data(), origins.size(), season, leads, draws));
  const Tensor values = series.detach().to(DType::Float64).contiguous();
  const auto* data = values.data_ptr<double>();
  base::check(datamunge_nn_naive_forecast_check_series(data, size));

  const auto rows = static_cast<std::int64_t>(origins.size());
  NaiveForecastBacktest out{
      empty({rows, 1, leads}, DType::Float64), empty({rows, 2, leads}, DType::Float64),
      empty({rows, 1, 1}, DType::Float64), empty({rows, 2, leads, draws}, DType::Float64),
      empty({2, leads}, DType::Float64), empty({2, leads}, DType::Float64), empty({2, leads}, DType::Float64)};
  const datamunge_nn_NaiveForecastBacktest buffers{
      out.actual.data_ptr<double>(), out.point.data_ptr<double>(), out.scale.data_ptr<double>(),
      out.draws.data_ptr<double>(), out.mase.data_ptr<double>(), out.smape.data_ptr<double>(),
      out.crps.data_ptr<double>()};
  base::check(datamunge_nn_naive_forecast_backtest(
      data, size, origins.data(), origins.size(), season, leads, draws, &buffers));
  return out;
}

} // namespace datamunge::nn
