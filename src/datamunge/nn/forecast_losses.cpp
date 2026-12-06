/// @file forecast_losses.cpp
/// @brief Record native forecast loss formulas with Tensor operations.

#include "datamunge/nn/forecast_losses.hpp"

#include <datamunge/nn/forecast_losses.h>

#include "ops_impl.hpp"

namespace datamunge::nn {

/// @brief Private forecast slicing and storage adapters.
namespace {

/// @brief Check host availability without dereferencing undefined tensors.
bool cpu(const Tensor& tensor) {
  return tensor.defined() && tensor.device().backend == compute::Backend::CPU;
}

/// @brief Record one column slice with its original singleton axis.
datamunge_status
column(void* user, std::size_t dest, std::size_t source, std::int64_t rows, std::int64_t index) {
  return base::guard([&] {
    auto& work = *static_cast<detail::FormulaWorkspace*>(user);
    work.store(dest, slice(work.operand(source), {0, index}, {rows, 1}));
  });
}

/// @brief Record the three-way concatenation used by the ordered forecast.
datamunge_status
join(void* user, std::size_t dest, std::size_t lower, std::size_t middle, std::size_t upper) {
  return base::guard([&] {
    auto& work = *static_cast<detail::FormulaWorkspace*>(user);
    work.store(dest, concat({work.operand(lower), work.operand(middle), work.operand(upper)}, 1));
  });
}

} // namespace

Tensor ordered_quantile_forecast(const Tensor& raw) {
  detail::FormulaWorkspace           work(std::span(&raw, 1));
  const datamunge_nn_ForecastBackend backend{work.backend(), column, join};
  return work.finish(datamunge_nn_ordered_quantile_forecast(&backend, cpu(raw)));
}

Tensor quantile_forecast_loss(const Tensor& forecast, const Tensor& actual, const Tensor& levels) {
  const Tensor              inputs[] = {forecast, actual, levels};
  detail::FormulaWorkspace  work(inputs);
  const auto                backend = work.backend();
  const bool                host    = cpu(forecast) && cpu(actual) && cpu(levels);
  const void*               data    = nullptr;
  datamunge_nn_TensorLayout layout{};
  if (host) {
    const auto& storage = *levels.impl()->storage;
    data                = storage.bytes.host_data();
    layout              = {
        levels.shape().data(),
        levels.strides().data(),
        levels.shape().size(),
        levels.offset(),
        storage.nbytes,
        static_cast<datamunge_nn_DType>(levels.dtype())};
  }
  return work.finish(datamunge_nn_quantile_forecast_loss(&backend, host, data, layout));
}

} // namespace datamunge::nn
