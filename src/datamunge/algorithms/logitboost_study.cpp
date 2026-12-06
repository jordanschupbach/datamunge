/// @file logitboost_study.cpp
/// @brief C++ adapters for the native LogitBoost fixtures and holdout study.
#include <datamunge/algorithms/logitboost_study.h>

#include <datamunge/algorithms/logitboost_study.hpp>
#include <datamunge/base/bridge.hpp>

#include "logitboost_impl.hpp"

namespace datamunge::algorithms {
namespace {
/// @brief Legacy toolchain-specific uniform distribution for the diagonal fixture.
struct CoordinateStream {
  std::mt19937_64                        engine;
  std::uniform_real_distribution<double> distribution{-3, 3};
};

/// @brief Draw one coordinate from the historical standard-library stream.
datamunge_status coordinate(void* context, double* out) noexcept {
  return base::guard([&] {
    auto& stream = *static_cast<CoordinateStream*>(context);
    *out         = stream.distribution(stream.engine);
  });
}

/// @brief Copy two-feature row pairs and labels into the C++ result.
LogitBoostData copy_data(const datamunge_algorithms_LogitBoostData& native) {
  LogitBoostData data;
  if (native.rows)
    data.labels.assign(native.labels, native.labels + native.rows);
  data.features.reserve(native.rows);
  for (std::size_t i = 0; i < native.rows; ++i)
    data.features.push_back({native.features[2 * i], native.features[2 * i + 1]});
  return data;
}
} // namespace

LogitBoostData logitboost_diagonal_data(std::uint64_t seed) {
  CoordinateStream                    stream{std::mt19937_64(seed)};
  datamunge_algorithms_LogitBoostData data{};
  base::check(datamunge_algorithms_logitboost_diagonal_data(seed, coordinate, &stream, &data));
  const base::Handle<datamunge_algorithms_LogitBoostData, datamunge_algorithms_LogitBoostData_free>
      owner(&data);
  return copy_data(data);
}

LogitBoostIrisStudy logitboost_iris_study() {
  datamunge_algorithms_LogitBoostIrisStudy study{};
  base::check(datamunge_algorithms_logitboost_iris_study(&study));
  const base::Handle<
      datamunge_algorithms_LogitBoostIrisStudy,
      datamunge_algorithms_LogitBoostIrisStudy_free>
      owner(&study);
  return {
      copy_data(study.training),
      copy_data(study.testing),
      logitboost_detail::from_c(study.model),
      {study.predictions, study.predictions + study.testing.rows},
      {study.probabilities, study.probabilities + study.testing.rows}};
}
} // namespace datamunge::algorithms
