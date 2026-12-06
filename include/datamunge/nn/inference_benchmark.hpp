#pragma once

/// @file inference_benchmark.hpp
/// @brief Warmed CPU timing for inference calls over prepared batches.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/inference_benchmark.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <functional>
#include <stdexcept>
#include <vector>

namespace datamunge::nn {

/// @brief Call latency and throughput from one fixed-size batch benchmark.
/// @par Example
/// @code
/// const dm::nn::InferenceTiming stats;
/// std::println("{}", stats.median_us); // 0
/// @endcode
/// @see benchmark_inference()
struct InferenceTiming {
  double median_us{}; ///< Median elapsed time per call in microseconds.
  double p95_us{}; ///< Nearest-rank 95th percentile elapsed time in microseconds.
  double examples_per_second{}; ///< Total rows divided by total elapsed seconds.
};

/// @brief Measure warmed synchronous inference on cyclic, prebuilt batches.
/// @tparam Predict Callable taking a const batch reference. It must finish inference before returning.
/// @tparam Batch Prepared batch type.
/// @param predict Function to measure, including lifetime of each returned result.
/// @param batches Nonempty collection cycled in order during warm-up and measurement.
/// @param batch_size Positive row count shared by the prepared batches.
/// @param warmups Number of untimed calls, default 12.
/// @param samples Positive number of timed calls, default 100.
/// @return Median, nearest-rank p95, and aggregate throughput.
/// @throws std::invalid_argument Empty batches or zero rows or samples.
/// @throws std::runtime_error The measured aggregate duration is zero.
/// @par Example
/// @code
/// namespace n = dm::nn;
/// const std::vector batches{n::ones({4, 2})};
/// const auto timing = n::benchmark_inference([](const n::Tensor& x) { return n::relu(x); }, batches, 4);
/// @endcode
template<class Predict, class Batch>
[[nodiscard]] InferenceTiming benchmark_inference(Predict&& predict, const std::vector<Batch>& batches,
    std::size_t batch_size, std::size_t warmups = 12, std::size_t samples = 100) {
  struct Context {
    std::remove_reference_t<Predict>* predict;
    const std::vector<Batch>* batches;
  } context{std::addressof(predict), &batches};
  const auto run = [](void* user, std::size_t batch) noexcept {
    const auto& ctx = *static_cast<const Context*>(user);
    return base::guard([&] { (void)std::invoke(*ctx.predict, (*ctx.batches)[batch]); });
  };
  datamunge_nn_InferenceTiming timing{};
  base::check(datamunge_nn_benchmark_inference(run, &context, batches.size(), batch_size,
                                              warmups, samples, &timing));
  return {timing.median_us, timing.p95_us, timing.examples_per_second};
}

} // namespace datamunge::nn
