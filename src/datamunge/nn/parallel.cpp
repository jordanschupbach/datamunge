/** @file parallel.cpp
 * @brief C++ entry points for the native worker pool and exception translation. */
#include <datamunge/nn/parallel.h>

#include <atomic>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/parallel.hpp>
#include <exception>

#include "parallel_impl.h"

namespace datamunge::nn {
namespace {

/// @brief First C++ exception caught by the trampoline of one submission.
struct ParallelCall {
  const std::function<void(std::int64_t, std::int64_t)>& fn;
  std::atomic_flag                                       recorded{};
  std::exception_ptr                                     error{};
};

/// @brief Execute the C++ callback without unwinding through a native worker.
datamunge_status invoke(void* userdata, std::int64_t first, std::int64_t last) {
  auto& call = *static_cast<ParallelCall*>(userdata);
  try {
    call.fn(first, last);
    return DATAMUNGE_OK;
  } catch (...) {
    if (!call.recorded.test_and_set(std::memory_order_relaxed))
      call.error = std::current_exception();
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "parallel pool: C++ callback failed");
  }
}

} // namespace

int get_num_threads() {
  int        threads;
  const auto status = datamunge_nn_get_num_threads(&threads);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return threads;
}

void set_num_threads(int threads) {
  base::check(datamunge_nn_set_num_threads(threads));
}

void parallel_for(
    std::int64_t                                           begin,
    std::int64_t                                           end,
    std::int64_t                                           grain,
    const std::function<void(std::int64_t, std::int64_t)>& fn) {
  if (end <= begin)
    return;
  // A single short range can run directly without building a callback trampoline.
  if (datamunge_nn_parallel_short(begin, end, grain) ||
      (datamunge_nn_parallel_one_thread() &&
       static_cast<std::uint64_t>(end) - static_cast<std::uint64_t>(begin) <= INT64_MAX)) {
    fn(begin, end);
    return;
  }
  ParallelCall call{fn};
  const auto   status = datamunge_nn_parallel_for(begin, end, grain, invoke, &call);
  if (call.error)
    std::rethrow_exception(call.error);
  if (status != DATAMUNGE_OK)
    base::check(status);
}

std::string gemm_backend() {
  return datamunge_nn_gemm_backend();
}

} // namespace datamunge::nn
