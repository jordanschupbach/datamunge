/** @file gemm.cpp
 * @brief Connect the native BLAS drivers to the C++ pool and workspace cache. */
#include "gemm.hpp"

#include <datamunge/nn/parallel.h>

#include <algorithm>
#include <array>
#include <datamunge/base/bridge.hpp>
#include <new>

#include "gemm.h"

namespace datamunge::nn::detail {

using I64 = std::int64_t;

/// Forward already-native tasks to the same process-wide scheduler.
datamunge_status
blas_executor_run(I64 count, I64 grain, datamunge_nn_BlasRange task, void* data, void*) {
  return datamunge_nn_parallel_for(0, count, grain, task, data);
}

namespace {

/// Owns one aligned panel buffer on the calling thread.
struct BlasWorkspace {
  void*       data     = nullptr;
  std::size_t capacity = 0;
  ~BlasWorkspace() { ::operator delete(data, std::align_val_t{64}); }

  bool grow(std::size_t bytes) noexcept {
    const auto next        = std::max<std::size_t>(4096, bytes);
    void*      replacement = ::operator new(next, std::align_val_t{64}, std::nothrow);
    ::operator delete(data, std::align_val_t{64});
    data     = replacement;
    capacity = next;
    return true;
  }
};

/// Give C a distinct panel on this worker and translate allocation failures.
datamunge_status blas_scratch(datamunge_nn_BlasSlot slot, std::size_t bytes, void** out, void*) {
  static thread_local std::array<BlasWorkspace, BLAS_SLOT_COUNT> work;
  auto&                                                          panel = work[slot];
  if (bytes > panel.capacity && !panel.grow(bytes))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GEMM: cached workspace");
  *out = panel.data;
  return DATAMUNGE_OK;
}

/// Translate a failure before leaving the thread that recorded its details.
inline void check_blas(datamunge_status status) {
  if (status != DATAMUNGE_OK)
    base::check(status);
}

/// Start or query the existing C++ pool only for large products.
datamunge_status gemm_workers(I64* threads) {
  int        count;
  const auto status = datamunge_nn_get_num_threads(&count);
  if (status == DATAMUNGE_OK)
    *threads = count;
  return status;
}

const datamunge_nn_BlasMemory memory{blas_scratch, nullptr, nullptr};

} // namespace

const datamunge_nn_BlasMemory* gemm_workspace() noexcept { return &memory; }

void gemm_local(
    bool         ta,
    bool         tb,
    I64          m,
    I64          n,
    I64          k,
    float        alpha,
    const float* a,
    I64          lda,
    const float* b,
    I64          ldb,
    float        beta,
    float*       c,
    I64          ldc) {
  if (m <= 0 || n <= 0)
    return;
  check_blas(datamunge_nn_sgemm_work(
      ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, nullptr, &memory, nullptr, GEMM_LOCAL));
}

void gemm_local(
    bool          ta,
    bool          tb,
    I64           m,
    I64           n,
    I64           k,
    double        alpha,
    const double* a,
    I64           lda,
    const double* b,
    I64           ldb,
    double        beta,
    double*       c,
    I64           ldc) {
  if (m <= 0 || n <= 0)
    return;
  check_blas(datamunge_nn_dgemm_work(
      ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, nullptr, &memory, nullptr, GEMM_LOCAL));
}

void gemm_builtin(
    bool         ta,
    bool         tb,
    I64          m,
    I64          n,
    I64          k,
    float        alpha,
    const float* a,
    I64          lda,
    const float* b,
    I64          ldb,
    float        beta,
    float*       c,
    I64          ldc) {
  if (m <= 0 || n <= 0)
    return;
  check_blas(datamunge_nn_sgemm_work(
      ta,
      tb,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      nullptr,
      &memory,
      nullptr,
      GEMM_BUILTIN));
}

void gemm_builtin(
    bool          ta,
    bool          tb,
    I64           m,
    I64           n,
    I64           k,
    double        alpha,
    const double* a,
    I64           lda,
    const double* b,
    I64           ldb,
    double        beta,
    double*       c,
    I64           ldc) {
  if (m <= 0 || n <= 0)
    return;
  check_blas(datamunge_nn_dgemm_work(
      ta,
      tb,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      nullptr,
      &memory,
      nullptr,
      GEMM_BUILTIN));
}

void gemm(
    bool         ta,
    bool         tb,
    I64          m,
    I64          n,
    I64          k,
    float        alpha,
    const float* a,
    I64          lda,
    const float* b,
    I64          ldb,
    float        beta,
    float*       c,
    I64          ldc) {
  if (m <= 0 || n <= 0)
    return;
  const datamunge_nn_BlasExecutor executor{blas_executor_run, nullptr, 1};
  check_blas(datamunge_nn_sgemm_work(
      ta,
      tb,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      &executor,
      &memory,
      gemm_workers,
      GEMM_PARALLEL));
}

void gemm(
    bool          ta,
    bool          tb,
    I64           m,
    I64           n,
    I64           k,
    double        alpha,
    const double* a,
    I64           lda,
    const double* b,
    I64           ldb,
    double        beta,
    double*       c,
    I64           ldc) {
  if (m <= 0 || n <= 0)
    return;
  const datamunge_nn_BlasExecutor executor{blas_executor_run, nullptr, 1};
  check_blas(datamunge_nn_dgemm_work(
      ta,
      tb,
      m,
      n,
      k,
      alpha,
      a,
      lda,
      b,
      ldb,
      beta,
      c,
      ldc,
      &executor,
      &memory,
      gemm_workers,
      GEMM_PARALLEL));
}

} // namespace datamunge::nn::detail
