// Backend adapters for the native Householder drivers.
// Column-major operations use the existing row-major BLAS and thread pool.

#include "linalg_householder.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/linalg_householder.h>

#include <algorithm>
#include <vector>

#include "blas_dispatch.hpp"
#include "datamunge/nn/blas.hpp"
#include "datamunge/nn/parallel.hpp"
#include "gemm.hpp"

namespace datamunge::nn::detail {
namespace {

using I64 = std::int64_t;
using Vec = std::vector<double>;

/// Matrices and products with fewer entries than this stay on the calling thread (a pool dispatch
/// costs about as much as copying or multiplying them).
constexpr I64 kSplitElems = I64{1} << 16;

std::size_t sz(I64 x) { return static_cast<std::size_t>(x); }

/// fn(lo, hi) over [0, count), on the pool when the items (each touching about `cost` entries)
/// add up to enough work.
template <typename F>
void split_for(I64 count, I64 cost, F&& fn) {
  cost = std::max<I64>(cost, 1);
  if (count * cost < kSplitElems)
    fn(I64{0}, count);
  else
    parallel_for(0, count, std::max<I64>(1, kSplitElems / (8 * cost)), fn);
}


// ---- column-major BLAS on the row-major kernels ---------------------------------------------------

/// C [m, n] = alpha op(A) op(B) + beta C, column-major: C^T = op(B)^T op(A)^T in row-major terms.
void cm_gemm(bool ta, bool tb, I64 m, I64 n, I64 k, double alpha, const double* A, I64 lda, const double* B, I64 ldb,
             double beta, double* C, I64 ldc) {
  if (m <= 0 || n <= 0) return;
  if (k <= 0) {
    for (I64 j = 0; j < n; ++j)
      for (I64 i = 0; i < m; ++i) C[i + j * ldc] = beta == 0.0 ? 0.0 : beta * C[i + j * ldc];
    return;
  }
  gemm(tb, ta, n, m, k, alpha, B, ldb, A, lda, beta, C, ldc);
}

/// y = alpha op(A) x + beta y with A [m, n] column-major (the row-major [n, m] matrix).
///
/// Strided vectors are copied to contiguous scratch first (the kernel's strided paths are scalar),
/// and the product is split over y in cache-line multiples, so each entry is still computed by one
/// thread in one order and the result does not depend on the thread count. blas::gemv splits
/// only from 2^20 entries; the reductions' panels make thousands of smaller products that still
/// gain from the pool.
void cm_gemv(bool trans, I64 m, I64 n, double alpha, const double* A, I64 lda, const double* x, I64 incx, double beta,
             double* y, I64 incy) {
  const I64 ylen = trans ? n : m, xlen = trans ? m : n;
  if (ylen <= 0) return;
  if (xlen <= 0) {
    for (I64 i = 0; i < ylen; ++i) y[i * incy] = beta == 0.0 ? 0.0 : beta * y[i * incy];
    return;
  }
  thread_local Vec xs, ys;
  if (incx != 1) {
    xs.resize(sz(xlen));
    for (I64 i = 0; i < xlen; ++i) xs[sz(i)] = x[i * incx];
    x = xs.data();
  }
  double* yc = y;
  if (incy != 1) {
    ys.resize(sz(ylen));
    if (beta != 0.0)
      for (I64 i = 0; i < ylen; ++i) ys[sz(i)] = y[i * incy];
    yc = ys.data();
  }
  const auto& kern = blas_kernels();
  const auto  part = [&](I64 lo, I64 hi) {
    if (trans)  // y = A^T x: rows [lo, hi) of the row-major [n, m] matrix
      kern.dgemv(false, hi - lo, m, alpha, A + lo * lda, lda, x, 1, beta, yc + lo, 1);
    else  // y = A x: columns [lo, hi) of the row-major [n, m] matrix
      kern.dgemv(true, n, hi - lo, alpha, A + lo, lda, x, 1, beta, yc + lo, 1);
  };
  constexpr I64 kChunk = 64;  // entries of y per piece: whole cache lines
  if (ylen * xlen < 2 * kSplitElems || ylen < 2 * kChunk) {
    part(0, ylen);
  } else {
    const I64 pieces = (ylen + kChunk - 1) / kChunk;
    parallel_for(0, pieces, std::max<I64>(1, kSplitElems / (kChunk * xlen)),
                 [&](I64 lo, I64 hi) { part(lo * kChunk, std::min(ylen, hi * kChunk)); });
  }
  if (incy != 1)
    for (I64 i = 0; i < ylen; ++i) y[i * incy] = ys[sz(i)];
}

/// Supply the existing BLAS dot reduction to the native reflector.
datamunge_status householder_dot(I64 n, const double* x, I64 incx, const double* y, I64 incy, double* out) {
  return base::guard([&] { *out = blas::dot(n, x, incx, y, incy); });
}

/// Supply the existing BLAS scaling kernel to the native reflector.
datamunge_status householder_scale(I64 n, double alpha, double* x, I64 stride) {
  return base::guard([&] { blas::scal(n, alpha, x, stride); });
}

/// Supply the existing column-major GEMM adapter to the reflector block.
datamunge_status householder_gemm(bool ta, bool tb, I64 m, I64 n, I64 k, double alpha, const double* a, I64 lda,
                                  const double* b, I64 ldb, double beta, double* c, I64 ldc) {
  return base::guard([&] { cm_gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc); });
}

/// Supply the original column-major matrix-vector kernel to the native panels.
datamunge_status householder_gemv(bool trans, I64 m, I64 n, double alpha, const double* a, I64 lda,
                                  const double* x, I64 incx, double beta, double* y, I64 incy) {
  return base::guard([&] { cm_gemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy); });
}

/// Run the existing parallel transpose policy when forming the QR outputs.
datamunge_status qr_transpose(const double* a, I64 lda, double* b, I64 ldb, I64 m, I64 n) {
  return base::guard([&] { transpose_into(a, lda, b, ldb, m, n); });
}

/// Kernel selection for norms and elementary reflectors used by the remaining drivers.
constexpr datamunge_nn_HouseholderOpsF64 reflector_ops{
    householder_dot, householder_scale, nullptr, householder_gemm, householder_gemv, qr_transpose};

/// Kernel selection including the current SIMD rank-one update for each QR call.
datamunge_nn_HouseholderOpsF64 qr_ops() {
  auto ops = reflector_ops;
  ops.axpy = blas_kernels().daxpy;
  return ops;
}

/// Schedule the native block tasks using the same pool and chunking as the original reduction.
datamunge_status run_tridiagonal(I64 count, I64 grain, datamunge_nn_TridiagonalTask task, void* data) {
  return base::guard([&] {
    parallel_for(0, count, grain, [&](I64 first, I64 end) { base::check(task(first, end, data)); });
  });
}

/// Reuse the existing long-vector scheduling for the panel correction.
datamunge_status tridiagonal_axpy(I64 n, double alpha, const double* x, double* y) {
  return base::guard([&] { blas::axpy(n, alpha, x, 1, y, 1); });
}

}  // namespace

void transpose_into(const double* src, std::int64_t lds, double* dst, std::int64_t ldd, std::int64_t rows,
                    std::int64_t cols) {
  if (rows <= 0 || cols <= 0) return;
  constexpr I64 kTile = 8;
  split_for((cols + kTile - 1) / kTile, rows * kTile, [&](I64 t0, I64 t1) {
    const I64 first = t0 * kTile, end = std::min(cols, t1 * kTile);
    base::check(datamunge_nn_transpose_into_f64(src + first, lds, dst + first * ldd, ldd, rows, end - first));
  });
}

// ---- drivers --------------------------------------------------------------------------------------

void qr_householder(const double* a, double* q, double* r, I64 m, I64 n, bool full) {
  const auto ops = qr_ops();
  base::check(datamunge_nn_qr_householder_f64(a, q, r, m, n, full, &ops));
}

void eigh_householder(const double* a, double* e_out, double* v_out, I64 n) {
  const auto kernels = qr_ops();
  const datamunge_nn_TridiagonalOpsF64 ops{
      &kernels, blas_kernels().dgemv_pair, run_tridiagonal, tridiagonal_axpy};
  base::check(datamunge_nn_eigh_householder_f64(
      a, e_out, v_out, n, v_out && n > 1 ? get_num_threads() : 1, &ops));
}

void svd_householder(const double* a, double* s, double* u, double* v, I64 m, I64 n, bool full) {
  const auto kernels = qr_ops();
  const datamunge_nn_TridiagonalOpsF64 ops{
      &kernels, blas_kernels().dgemv_pair, run_tridiagonal, tridiagonal_axpy};
  base::check(datamunge_nn_svd_householder_f64(
      a, s, u, v, m, n, full, u && m > 0 && n > 0 ? get_num_threads() : 1, &ops));
}

}  // namespace datamunge::nn::detail
