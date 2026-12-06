/** @file blas.cpp
 * @brief C++ BLAS entry points and exception translation. */
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/blas.hpp>

#include "gemm.hpp"

namespace datamunge::nn::blas {

using I64 = std::int64_t;

std::string isa() {
  return datamunge_nn_blas_isa();
}

std::vector<std::string> available_isas() {
  std::vector<std::string> out;
  for (std::size_t index = 0; const char* name = datamunge_nn_blas_isa_name(index); ++index)
    out.emplace_back(name);
  return out;
}

bool set_isa(const std::string& name) {
  // The old exact string comparison rejected embedded NULs.
  return name.find('\0') == std::string::npos && datamunge_nn_blas_set_isa(name.c_str());
}

void gemm(
    bool         trans_a,
    bool         trans_b,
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
  detail::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

void gemm(
    bool          trans_a,
    bool          trans_b,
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
  detail::gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
}

namespace {

const datamunge_nn_BlasExecutor executor{detail::blas_executor_run, nullptr, 1};

void check(datamunge_status status) {
  if (status != DATAMUNGE_OK)
    base::check(status);
}

} // namespace

void gemv(
    bool         trans,
    I64          m,
    I64          n,
    float        alpha,
    const float* a,
    I64          lda,
    const float* x,
    I64          incx,
    float        beta,
    float*       y,
    I64          incy) {
  check(datamunge_nn_sgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy, &executor));
}

void gemv(
    bool          trans,
    I64           m,
    I64           n,
    double        alpha,
    const double* a,
    I64           lda,
    const double* x,
    I64           incx,
    double        beta,
    double*       y,
    I64           incy) {
  check(datamunge_nn_dgemv(trans, m, n, alpha, a, lda, x, incx, beta, y, incy, &executor));
}

float dot(I64 n, const float* x, I64 incx, const float* y, I64 incy) {
  float result;
  check(datamunge_nn_sdot(n, x, incx, y, incy, &result, &executor));
  return result;
}

double dot(I64 n, const double* x, I64 incx, const double* y, I64 incy) {
  double result;
  check(datamunge_nn_ddot(n, x, incx, y, incy, &result, &executor));
  return result;
}

void axpy(I64 n, float alpha, const float* x, I64 incx, float* y, I64 incy) {
  check(datamunge_nn_saxpy(n, alpha, x, incx, y, incy, &executor));
}

void axpy(I64 n, double alpha, const double* x, I64 incx, double* y, I64 incy) {
  check(datamunge_nn_daxpy(n, alpha, x, incx, y, incy, &executor));
}

void scal(I64 n, float alpha, float* x, I64 incx) {
  check(datamunge_nn_sscal(n, alpha, x, incx, &executor));
}

void scal(I64 n, double alpha, double* x, I64 incx) {
  check(datamunge_nn_dscal(n, alpha, x, incx, &executor));
}

} // namespace datamunge::nn::blas
