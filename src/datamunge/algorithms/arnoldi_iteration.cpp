/// @file arnoldi_iteration.cpp
/// @brief C++ adapters for the native Arnoldi and Ritz kernels.
#include <datamunge/algorithms/arnoldi_iteration.h>

#include <algorithm>
#include <datamunge/algorithms/arnoldi_iteration.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/linalg.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Adapt the existing vector-valued callback without copying its function object.
datamunge_status
multiply(void* context, const double* x, std::size_t n, double* y, std::size_t* written) noexcept {
  return base::guard([&] {
    const auto& matvec = **static_cast<const MatVec**>(context);
    const auto  result = matvec(std::vector<double>(x, x + n));
    *written           = result.size();
    if (result.size() <= n)
      std::copy(result.begin(), result.end(), y);
  });
}

/// @brief Use the existing C++ backend dispatch, including configured LAPACK acceleration.
datamunge_status projected_eigen(
    void*,
    const double* h,
    std::size_t   n,
    double*       er,
    double*       ei,
    double*       vr,
    double*       vi) noexcept {
  return base::guard([&] {
    const auto dim    = static_cast<std::int64_t>(n);
    const auto result = nn::eig(nn::from_vector<double>({h, h + n * n}, {dim, dim}), true);
    const auto a = result.e.real.to_vector<double>(), b = result.e.imag.to_vector<double>();
    const auto c = result.v.real.to_vector<double>(), d = result.v.imag.to_vector<double>();
    std::copy(a.begin(), a.end(), er);
    std::copy(b.begin(), b.end(), ei);
    std::copy(c.begin(), c.end(), vr);
    std::copy(d.begin(), d.end(), vi);
  });
}

/// @brief Borrow a nested vector as individual rows.
std::vector<datamunge_cvec_f64> rows(const std::vector<std::vector<double>>& values) {
  std::vector<datamunge_cvec_f64> result;
  result.reserve(values.size());
  for (const auto& row : values)
    result.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
  return result;
}

/// @brief Keep the borrowed row descriptors alive for a native diagnostic call.
struct RunView {
  std::vector<datamunge_cvec_f64> basis, h;

  explicit RunView(const ArnoldiResult& result) : basis(rows(result.V)), h(rows(result.H)) {}
  datamunge_algorithms_ArnoldiView view() const {
    return {basis.data(), basis.size(), h.data(), h.size()};
  }
};

/// @brief Convert and release an owned native result.
ArnoldiResult take(datamunge_algorithms_ArnoldiResult& native) {
  const base::Handle<datamunge_algorithms_ArnoldiResult, datamunge_algorithms_ArnoldiResult_free>
                owner(&native);
  ArnoldiResult result;
  result.V.reserve(native.basis_size);
  for (std::size_t i = 0; i < native.basis_size; ++i) {
    const auto* row = native.basis + i * native.dimension;
    result.V.emplace_back(row, row + native.dimension);
  }
  result.H.reserve(native.h_rows);
  for (std::size_t i = 0; i < native.h_rows; ++i) {
    const auto* row = native.h + i * native.h_cols;
    result.H.emplace_back(row, row + native.h_cols);
  }
  return result;
}
} // namespace

ArnoldiResult arnoldi_iteration(
    const std::vector<std::vector<double>>& matrix,
    const std::vector<double>&              start,
    int                                     steps) {
  const auto                         matrix_rows = rows(matrix);
  datamunge_algorithms_ArnoldiResult native{};
  base::check(datamunge_algorithms_arnoldi_dense(
      matrix_rows.data(),
      matrix_rows.size(),
      datamunge_cvec_f64_of(start.data(), start.size()),
      steps,
      &native));
  return take(native);
}

ArnoldiResult arnoldi_iteration(
    const MatVec&              matvec,
    const std::vector<double>& start,
    int                        steps,
    bool                       reorthogonalize) {
  const MatVec*                      callback = &matvec;
  datamunge_algorithms_ArnoldiResult native{};
  base::check(datamunge_algorithms_arnoldi_iteration(
      multiply,
      &callback,
      datamunge_cvec_f64_of(start.data(), start.size()),
      steps,
      reorthogonalize,
      &native));
  return take(native);
}

std::vector<RitzPair> ritz_pairs(const ArnoldiResult& result, bool vectors) {
  const RunView                  run(result);
  datamunge_algorithms_RitzPairs native{};
  base::check(
      datamunge_algorithms_ritz_pairs(run.view(), vectors, projected_eigen, nullptr, &native));
  const base::Handle<datamunge_algorithms_RitzPairs, datamunge_algorithms_RitzPairs_free> owner(
      &native);
  std::vector<RitzPair> pairs;
  pairs.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& p = native.pairs[i];
    RitzPair    pair{{p.value.real, p.value.imag}, {}, p.residual};
    pair.vector.reserve(native.dimension);
    for (std::size_t j = 0; j < native.dimension; ++j)
      pair.vector.emplace_back(p.vector[j].real, p.vector[j].imag);
    pairs.push_back(std::move(pair));
  }
  return pairs;
}

double arnoldi_orthogonality_loss(const ArnoldiResult& result) {
  const RunView run(result);
  double        loss{};
  base::check(datamunge_algorithms_arnoldi_orthogonality_loss(run.view(), &loss));
  return loss;
}

double arnoldi_relation_residual(const MatVec& matvec, const ArnoldiResult& result) {
  const RunView run(result);
  const MatVec* callback = &matvec;
  double        residual{};
  base::check(
      datamunge_algorithms_arnoldi_relation_residual(multiply, &callback, run.view(), &residual));
  return residual;
}
} // namespace datamunge::algorithms
