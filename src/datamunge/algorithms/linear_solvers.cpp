/// @file linear_solvers.cpp
/// @brief C++ wrappers over the C biconjugate gradient solvers (linear_solvers.h).

#include <datamunge/algorithms/linear_solvers.h>
#include <datamunge/algorithms/linear_solvers.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace datamunge::algorithms {

namespace {
/// @brief The two borrowed operators of one matrix-free solve.
struct Operators {
  const LinearOperator* apply;           ///< A x.
  const LinearOperator* apply_transpose; ///< A^T x.
};
/// @brief Calls @p f on x[0..n), copies up to n results and reports the produced size.
datamunge_status
call(const LinearOperator& f, const double* x, std::size_t n, double* y, std::size_t* y_size) {
  return base::guard([&] {
    const std::vector<double> r = f(std::vector<double>(x, x + n));
    std::copy_n(r.begin(), std::min(r.size(), n), y);
    *y_size = r.size();
  });
}
/// @brief C trampoline for A x.
datamunge_status forward_operator(void* user, const double* x, std::size_t n, double* y, std::size_t* y_size) {
  return call(*static_cast<Operators*>(user)->apply, x, n, y, y_size);
}
/// @brief C trampoline for A^T x.
datamunge_status transpose_operator(void* user, const double* x, std::size_t n, double* y, std::size_t* y_size) {
  return call(*static_cast<Operators*>(user)->apply_transpose, x, n, y, y_size);
}
} // namespace

IterativeSolution biconjugate_gradient(
    const std::vector<std::vector<double>>& a,
    const std::vector<double>&              b,
    int                                     max_iter,
    double                                  tol) {
  std::vector<const double*> rows;
  std::vector<std::size_t>   widths;
  rows.reserve(a.size());
  widths.reserve(a.size());
  for (const auto& row : a) {
    rows.push_back(row.data());
    widths.push_back(row.size());
  }
  datamunge_algorithms_IterativeSolution c{};
  base::check(datamunge_algorithms_biconjugate_gradient(
      rows.data(), widths.data(), a.size(), b.data(), b.size(), max_iter, tol, &c));
  base::Handle<datamunge_algorithms_IterativeSolution, datamunge_algorithms_IterativeSolution_free> owned(&c);
  IterativeSolution out;
  out.converged  = c.converged;
  out.x.assign(c.x, c.x + c.x_size);
  out.iterations = c.iterations;
  out.residual   = c.residual;
  return out;
}

BiCGResult biconjugate_gradient(
    const LinearOperator&      apply,
    const LinearOperator&      apply_transpose,
    const std::vector<double>& b,
    int                        max_iter,
    double                     tol,
    const std::vector<double>& shadow) {
  Operators ops{&apply, &apply_transpose};
  datamunge_algorithms_BiCGResult c{};
  base::check(datamunge_algorithms_biconjugate_gradient_operator(
      forward_operator, transpose_operator, &ops, b.data(), b.size(), max_iter, tol, shadow.data(), shadow.size(), &c));
  base::Handle<datamunge_algorithms_BiCGResult, datamunge_algorithms_BiCGResult_free> owned(&c);
  BiCGResult out;
  out.x.assign(c.x, c.x + c.x_size);
  out.converged  = c.converged;
  out.breakdown  = c.breakdown;
  out.iterations = c.iterations;
  out.products   = c.products;
  out.residual_history.assign(c.residual_history, c.residual_history + c.residual_count);
  return out;
}

} // namespace datamunge::algorithms
