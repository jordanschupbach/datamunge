/// @file qr_algorithm.cpp
/// @brief C++ API over the C symmetric QR eigenvalue iteration (datamunge/algorithms/qr_algorithm.h).
#include <datamunge/algorithms/qr_algorithm.h>
#include <datamunge/algorithms/qr_algorithm.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical algorithm implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Row pointers and widths of a nested matrix (no copy).
struct Rows {
  std::vector<const double*> data;   ///< Row pointers.
  std::vector<std::size_t>   widths; ///< Row widths.
  /// @brief Views @p m.
  /// @param m The rows.
  explicit Rows(const QrMatrix& m) {
    data.reserve(m.size());
    widths.reserve(m.size());
    for (const auto& row : m) {
      data.push_back(row.data());
      widths.push_back(row.size());
    }
  }
};
/// @brief Copies a row-major n x n block into a nested matrix.
/// @param p The values.
/// @param n The order.
/// @return The matrix.
QrMatrix nested(const double* p, std::size_t n) {
  QrMatrix m;
  m.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    m.emplace_back(p + i * n, p + (i + 1) * n);
  return m;
}
/// @brief Runs the C solver and converts its result.
/// @param A The matrix.
/// @param o Policies.
/// @param capture Whether to record steps.
/// @return The C++ result.
QrResult solve(const QrMatrix& A, const QrOptions& o, bool capture) {
  const Rows                           rows(A);
  const datamunge_algorithms_QrOptions c{o.max_order, o.max_iterations, o.tolerance, o.max_trace_entries};
  datamunge_algorithms_QrResult        r{};
  if (capture)
    base::check(datamunge_algorithms_qr_eigenvalues_trace(rows.data.data(), rows.widths.data(), A.size(), &c, &r));
  else
    base::check(datamunge_algorithms_qr_eigenvalues_run(rows.data.data(), rows.widths.data(), A.size(), &c, &r));
  struct Owner {
    datamunge_algorithms_QrResult* p;
    ~Owner() { datamunge_algorithms_QrResult_free(p); }
  } owner{&r};
  QrResult out;
  const auto n = r.n;
  out.eigenvalues.assign(r.eigenvalues, r.eigenvalues + n);
  out.matrix = nested(r.matrix, n);
  out.steps.reserve(r.step_count);
  for (std::size_t k = 0; k < r.step_count; ++k) {
    const auto& s = r.steps[k];
    out.steps.push_back({s.active, s.iteration, s.shift, s.trailing_norm, s.deflated,
                         nested(r.step_matrices + k * n * n, n)});
  }
  out.iterations = r.iterations;
  out.deflations = r.deflations;
  return out;
}
} // namespace
QrResult qr_eigenvalues_run(QrMatrix A, const QrOptions& o) {
  return solve(A, o, false);
}
QrResult qr_eigenvalues_trace(QrMatrix A, const QrOptions& o) {
  return solve(A, o, true);
}
std::vector<double> qr_eigenvalues(QrMatrix A, int max_iter, double tol) {
  const Rows          rows(A);
  std::vector<double> out(A.size());
  base::check(datamunge_algorithms_qr_eigenvalues(rows.data.data(), rows.widths.data(), A.size(), max_iter, tol,
                                                  out.data()));
  return out;
}
QrMatrix
qr_tridiagonal(std::size_t n, double diagonal, double off_diagonal, std::size_t max_order) {
  double* p = nullptr;
  base::check(datamunge_algorithms_qr_tridiagonal(n, diagonal, off_diagonal, max_order, &p));
  base::CBuffer<double> owned(p);
  return nested(p, n);
}
} // namespace datamunge::algorithms
