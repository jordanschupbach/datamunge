/// @file lanczos_analysis.cpp
/// @brief C++ wrappers over the C Ritz diagnostics (datamunge/algorithms/lanczos_analysis.h).
#include <datamunge/algorithms/lanczos_analysis.h>
#include <datamunge/algorithms/lanczos_analysis.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed row pointers and sizes of a nested-vector matrix.
struct Rows {
  std::vector<const double*> ptrs;  ///< Row pointers.
  std::vector<std::size_t>   sizes; ///< Row sizes.
  /// @brief Views @p x.
  explicit Rows(const std::vector<std::vector<double>>& x) {
    ptrs.reserve(x.size());
    sizes.reserve(x.size());
    for (const auto& r : x) {
      ptrs.push_back(r.data());
      sizes.push_back(r.size());
    }
  }
};
/// @brief Frees C diagnostics on scope exit.
struct Guard {
  datamunge_algorithms_LanczosRitzAnalysis a{}; ///< The C result.
  ~Guard() { datamunge_algorithms_LanczosRitzAnalysis_free(&a); }
};
/// @brief Row-major block as nested vectors.
std::vector<std::vector<double>> nested(const double* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<double>> out(rows);
  for (std::size_t i = 0; i < rows; ++i) out[i].assign(p + i * cols, p + (i + 1) * cols);
  return out;
}
} // namespace
std::vector<std::vector<double>> lanczos_demo_matrix() {
  std::vector<double> flat(900);
  datamunge_algorithms_lanczos_demo_matrix(flat.data());
  return nested(flat.data(), 30, 30);
}
LanczosRitzAnalysis lanczos_ritz_analysis(
    const std::vector<std::vector<double>>& A,
    const LanczosResult&                    r,
    std::size_t                             max_modes) {
  const Rows a(A), v(r.V);
  Guard      g;
  base::check(datamunge_algorithms_lanczos_ritz_analysis(
      a.ptrs.data(), a.sizes.data(), A.size(), v.ptrs.data(), v.sizes.data(), r.V.size(), r.alpha.data(),
      r.alpha.size(), r.beta.data(), r.beta.size(), max_modes, &g.a));
  LanczosRitzAnalysis out;
  const std::size_t   m = g.a.modes, n = g.a.dimension;
  if (m == 0) return out;
  out.tridiagonal  = nested(g.a.tridiagonal, m, m);
  out.values.assign(g.a.values, g.a.values + m);
  out.coefficients = nested(g.a.coefficients, m, m);
  out.vectors      = nested(g.a.vectors, m, n);
  out.vector_norms.assign(g.a.vector_norms, g.a.vector_norms + m);
  out.residual_norms.assign(g.a.residual_norms, g.a.residual_norms + m);
  out.orthogonality_error      = g.a.orthogonality_error;
  out.projection_error         = g.a.projection_error;
  out.projected_eigen_residual = g.a.projected_eigen_residual;
  return out;
}
} // namespace datamunge::algorithms
