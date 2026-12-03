/// @file response_surface.cpp
/// @brief C++ API over the C implementation (datamunge/stats/response_surface.h).

#include <datamunge/stats/response_surface.h>
#include <datamunge/stats/response_surface.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/base/alloc.h>

namespace datamunge::stats {
namespace {

/// @brief Copies a row-major C array into a dense matrix.
/// @param data Values.
/// @param rows Rows.
/// @param cols Columns.
/// @return The matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
  linalg::DenseMatrix<double> m(rows, cols);
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < cols; ++j) m(i, j) = data[i * cols + j];
  return m;
}

} // namespace

CentralCompositeDesign central_composite_design(std::size_t factors, const CentralCompositeOptions& options) {
  std::vector<datamunge_text> generators;
  generators.reserve(options.generators.size());
  for (const auto& g : options.generators) generators.push_back({g.data(), g.size()});
  const datamunge_stats_CentralCompositeOptions c{static_cast<datamunge_stats_AxialDistance>(options.axial),
                                                  options.alpha,
                                                  generators.data(),
                                                  generators.size(),
                                                  options.factorial_center_points,
                                                  options.axial_center_points};
  struct Owner {
    datamunge_stats_CentralCompositeDesign d{};
    ~Owner() { datamunge_stats_CentralCompositeDesign_clear(&d); }
  } owner;
  base::check(datamunge_stats_central_composite_design(factors, &c, &owner.d));
  CentralCompositeDesign design;
  design.runs = matrix(owner.d.runs, owner.d.run_count, owner.d.factor_count);
  design.alpha = owner.d.alpha;
  design.factorial_runs = owner.d.factorial_runs;
  return design;
}

linalg::DenseMatrix<double> box_behnken_design(std::size_t factors, std::size_t center_points) {
  double* runs = nullptr;
  std::size_t rows = 0;
  base::check(datamunge_stats_box_behnken_design(factors, center_points, &runs, &rows));
  struct Owner {
    double* p;
    ~Owner() { datamunge_free(p); }
  } owner{runs};
  return matrix(runs, rows, factors);
}

QuadraticSurface fit_quadratic_surface(const linalg::DenseMatrix<double>& x, const std::vector<double>& y) {
  struct Owner {
    datamunge_stats_QuadraticSurface s{};
    ~Owner() { datamunge_stats_QuadraticSurface_clear(&s); }
  } owner;
  base::check(datamunge_stats_fit_quadratic_surface(datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                                                    y.data(), y.size(), &owner.s));
  const auto& c = owner.s;
  const std::size_t k = c.factor_count;
  QuadraticSurface s;
  s.coefficients.assign(c.coefficients, c.coefficients + c.coefficient_count);
  s.intercept = c.intercept;
  s.linear.assign(c.linear, c.linear + k);
  s.quadratic = matrix(c.quadratic, k, k);
  s.residual_sd = c.residual_sd;
  s.r_squared = c.r_squared;
  s.stationary_point.assign(c.stationary_point, c.stationary_point + k);
  s.stationary_response = c.stationary_response;
  s.eigenvalues.assign(c.eigenvalues, c.eigenvalues + k);
  s.eigenvectors = matrix(c.eigenvectors, k, k);
  s.kind = static_cast<StationaryKind>(c.kind);
  return s;
}

double predict_quadratic_surface(const QuadraticSurface& surface, const std::vector<double>& x) {
  double out = 0;
  base::check(datamunge_stats_predict_quadratic_surface(
      surface.intercept, surface.linear.data(), surface.linear.size(),
      datamunge_cmat_f64_of(surface.quadratic.data().data(), surface.quadratic.rows(), surface.quadratic.cols()),
      x.data(), x.size(), &out));
  return out;
}

} // namespace datamunge::stats
