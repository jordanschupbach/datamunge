/// @file functional_boxplot.cpp
/// @brief C++ wrappers over the C API in functional_boxplot.h.

#include <datamunge/fda/functional_boxplot.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/functional_boxplot.h>

#include "../plot/detail/builder.hpp"

#include <vector>

namespace datamunge::fda {

/// @brief Views of C++ matrices.
namespace {

/// @brief Row-major read-only view of a dense matrix.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& X) noexcept {
  return datamunge_cmat_f64_of(X.data().data(), X.rows(), X.cols());
}

/// @brief Releases a C boxplot on scope exit.
struct BoxplotGuard {
  datamunge_fda_FunctionalBoxplot b{}; ///< The C record.
  ~BoxplotGuard() { datamunge_fda_FunctionalBoxplot_clear(&b); }
};

} // namespace

std::vector<double> modified_band_depth(const linalg::DenseMatrix<double>& X) {
  std::vector<double> depth(X.rows());
  base::check(datamunge_fda_modified_band_depth(view(X), depth.data()));
  return depth;
}

FunctionalBoxplot functional_boxplot(const linalg::DenseMatrix<double>& X, double factor, double fraction) {
  BoxplotGuard g;
  base::check(datamunge_fda_functional_boxplot(view(X), factor, fraction, &g.b));
  const auto& c = g.b;
  const std::size_t n = c.curve_count, m = c.grid_size;
  FunctionalBoxplot b;
  b.depth.assign(c.depth, c.depth + n);
  b.median = c.median;
  b.central.assign(c.central, c.central + c.n_central);
  b.central_lower.assign(c.central_lower, c.central_lower + m);
  b.central_upper.assign(c.central_upper, c.central_upper + m);
  b.fence_lower.assign(c.fence_lower, c.fence_lower + m);
  b.fence_upper.assign(c.fence_upper, c.fence_upper + m);
  b.whisker_lower.assign(c.whisker_lower, c.whisker_lower + m);
  b.whisker_upper.assign(c.whisker_upper, c.whisker_upper + m);
  if (c.n_outliers) b.outliers.assign(c.outliers, c.outliers + c.n_outliers);
  return b;
}

graphics::RPlot plot_functional_boxplot(const std::vector<double>& grid, const linalg::DenseMatrix<double>& X, double factor) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_fda_plot_functional_boxplot(b.c(), grid.data(), grid.size(), view(X), factor));
  return plot;
}

} // namespace datamunge::fda
