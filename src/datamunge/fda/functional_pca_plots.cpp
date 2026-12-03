/// @file functional_pca_plots.cpp
/// @brief Functional PCA modes, scores and reconstructions (wrapper over functional_pca_plots.h).

#include <datamunge/fda/functional_pca_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/functional_pca_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::fda {

namespace {

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief @p n fresh plots and a C builder for each.
struct Panels {
  explicit Panels(std::size_t n) {
    plots.reserve(n);
    for (std::size_t i = 0; i < n; ++i) plots.push_back(graphics::RPlot::create());
    builders.reserve(n);
    views.reserve(n);
    for (auto& p : plots) {
      builders.push_back(std::make_unique<graphics::detail::Builder>(p));
      views.push_back(*builders.back()->c());
    }
  }
  /// @brief A 1 x n layout of the plots.
  graphics::RLayout layout() {
    auto l = graphics::RLayout::create(1, plots.size());
    for (const auto& p : plots) l.add(p);
    return l;
  }
  std::vector<graphics::RPlot> plots;
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders;
  std::vector<datamunge_plot_PlotBuilder> views;
};

} // namespace

graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const std::vector<double>& mean, const linalg::DenseMatrix<double>& phi,
                                  const std::vector<double>& ev, const std::vector<double>& explained, double mult) {
  Panels panels(phi.cols());
  base::check(datamunge_fda_plot_fpca_modes(panels.views.data(), panels.views.size(), grid.data(), grid.size(), mean.data(), mean.size(),
                                            cview(phi), ev.data(), ev.size(), explained.data(), explained.size(), mult));
  return panels.layout();
}

graphics::RLayout plot_fpca_modes(const std::vector<double>& grid, const FunctionalPCAFit& fit, double mult) {
  return plot_fpca_modes(grid, fit.mean, fit.eigenfunctions, fit.eigenvalues, fit.explained_fraction, mult);
}

graphics::RPlot plot_fpca_scores(const linalg::DenseMatrix<double>& S, const std::vector<std::string>& labels, std::size_t cx, std::size_t cy) {
  const graphics::detail::TextArray l(labels);
  auto p = graphics::RPlot::create();
  graphics::detail::Builder b(p);
  base::check(datamunge_fda_plot_fpca_scores(b.c(), cview(S), l.data(), l.size(), cx, cy));
  return p;
}

graphics::RLayout plot_fpca_reconstruction(const std::vector<double>& grid, const linalg::DenseMatrix<double>& curves, const std::vector<double>& mean,
                                           const linalg::DenseMatrix<double>& phi, const linalg::DenseMatrix<double>& S,
                                           const std::vector<std::size_t>& subjects, const std::vector<std::size_t>& levels) {
  Panels panels(subjects.size());
  base::check(datamunge_fda_plot_fpca_reconstruction(panels.views.data(), panels.views.size(), grid.data(), grid.size(), cview(curves),
                                                     mean.data(), mean.size(), cview(phi), cview(S), subjects.data(), subjects.size(),
                                                     levels.data(), levels.size()));
  return panels.layout();
}

} // namespace datamunge::fda
