/// @file source_separation_plots.cpp
/// @brief Mixing matrices, separation quality and stacked signal traces (wrapper over
///        source_separation_plots.h).

#include <datamunge/stats/source_separation_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/source_separation_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

namespace {
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
} // namespace

graphics::RPlot plot_mixing_matrix(const linalg::DenseMatrix<double>& A, const std::vector<std::string>& rn, const std::vector<std::string>& cn,
                                   const std::string& title) {
  const graphics::detail::TextArray r(rn), c(cn);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_mixing_matrix(b.c(), cview(A), r.data(), r.size(), c.data(), c.size(), base::text(title)));
  return plot;
}

linalg::DenseMatrix<double> separation_matrix(const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& R) {
  linalg::DenseMatrix<double> C(S.cols(), R.cols());
  base::check(datamunge_stats_separation_matrix(cview(S), cview(R), C.data().data()));
  return C;
}

double amari_index(const linalg::DenseMatrix<double>& P) {
  double out = 0;
  base::check(datamunge_stats_amari_index(cview(P), &out));
  return out;
}

graphics::RPlot plot_separation_matrix(const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& R, const std::string& title) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_separation_matrix(b.c(), cview(S), cview(R), base::text(title)));
  return plot;
}

graphics::RPlot plot_signal_stack(const std::vector<double>& time, const linalg::DenseMatrix<double>& X, const std::vector<std::string>& nm,
                                  const std::string& title) {
  const graphics::detail::TextArray n(nm);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_signal_stack(b.c(), time.data(), time.size(), cview(X), n.data(), n.size(), base::text(title)));
  return plot;
}

graphics::RLayout plot_source_separation(const std::vector<double>& time, const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& X,
                                         const linalg::DenseMatrix<double>& R, std::size_t max_samples) {
  const std::size_t count = S.rows() > 0 ? 3 : 2;
  std::vector<graphics::RPlot> plots;
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders;
  std::vector<datamunge_plot_PlotBuilder*> panels;
  plots.reserve(count);
  builders.reserve(count);
  panels.reserve(count);
  for (std::size_t q = 0; q < count; ++q) {
    plots.push_back(graphics::RPlot::create());
    builders.push_back(std::make_unique<graphics::detail::Builder>(plots.back()));
    panels.push_back(builders.back()->c());
  }
  base::check(datamunge_stats_plot_source_separation(panels.data(), time.data(), time.size(), cview(S), cview(X), cview(R), max_samples));
  builders.clear();
  auto layout = graphics::RLayout::create(1, count);
  for (auto& p : plots) layout.add(p);
  return layout;
}

} // namespace datamunge::stats
