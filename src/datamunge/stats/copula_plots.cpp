/// @file copula_plots.cpp
/// @brief Pseudo-observation, density-contour and tail-dependence figures: wrappers over copula_plots.h.

#include <datamunge/stats/copula_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/copula_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;

namespace {

datamunge_cmat_f64 cview(const DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

datamunge_stats_CopulaPlotFit to_c(const CopulaFit& fit) noexcept {
  return {static_cast<datamunge_stats_CopulaFamily>(fit.family), fit.df, cview(fit.correlation),
          cview(fit.tail_dependence)};
}

datamunge_text tview(const std::string& s) noexcept { return datamunge_text_n(s.data(), s.size()); }

/// Two empty panels, filled by @p f and laid out side by side.
template <class F> RLayout pair_layout(std::size_t width, std::size_t height, F&& f) {
  RPlot left = RPlot::create(), right = RPlot::create();
  {
    graphics::detail::Builder bl(left), br(right);
    datamunge_plot_PlotBuilder* const panels[2] = {bl.c(), br.c()};
    base::check(f(panels));
  }
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(width, height).fit_panels();
  return layout;
}

} // namespace

RLayout plot_copula_fit(const DenseMatrix<double>& u, const CopulaFit& fit, std::size_t first, std::size_t second,
                        const std::array<std::string, 2>& names) {
  const auto c = to_c(fit);
  return pair_layout(1100, 540, [&](datamunge_plot_PlotBuilder* const* panels) {
    return datamunge_stats_plot_copula_fit(panels, cview(u), &c, first, second, tview(names[0]), tview(names[1]));
  });
}

RLayout plot_tail_dependence(const DenseMatrix<double>& u, const std::vector<CopulaFit>& fits, std::size_t first,
                             std::size_t second, std::size_t simulations, std::uint64_t seed) {
  std::vector<datamunge_stats_CopulaPlotFit> c;
  c.reserve(fits.size());
  for (const auto& f : fits) c.push_back(to_c(f));
  auto layout = pair_layout(1150, 470, [&](datamunge_plot_PlotBuilder* const* panels) {
    return datamunge_stats_plot_tail_dependence(panels, cview(u), c.data(), c.size(), first, second, simulations, seed);
  });
  layout.title("Tail dependence: χ(q) tends to the tail-dependence coefficient as q → 0");
  return layout;
}

} // namespace datamunge::stats
