/// @file reconstruction_plots.cpp
/// @brief Reconstruction-error curves and image grids (wrapper over reconstruction_plots.h).

#include <datamunge/stats/reconstruction_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/reconstruction_plots.h>

#include "../plot/detail/builder.hpp"

#include <deque>

namespace datamunge::stats {

namespace {
/// @brief The C++ reconstruction callback and its latest result (viewed by the C code).
struct Reconstructor {
  const std::function<linalg::DenseMatrix<double>(std::size_t)>* f; ///< The user's callback.
  linalg::DenseMatrix<double> last;                                 ///< Its latest result.
};

datamunge_status reconstruct(void* user, std::size_t k, datamunge_cmat_f64* out) {
  return base::guard([&] {
    auto& r = *static_cast<Reconstructor*>(user);
    r.last = (*r.f)(k);
    *out = datamunge_cmat_f64_of(r.last.data().data(), r.last.rows(), r.last.cols());
  });
}
} // namespace

ReconstructionCurve reconstruction_error_curve(const std::string& name, const linalg::DenseMatrix<double>& X,
                                               const std::function<linalg::DenseMatrix<double>(std::size_t)>& reconstruct_fn,
                                               const std::vector<std::size_t>& ks) {
  std::vector<double> errors(ks.size());
  Reconstructor r{&reconstruct_fn, {}};
  base::check(datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64_of(X.data().data(), X.rows(), X.cols()), reconstruct,
                                                         &r, ks.data(), ks.size(), errors.data()));
  return ReconstructionCurve{name, ks, std::move(errors)};
}

graphics::RPlot plot_reconstruction_error(const std::vector<ReconstructionCurve>& curves, double threshold) {
  std::vector<datamunge_stats_ReconstructionCurveView> views;
  views.reserve(curves.size());
  for (const auto& c : curves)
    views.push_back({base::text(c.name), c.components.data(), c.components.size(), c.relative_error.data(), c.relative_error.size()});
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_reconstruction_error(b.c(), views.data(), views.size(), threshold));
  return plot;
}

graphics::RLayout plot_image_grid(const std::vector<std::vector<double>>& images, std::size_t width, const std::vector<std::string>& titles, std::size_t columns) {
  const auto rows = graphics::detail::rows(images);
  const graphics::detail::TextArray t(titles);
  std::vector<graphics::RPlot> plots;
  plots.reserve(images.size());
  for (std::size_t q = 0; q < images.size(); ++q) plots.push_back(graphics::RPlot::create());
  std::deque<graphics::detail::Builder> builders;
  std::vector<datamunge_plot_PlotBuilder*> panels;
  panels.reserve(plots.size());
  for (auto& p : plots) panels.push_back(builders.emplace_back(p).c());
  std::size_t layout_rows = 0, layout_cols = 0;
  base::check(datamunge_stats_plot_image_grid(panels.data(), rows.data(), rows.size(), width, t.data(), t.size(), columns,
                                              &layout_rows, &layout_cols));
  auto layout = graphics::RLayout::create(layout_rows, layout_cols);
  for (const auto& p : plots) layout.add(p);
  return layout;
}

} // namespace datamunge::stats
