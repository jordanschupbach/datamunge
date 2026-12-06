/// @file interval_layers.cpp
/// @brief C++ adapters for the native interval layers and small-multiple builders.

#include <datamunge/plot/interval_layers.h>
#include <datamunge/plot/interval_layers.hpp>

#include "detail/builder.hpp"

#include <optional>

namespace datamunge::graphics {
/// @brief Private C API adapters for interval and facet plot inputs.
namespace {

/// @brief Borrows a vector as a contiguous native coordinate view.
datamunge_cvec_f64 values(const std::vector<double>& v) noexcept {
  return datamunge_cvec_f64_of(v.data(), v.size());
}

/// @brief Builds the native options while borrowing the C++ title.
datamunge_plot_SmallMultipleOptions facets_options(const SmallMultipleOptions& options) noexcept {
  return {options.columns, options.share_x, options.share_y, options.panel_width, options.panel_height,
          {options.title.data(), options.title.size()}};
}

/// @brief Owns the C++ panels while native code assigns titles, draws and shares axis limits.
struct FacetPanels {
  std::vector<RPlot> plots; ///< Panels in first-visit order.
  std::optional<detail::Builder> builder; ///< Adapter for the current callback.
  const std::function<void(RPlot&, std::size_t)>* draw = nullptr; ///< Optional C++ drawing callback.

  /// @brief Creates a panel on first visit and returns its builder while trapping exceptions.
  static datamunge_status provide(void* context, std::size_t index, datamunge_plot_PlotBuilder* out) noexcept {
    auto& self = *static_cast<FacetPanels*>(context);
    return base::guard([&] {
      self.builder.reset();
      if (index == self.plots.size()) self.plots.push_back(RPlot::create());
      self.builder.emplace(self.plots[index]);
      *out = *self.builder->c();
    });
  }

  /// @brief Bridges the typed C++ drawing callback without unwinding through native code.
  static datamunge_status draw_panel(void* context, std::size_t index, datamunge_plot_PlotBuilder*) noexcept {
    auto& self = *static_cast<FacetPanels*>(context);
    return base::guard([&] { (*self.draw)(self.plots[index], index); });
  }

  /// @brief Assembles C++ panels using the grid provided by the native facet builder.
  RLayout layout(const datamunge_plot_SmallMultipleGrid& grid, const std::string& title) const {
    auto figure = RLayout::create(grid.rows, grid.columns);
    figure.size(grid.width, grid.height);
    if (!title.empty()) figure.title(title);
    for (const auto& plot : plots) figure.add(plot);
    figure.fit_panels();
    return figure;
  }
};

} // namespace

RPlot& add_fan(RPlot& plot, const std::vector<double>& x, const std::vector<double>& center, std::vector<FanBand> bands,
               RGBA color) {
  std::vector<datamunge_plot_FanBand> views;
  views.reserve(bands.size());
  for (const auto& band : bands) views.push_back({band.level, values(band.lower), values(band.upper)});
  detail::Builder builder(plot);
  base::check(datamunge_plot_add_fan(builder.c(), values(x), values(center), views.data(), views.size(), detail::c(color)));
  return plot;
}

std::vector<std::size_t> interval_order(const std::vector<double>& estimate, bool sort) {
  std::vector<std::size_t> order(estimate.size());
  base::check(datamunge_plot_interval_order(values(estimate), sort, order.data()));
  return order;
}

RPlot interval_plot(const std::vector<double>& estimate, const std::vector<double>& lower, const std::vector<double>& upper,
                    const IntervalPlotOptions& options) {
  detail::TextArray labels(options.labels);
  const datamunge_plot_IntervalPlotOptions native{
      labels.data(), labels.size(), values(options.inner_lower), values(options.inner_upper), options.sort,
      options.reference, detail::c(options.color), detail::c(options.point_colors), options.point_colors.size()};
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_interval_plot(builder.c(), values(estimate), values(lower), values(upper), &native));
  return plot;
}

RPlot& add_step_ribbon(RPlot& plot, const std::vector<double>& x, const std::vector<double>& lower,
                       const std::vector<double>& upper, double x_end, RGBA color) {
  detail::Builder builder(plot);
  base::check(datamunge_plot_add_step_ribbon(builder.c(), values(x), values(lower), values(upper), x_end, detail::c(color)));
  return plot;
}

RPlot rootogram(const std::vector<double>& counts, const std::vector<double>& observed, const std::vector<double>& expected,
                RootogramStyle style) {
  static_assert(static_cast<int>(RootogramStyle::hanging) == DATAMUNGE_PLOT_ROOTOGRAM_HANGING);
  static_assert(static_cast<int>(RootogramStyle::standing) == DATAMUNGE_PLOT_ROOTOGRAM_STANDING);
  static_assert(static_cast<int>(RootogramStyle::suspended) == DATAMUNGE_PLOT_ROOTOGRAM_SUSPENDED);
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_rootogram(builder.c(), values(counts), values(observed), values(expected),
                                      static_cast<datamunge_plot_RootogramStyle>(style)));
  return plot;
}

RLayout small_multiples(const std::vector<std::string>& levels, const std::function<void(RPlot&, std::size_t)>& draw,
                        const SmallMultipleOptions& options) {
  const detail::TextArray labels(levels);
  const auto native = facets_options(options);
  FacetPanels panels;
  panels.plots.reserve(levels.size());
  panels.draw = &draw;
  datamunge_plot_SmallMultipleGrid grid;
  base::check(datamunge_plot_small_multiples(labels.data(), labels.size(), FacetPanels::provide,
                                            FacetPanels::draw_panel, &panels, &native, &grid));
  return panels.layout(grid, options.title);
}

RLayout small_multiples(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::string>& group,
                        const SmallMultipleOptions& options) {
  const detail::TextArray groups(group);
  const auto native = facets_options(options);
  FacetPanels panels;
  datamunge_plot_SmallMultipleGrid grid;
  base::check(datamunge_plot_scatter_facets(values(x), values(y), groups.data(), groups.size(),
                                           FacetPanels::provide, &panels, &native, &grid));
  return panels.layout(grid, options.title);
}

} // namespace datamunge::graphics
