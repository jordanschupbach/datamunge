/// @file attribution_plots.cpp
/// @brief C++ view adapters for native attribution overlays.
#include <datamunge/plot/attribution_plots.hpp>

#include <datamunge/plot/attribution_plots.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

namespace datamunge::graphics {

double attribution_scale(const AttributionMethod& method, double quantile) {
  const auto maps = detail::rows(method.maps);
  const datamunge_plot_AttributionMethod native{base::text(method.name), maps.data(), maps.size()};
  double out;
  base::check(datamunge_plot_attribution_scale(&native, quantile, &out));
  return out;
}

Diagram plot_attribution_overlays(const std::vector<std::vector<double>>& inputs, std::size_t height, std::size_t width,
                                  const std::vector<AttributionMethod>& methods, const AttributionOverlayOptions& options) {
  const auto images = detail::rows(inputs);
  const detail::TextArray labels(options.input_labels);
  std::vector<std::vector<datamunge_cvec_f64>> maps;
  std::vector<datamunge_plot_AttributionMethod> native;
  maps.reserve(methods.size());
  native.reserve(methods.size());
  for (const auto& method : methods) {
    const auto& rows = maps.emplace_back(detail::rows(method.maps));
    native.push_back({base::text(method.name), rows.data(), rows.size()});
  }
  const datamunge_plot_AttributionOverlayOptions spec{labels.data(), labels.size(), options.quantile,
      base::text(options.title), options.max_side, base::text(options.value_label)};
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_plot_attribution_overlays(images.data(), images.size(), height, width, native.data(), native.size(), &spec, &diagram));
  return DiagramAccess::adopt(diagram);
}

} // namespace datamunge::graphics
