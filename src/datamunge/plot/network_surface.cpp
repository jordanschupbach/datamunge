/// @file network_surface.cpp
/// @brief C++ probability callback and plot adapter for native network surfaces.
#include <datamunge/plot/network_surface.hpp>
#include <datamunge/plot/network_surface.h>

#include "detail/builder.hpp"

namespace datamunge::graphics {
/// @brief Adapters for borrowed vectors and the network predictor.
namespace {

/// @brief Borrows one numeric vector for the duration of the native call.
datamunge_cvec_f64 view(const std::vector<double>& data) noexcept {
  return datamunge_cvec_f64_of(data.data(), data.size());
}

/// @brief Calls the C++ predictor and retains exceptions for base::check().
double probability_at(void* user, double x, double y, datamunge_status* error) noexcept {
  double value = 0;
  const auto status = base::guard([&] {
    value = (*static_cast<const std::function<double(double, double)>*>(user))(x, y);
  });
  if (status != DATAMUNGE_OK) *error = status;
  return value;
}

} // namespace

std::optional<std::array<double, 4>> clip_line_to_box(double a, double b, double c, const std::array<double, 4>& box) {
  std::array<double, 4> segment;
  if (datamunge_plot_clip_line_to_box(a, b, c, box.data(), segment.data())) return segment;
  return std::nullopt;
}

RPlot plot_network_surface(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                           const std::function<double(double, double)>& probability, const FirstLayer& layer, const NetworkSurfaceOptions& o) {
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  const datamunge_plot_FirstLayerView native_layer{view(layer.w0), view(layer.w1), view(layer.bias),
      {layer.shift[0], layer.shift[1]}, {layer.scale[0], layer.scale[1]}};
  const datamunge_plot_NetworkSurfaceOptions options{base::text(o.title),
      {base::text(o.class_names[0]), base::text(o.class_names[1])}, o.grid, o.padding, base::text(o.x_label), base::text(o.y_label)};
  base::check(datamunge_plot_network_surface(builder.c(), view(x), view(y), labels.data(), labels.size(), probability_at,
      const_cast<std::function<double(double, double)>*>(&probability), &native_layer, &options));
  return plot;
}

} // namespace datamunge::graphics
