/// @file fem_plots.cpp
/// @brief Finite-element figures (wrapper over fem_plots.h).

#include <datamunge/fem/fem_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fem/fem_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::fem {

/// @brief Adapt borrowed C++ mesh storage and callable exact solutions.
namespace {

static_assert(sizeof(datamunge::geometry::Point2D) == sizeof(datamunge_geometry_Point2D));
static_assert(sizeof(datamunge::geometry::Triangle) == sizeof(datamunge_geometry_Triangle));

/// @brief Borrow mesh nodes for the duration of the native call.
const datamunge_geometry_Point2D* cnodes(const Mesh2D& m) {
  return reinterpret_cast<const datamunge_geometry_Point2D*>(m.nodes.data());
}
/// @brief Borrow mesh triangles for the duration of the native call.
const datamunge_geometry_Triangle* ctriangles(const Mesh2D& m) {
  return reinterpret_cast<const datamunge_geometry_Triangle*>(m.triangles.data());
}

/// @brief Trampoline for the exact solution (exceptions held by the bridge).
datamunge_status exact_trampoline(void* user, double x, double y, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double, double)>*>(user))(x, y); });
}

} // namespace

std::vector<double> element_l2_errors(const Mesh2D& m, const std::vector<double>& u, const std::function<double(double, double)>& exact) {
  std::vector<double> out(m.triangles.size());
  base::check(datamunge_fem_element_l2_errors(cnodes(m), m.nodes.size(), ctriangles(m), m.triangles.size(), u.data(), u.size(),
                                              exact_trampoline, const_cast<std::function<double(double, double)>*>(&exact), out.data()));
  return out;
}

graphics::RLayout plot_fem_2d(const Mesh2D& m, const std::vector<double>& u, const FEMPlotOptions& o) {
  auto mesh = graphics::RPlot::create();
  auto field = graphics::RPlot::create();
  auto ep = graphics::RPlot::create();
  {
    graphics::detail::Builder bm(mesh), bf(field), be(ep);
    base::check(datamunge_fem_plot_fem_2d(bm.c(), bf.c(), be.c(), cnodes(m), m.nodes.size(), ctriangles(m), m.triangles.size(),
                                          u.data(), u.size(), o.boundary.data(), o.boundary.size(), base::text(o.value_label),
                                          o.exact ? exact_trampoline : nullptr,
                                          const_cast<std::function<double(double, double)>*>(&o.exact)));
  }
  const auto dimensions = datamunge_fem_plot_fem_2d_layout(static_cast<bool>(o.exact));
  auto layout = graphics::RLayout::create(1, dimensions.columns);
  layout.add(mesh).add(field);
  if (o.exact) layout.add(ep);
  layout.title(o.title).size(dimensions.width, dimensions.height).fit_panels();
  return layout;
}

}  // namespace datamunge::fem
