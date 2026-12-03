/// @file kdtree_analysis.cpp
/// @brief KD nearest-query visit plot (wrapper over datamunge/geometry/kdtree_analysis.h).
#include <datamunge/geometry/kdtree_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <type_traits>

namespace datamunge::geometry {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
graphics::RPlot kd_trace_plot(const KDNearestTrace& t, std::size_t max_points) {
  std::vector<datamunge_geometry_KDNearestProbe> probes;
  probes.reserve(t.probes.size());
  for (const auto& e : t.probes) {
    datamunge_geometry_KDNearestProbe c{};
    c.action = e.action == KDProbeAction::Visit ? DATAMUNGE_GEOMETRY_KD_PROBE_VISIT : DATAMUNGE_GEOMETRY_KD_PROBE_FAR_PLANE;
    c.original_index = e.original_index;
    probes.push_back(c);
  }
  datamunge_geometry_KDNearestTrace view{};
  view.query = {t.query.x, t.query.y};
  view.point = {t.point.x, t.point.y};
  view.original_index = t.original_index;
  view.points = const_cast<datamunge_geometry_Point2D*>(reinterpret_cast<const datamunge_geometry_Point2D*>(t.points.data()));
  view.point_count = t.points.size();
  view.probes = probes.data();
  view.probe_count = probes.size();
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_geometry_kd_trace_plot(b.c(), &view, max_points));
  }
  return p;
}
} // namespace datamunge::geometry
