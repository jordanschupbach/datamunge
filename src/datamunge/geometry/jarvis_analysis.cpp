/// @file jarvis_analysis.cpp
/// @brief C++ ownership adapters for native Jarvis analysis fixtures and graphics.
#include <datamunge/geometry/jarvis_analysis.h>
#include <datamunge/geometry/jarvis_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"
#include <type_traits>

namespace datamunge::geometry {
std::vector<Point2D> jarvis_demo_points() {
  datamunge_geometry_Point2D values[DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS];
  datamunge_geometry_jarvis_demo_points(values);
  std::vector<Point2D> points;
  points.reserve(DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS);
  for (const auto& p : values) points.push_back({p.x, p.y});
  return points;
}

std::vector<Point2D> jarvis_control_points(std::size_t n, bool all_on_hull, std::size_t max_points) {
  datamunge_geometry_Point2D* values = nullptr;
  base::check(datamunge_geometry_jarvis_control_points(n, all_on_hull, max_points, &values));
  base::CBuffer<datamunge_geometry_Point2D> owned(values);
  std::vector<Point2D> points;
  points.reserve(n);
  for (std::size_t i = 0; i < n; ++i) points.push_back({values[i].x, values[i].y});
  return points;
}

graphics::Diagram jarvis_candidate_diagram(const JarvisTrace& trace, std::size_t event) {
  static_assert(std::is_standard_layout_v<HullIndexedPoint>);
  static_assert(offsetof(HullIndexedPoint, point) == 0);
  static_assert(sizeof(HullIndexedPoint) == sizeof(datamunge_geometry_HullIndexedPoint));
  static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
  static_assert(offsetof(Point2D, x) == offsetof(datamunge_geometry_Point2D, x));
  static_assert(offsetof(Point2D, y) == offsetof(datamunge_geometry_Point2D, y));
  datamunge_geometry_JarvisEvent native{};
  const auto* selected = event < trace.events.size() ? &native : nullptr;
  if (selected) {
    const auto& e = trace.events[event];
    native = {static_cast<datamunge_geometry_JarvisAction>(e.action),
        e.step, e.origin, e.before, e.examined, e.after, e.turn, e.farther};
  }
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_geometry_jarvis_candidate_diagram(
      trace.sorted.data(), trace.sorted.size(), selected, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot jarvis_hull_plot(
    const std::vector<Point2D>& points, const JarvisAnalysis& analysis, std::size_t max_points) {
  /// @brief Copy planar coordinates into native plot records.
  auto copy = [](const std::vector<Point2D>& input) {
    std::vector<datamunge_geometry_Point2D> out;
    out.reserve(input.size());
    for (const auto& p : input) out.push_back({p.x, p.y});
    return out;
  };
  if (max_points && points.size() > max_points) throw std::length_error("Jarvis complete display cap");
  const auto cloud = copy(points);
  const auto hull = copy(analysis.hull);
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_geometry_jarvis_hull_plot(builder.c(), cloud.data(), cloud.size(), hull.data(),
        analysis.input_indices.data(), hull.size(), analysis.input_indices.size(), max_points));
  }
  return plot;
}
} // namespace datamunge::geometry
