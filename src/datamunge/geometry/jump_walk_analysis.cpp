/// @file jump_walk_analysis.cpp
/// @brief C++ ownership adapters for native jump-and-walk analysis.
#include <datamunge/geometry/jump_walk_analysis.h>
#include <datamunge/geometry/jump_walk_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"
#include <memory>
#include <type_traits>

namespace datamunge::geometry {
/// @brief Bridge the layout of the existing C++ point and trace data to native analysis.
namespace {
/// @brief Borrow original mesh and trace arrays without copying their records.
datamunge_geometry_LocateDisplay display(const LocateTrace& trace) {
  static_assert(std::is_standard_layout_v<Point2D> && sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
  static_assert(offsetof(Point2D, x) == offsetof(datamunge_geometry_Point2D, x));
  static_assert(offsetof(Point2D, y) == offsetof(datamunge_geometry_Point2D, y));
  static_assert(std::is_standard_layout_v<Triangle> && sizeof(Triangle) == sizeof(datamunge_geometry_Triangle));
  static_assert(offsetof(Triangle, a) == offsetof(datamunge_geometry_Triangle, a));
  static_assert(offsetof(Triangle, b) == offsetof(datamunge_geometry_Triangle, b));
  static_assert(offsetof(Triangle, c) == offsetof(datamunge_geometry_Triangle, c));
  static_assert(std::is_standard_layout_v<LocateStep> && sizeof(LocateStep) == sizeof(datamunge_geometry_LocateStep));
  static_assert(offsetof(LocateStep, triangle) == offsetof(datamunge_geometry_LocateStep, triangle));
  static_assert(std::is_standard_layout_v<LocateTest> && sizeof(LocateTest) == sizeof(datamunge_geometry_LocateTest));
  static_assert(offsetof(LocateTest, step) == offsetof(datamunge_geometry_LocateTest, step));
  static_assert(offsetof(LocateTest, triangle) == offsetof(datamunge_geometry_LocateTest, triangle));
  static_assert(offsetof(LocateTest, u) == offsetof(datamunge_geometry_LocateTest, u));
  static_assert(offsetof(LocateTest, v) == offsetof(datamunge_geometry_LocateTest, v));
  static_assert(offsetof(LocateTest, sign) == offsetof(datamunge_geometry_LocateTest, sign));
  static_assert(offsetof(LocateTest, neighbor) == offsetof(datamunge_geometry_LocateTest, neighbor));
  const auto& a = trace.analysis;
  return {trace.points.data(), trace.points.size(), trace.triangles.data(), trace.triangles.size(),
      trace.steps.data(), trace.steps.size(), trace.tests.data(), trace.tests.size(),
      {a.query.x, a.query.y}, a.triangle, static_cast<datamunge_geometry_LocateStop>(a.stop)};
}

/// @brief Copy native points into independent C++ ownership.
std::vector<Point2D> copy_points(const datamunge_geometry_Point2D* points, std::size_t count) {
  std::vector<Point2D> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i) result.push_back({points[i].x, points[i].y});
  return result;
}
} // namespace

std::vector<Point2D> jump_walk_demo_points() {
  datamunge_geometry_Point2D* points = nullptr;
  base::check(datamunge_geometry_jump_walk_demo_points(&points));
  base::CBuffer<datamunge_geometry_Point2D> owned(points);
  return copy_points(points, DATAMUNGE_GEOMETRY_JUMP_WALK_DEMO_POINTS);
}

LocateMesh jump_walk_grid(std::size_t side, std::size_t max_records) {
  datamunge_geometry_LocateMesh native{};
  const std::unique_ptr<datamunge_geometry_LocateMesh, decltype(&datamunge_geometry_LocateMesh_free)>
      release(&native, datamunge_geometry_LocateMesh_free);
  base::check(datamunge_geometry_jump_walk_grid(side, max_records, &native));
  LocateMesh mesh{copy_points(native.points, native.point_count), {}};
  mesh.triangles.reserve(native.triangle_count);
  for (std::size_t i = 0; i < native.triangle_count; ++i) {
    const auto& t = native.triangles[i];
    mesh.triangles.push_back({t.a, t.b, t.c});
  }
  return mesh;
}

graphics::Diagram jump_walk_diagram(const LocateTrace& trace) {
  const auto view = display(trace);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_geometry_jump_walk_diagram(&view, &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

graphics::RPlot jump_walk_plot(const LocateTrace& trace, std::size_t max_records) {
  const auto view = display(trace);
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_geometry_jump_walk_plot(builder.c(), &view, max_records));
  }
  return plot;
}
} // namespace datamunge::geometry
