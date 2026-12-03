/// @file graham_analysis.cpp
/// @brief Graham hull plot (wrapper over datamunge/geometry/graham_analysis.h).
#include <datamunge/geometry/graham_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <type_traits>

namespace datamunge::geometry {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
graphics::RPlot graham_hull_plot(const std::vector<Point2D>& points, const GrahamAnalysis& analysis) {
  auto p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_geometry_graham_hull_plot(
        b.c(), reinterpret_cast<const datamunge_geometry_Point2D*>(points.data()), points.size(),
        reinterpret_cast<const datamunge_geometry_Point2D*>(analysis.hull.data()), analysis.hull.size()));
  }
  return p;
}
} // namespace datamunge::geometry
