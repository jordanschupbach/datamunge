/// @file laplacian_analysis.cpp
/// @brief Demo curve and matched-point MSE (wrapper over datamunge/geometry/laplacian_analysis.h).
#include <datamunge/geometry/laplacian_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/laplacian_analysis.h>

#include <type_traits>

namespace datamunge::geometry {
static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D) && std::is_standard_layout_v<Point2D>);
LaplacianCurveStudy laplacian_demo_curve() {
  datamunge_geometry_LaplacianCurveStudy c;
  datamunge_geometry_laplacian_demo_curve(&c);
  constexpr int n = DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES;
  LaplacianCurveStudy out;
  out.vertices.reserve(n);
  out.reference.reserve(n);
  out.neighbors.resize(n);
  for (int i = 0; i < n; ++i) {
    out.vertices.push_back({c.vertices[i].x, c.vertices[i].y});
    out.reference.push_back({c.reference[i].x, c.reference[i].y});
    out.neighbors[i].assign(c.neighbors + c.neighbor_offsets[i], c.neighbors + c.neighbor_offsets[i + 1]);
  }
  out.fixed.assign(c.fixed, c.fixed + n);
  return out;
}
long double laplacian_point_mse(
    const std::vector<Point2D>& observed,
    const std::vector<Point2D>& reference) {
  long double out = 0;
  base::check(datamunge_geometry_laplacian_point_mse(
      reinterpret_cast<const datamunge_geometry_Point2D*>(observed.data()), observed.size(),
      reinterpret_cast<const datamunge_geometry_Point2D*>(reference.data()), reference.size(), &out));
  return out;
}
} // namespace datamunge::geometry
