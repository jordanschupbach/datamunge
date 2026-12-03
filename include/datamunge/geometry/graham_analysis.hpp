#pragma once
/// @file graham_analysis.hpp
/// @brief Preserved twenty-point Graham fixture and native equal-scale hull presentation.
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <datamunge/geometry/graham_analysis.h>
#include <datamunge/geometry/graham_scan.hpp>
#include <datamunge/plot/plot.hpp>

namespace datamunge::geometry {
/// @brief Return the original report's fixed twenty-point cloud, including eight extremes.
/// Owns ordinary integer-valued coordinates; no random generator or dataset fetch.
/// @return Independent editable original fixture in its historical order.
/// @par Example
/// @code
/// const auto p=dm::geometry::graham_demo_points();
/// std::print("{} {}\n",p.size(),dm::geometry::graham_scan(p).size()); // 20 8
/// @endcode
/// @see graham_hull_plot()
inline std::vector<Point2D> graham_demo_points() {
  std::vector<Point2D> out(DATAMUNGE_GEOMETRY_GRAHAM_DEMO_POINTS);
  datamunge_geometry_graham_demo_points(reinterpret_cast<datamunge_geometry_Point2D*>(out.data()));
  return out;
}
/// @brief Draw copied input points and a supplied hull on equal coordinate scales.
/// This is presentation, not a hull validator: the supplied analysis should come
/// from these points. A square 720-pixel data region and equal coordinate spans
/// preserve geometry. Coordinates must be finite and the padded display span
/// must remain representable. Plot limits intentionally exclude general
/// full-range binary64 geometry even though the hull kernel supports it.
/// Empty inputs are rejected. Point/line outputs are drawn without a filled
/// polygon. No caller references survive; editing size/margins/limits may change
/// equal scaling, so preserve their relationship when editing the returned plot.
/// @param points Nonempty finite cloud to display, not mutated.
/// @param analysis Actual hull result corresponding to the same cloud.
/// @return Owned editable native plot with hull outline/fill and input markers.
/// @throws std::invalid_argument For empty/nonfinite input or unrepresentable display span.
/// @throws std::bad_alloc On allocation failure.
/// @throws std::length_error On container exhaustion.
/// @par Example
/// @code
/// const auto p=dm::geometry::graham_demo_points();
/// dm::geometry::graham_hull_plot(p,dm::geometry::graham_scan_analyze(p)).save_svg("build/graham.svg");
/// @endcode
/// @see graham_scan_analyze(), graham_demo_points()
graphics::RPlot graham_hull_plot(
    const std::vector<Point2D>& points,
    const GrahamAnalysis&       analysis);
} // namespace datamunge::geometry
