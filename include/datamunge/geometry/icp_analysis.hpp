#pragma once
/// @file icp_analysis.hpp
/// @brief Native planar registration fixtures, checked pose application and actual-state graphics.
#include <cmath>
#include <datamunge/geometry/icp.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <format>
#include <stdexcept>
namespace datamunge::geometry {
/// @brief Return the original perturbed five-by-five grid in its original loop order.
/// Uses 3*i+.3*sin(i+j),3*j+.2*cos(i*j), i then j from zero through four.
/// Owns all 25 points; no RNG, external data, mutation or retained references.
/// @return Original finite deterministic source cloud.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::geometry::icp_example_source().size()); // 25
/// @endcode
/// @see icp_transform_points(), icp_trace()
std::vector<Point2D> icp_example_source();

/// @brief Apply one finite planar rigid pose to a complete finite borrowed cloud.
/// Checks all input coordinates and pose before output allocation. Empty clouds
/// produce empty output after pose validation. O(N) time/owned storage, no shared
/// state/mutation/retained references. Ordinary checked double arithmetic may
/// round or overflow; no normalization or hidden fitting is performed.
/// @param points Borrowed complete finite points.
/// @param angle Finite radians, unwrapped values allowed.
/// @param translation Finite translation, default zero.
/// @return Owned transformed points in original order.
/// @throws std::invalid_argument On nonfinite input coordinates/pose.
/// @throws std::overflow_error On nonfinite transformed coordinates.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto p=dm::geometry::icp_transform_points({{1,2}},0,{3,4});
/// std::print("{} {}\n",p[0].x,p[0].y); // 4 6
/// @endcode
/// @see icp_run()
std::vector<Point2D> icp_transform_points(
    const std::vector<Point2D>& points, double angle, Point2D translation = {0, 0});

/// @brief Plot supplied original source, target and actual final working cloud.
/// Validates all coordinates, and final cloud/source size, before graphics.
/// Does not rerun registration or certify that an edited run came from the
/// supplied inputs. O(N+M) point/graphic storage, no retained references or mutation.
/// Axes use data ranges; aspect ratio is not an isometric geometry certificate.
/// @param source Borrowed complete original source, empty allowed.
/// @param target Borrowed complete original target, empty allowed.
/// @param run Borrowed actual final working state; aligned size must equal source size.
/// @return Owned native scatter plot, ready for titles/limits/save_svg().
/// @throws std::invalid_argument On nonfinite point coordinates or mismatched final size.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto r=dm::geometry::icp_run({{0,0}},{{1,0}},1);
/// const auto p=dm::geometry::icp_alignment_plot({{0,0}},{{1,0}},r);
/// std::print("{}\n",p.to_svg().empty()); // false
/// @endcode
/// @see icp_run(), icp_step_diagram()
graphics::RPlot icp_alignment_plot(
    const std::vector<Point2D>& source, const std::vector<Point2D>& target, const IcpRun& run);

/// @brief Draw one actual captured matching/update as a native method diagram.
/// Displays actual selected target indices and error/angle/translation values;
/// it neither replays an update nor proves an edited record's mathematical origin.
/// Validates visited dimensions, indices and displayed scalar domains. A complete
/// source-point display quota precedes string/layout construction. No input
/// mutation, retained references or shared state; O(N) label work/storage.
/// @param trace Borrowed actual input/history bundle.
/// @param step Zero-based captured step, default zero.
/// @param max_points Complete displayed source count cap, default 12; zero disables.
/// @return Owned fitted native method Diagram.
/// @throws std::out_of_range On absent step.
/// @throws std::invalid_argument On visited shape/index/scalar errors.
/// @throws std::length_error On exceeded nonzero display quota.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::geometry::icp_trace({{0,0}},{{1,0}},1);
/// std::print("{}\n",dm::geometry::icp_step_diagram(t).to_svg().empty()); // false
/// @endcode
/// @see icp_trace(), icp_alignment_plot()
graphics::Diagram icp_step_diagram(const IcpTrace& trace, std::size_t step = 0, std::size_t max_points = 12);
} // namespace datamunge::geometry
