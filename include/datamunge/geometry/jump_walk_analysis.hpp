#pragma once
/// @file jump_walk_analysis.hpp
/// @brief Preserved point-location fixture, bounded regular meshes and actual native graphics.
#include <algorithm>
#include <cmath>
#include <datamunge/geometry/jump_and_walk.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>
#include <format>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
namespace datamunge::geometry {
/// @brief Return the original sixty-point seed7 mt19937 uniform[0,100) fixture.
/// Retains the original engine, draw order and reference libstdc++ floating-point
/// mapping through the shared native rectangle generator.
/// Owned points, no global RNG, retained references or mutation.
/// @return Sixty complete original query-mesh sites.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::geometry::jump_walk_demo_points().size()); // 60
/// @endcode
/// @see delaunay_triangulation()
std::vector<Point2D> jump_walk_demo_points();

/// @brief Owned finite mesh input for controlled location experiments.
/// Points use row-major original identities; triangles are strict CCW and in
/// cell-row,cell-column,two-face order. No locator or borrowed internal pointers.
/// @par Example
/// @code
/// const auto m=dm::geometry::jump_walk_grid(1);
/// std::print("{} {}\n",m.points.size(),m.triangles.size()); // 4 2
/// @endcode
/// @see jump_walk_grid()
struct LocateMesh {
  std::vector<Point2D>  points;    ///< Owned complete original point coordinates.
  std::vector<Triangle> triangles; ///< Owned complete strict CCW faces in stable order.
};
/// @brief Generate a square integer grid with the lower-left to upper-right diagonal in each cell.
/// For side cells per axis, P=(side+1)^2 and T=2*side^2. Coordinates0..side are
/// exactly represented for side<=2^26. Each square's four corners are cocircular;
/// the fixed diagonals give a valid Delaunay triangulation without another solve.
/// Complete P+T admission and checked products precede allocation. O(P+T) owned
/// output/work, no randomness/shared state. Ceiling counts records, not bytes/RAM.
/// @param side Positive cells per axis, at most2^26.
/// @param max_records Complete P+T ceiling, default million; zero disables optional cap.
/// @return Owned complete grid and triangle list, no locator lifetime dependency.
/// @throws std::invalid_argument On zero side.
/// @throws std::length_error On representation/product/container limits or enabled ceiling.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto m=dm::geometry::jump_walk_grid(2);
/// std::print("{} {}\n",m.points.size(),m.triangles.size()); // 9 8
/// @endcode
/// @see TriangulationLocator
LocateMesh jump_walk_grid(std::size_t side, std::size_t max_records = 1000000);

/// @brief Diagram the first actual crossed/boundary edge of a producing trace.
/// Reads recorded face/endpoints/sign/neighbor without recomputing orientation or
/// search. Validates local visited bounds/finite coordinates and negative sign,
/// not full provenance of caller-edited histories. Constant graphic primitive count.
/// @param t Borrowed original-mesh/actual-test trace with a negative inspection.
/// @return Owned fitted four-node method Diagram of that actual decision.
/// @throws std::invalid_argument On absent negative test or invalid visited fields.
/// @throws std::bad_alloc On graphics allocation failure.
/// @par Example
/// @code
/// const std::vector<dm::geometry::Point2D> p={{0,0},{4,0},{4,4},{0,4}};
/// const std::vector<dm::geometry::Triangle> f={{0,1,2},{0,2,3}};
/// std::print("{}\n",dm::geometry::jump_walk_diagram(dm::geometry::TriangulationLocator(p,f).trace({3,1},1)).to_svg().empty()); // false
/// @endcode
/// @see TriangulationLocator::trace()
graphics::Diagram jump_walk_diagram(const LocateTrace& t);

/// @brief Plot a complete recorded mesh, actual entered-face centroid route and query.
/// Centroid connectors visualize entered-face order, not the geometric path of a
/// straight-line walk. Selected containment face is filled only on Located.
/// Uses square720pixel data region/equal finite padded spans on an850square canvas.
/// Complete P+T+steps admission and finite/index checks precede graphic copies;
/// no orientation/location replay or retained references. Not a trace provenance
/// validator. O(P+T+steps) graphics/validation, excluding SVG serialization.
/// @param t Borrowed complete owned mesh and actual entry trace.
/// @param max_records Complete displayed P+T+steps ceiling, default10000, zero off.
/// @return Owned native plot ready for title()/save_svg().
/// @throws std::invalid_argument On empty mesh/nonfinite/bad indices or unrepresentable padded spans.
/// @throws std::length_error On size overflow or enabled complete display ceiling.
/// @throws std::bad_alloc On graphics allocation failure.
/// @par Example
/// @code
/// const auto m=dm::geometry::jump_walk_grid(1);
/// const auto t=dm::geometry::TriangulationLocator(m.points,m.triangles).trace({.75,.25});
/// std::print("{}\n",dm::geometry::jump_walk_plot(t).to_svg().empty()); // false
/// @endcode
/// @see jump_walk_diagram()
graphics::RPlot jump_walk_plot(const LocateTrace& t, std::size_t max_records = 10000);
} // namespace datamunge::geometry
