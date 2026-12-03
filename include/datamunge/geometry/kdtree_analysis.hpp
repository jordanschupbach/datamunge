#pragma once
/// @file kdtree_analysis.hpp
/// @brief Original k-d-tree fixture and checked actual-visit cloud graphics.
#include <algorithm>
#include <cmath>
#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/kdtree.hpp>
#include <datamunge/geometry/kdtree_analysis.h>
#include <datamunge/plot/plot.hpp>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
namespace datamunge::geometry {
/// @brief Generate the original200-point uniform[0,20) seed9001 mt19937 cloud or a complete prefix extension.
/// Retains original engine/distribution/draw order; exact mapping is standard-
/// library dependent. Whole n admission precedes point allocation. No global RNG.
/// @param n Complete point count, default original200, zero allowed.
/// @param seed Local mt19937 seed, default original9001.
/// @param max_points Complete point ceiling, default million, zero off.
/// @return Owned complete generated cloud in input order.
/// @throws std::length_error On enabled ceiling/container limits.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// std::print("{}\n",dm::geometry::kd_demo_points().size()); // 200
/// @endcode
/// @see KDTree2D
inline std::vector<Point2D>
kd_demo_points(std::size_t n = 200, unsigned seed = 9001, std::size_t max_points = 1000000) {
  datamunge_geometry_Point2D* raw = nullptr;
  base::check(datamunge_geometry_kd_demo_points(n, seed, max_points, &raw));
  const base::Handle<void, datamunge_free> owned(raw);
  std::vector<Point2D> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.push_back({raw[i].x, raw[i].y});
  return out;
}
/// @brief Plot the owned original cloud, actually visited nodes, selected nearest and query.
/// No nearest-query/distance replay. Validates complete display count/finite bounds
/// and visited input identities, not full provenance of caller-edited histories.
/// O(n+records) copied graphic work/storage; square720data region on850canvas
/// preserves equal coordinates. Later size/margin/limit edits may alter that.
/// @param t Borrowed actual owned nearest trace.
/// @param max_points Complete display point ceiling, default10000, zero off.
/// @return Owned native plot ready for title()/save_svg().
/// @throws std::invalid_argument On empty/nonfinite/bad visited identities or padded-span failure.
/// @throws std::length_error On enabled complete point ceiling.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::geometry::KDTree2D({{0,0},{2,0}}).nearest_trace({1,1});
/// std::print("{}\n",dm::geometry::kd_trace_plot(t).to_svg().empty()); // false
/// @endcode
/// @see KDNearestTrace
graphics::RPlot kd_trace_plot(const KDNearestTrace& t, std::size_t max_points = 10000);
} // namespace datamunge::geometry
