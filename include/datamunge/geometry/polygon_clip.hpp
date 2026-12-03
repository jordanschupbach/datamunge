#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/point2d.hpp>
#include <datamunge/geometry/polygon_clip.h>
#include <datamunge/geometry/segment_intersection.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::geometry {

namespace detail {
inline bool inside_clip_edge(const Point2D& p, const Point2D& edge_a, const Point2D& edge_b) {
    return datamunge_geometry_inside_clip_edge({p.x, p.y}, {edge_a.x, edge_a.y}, {edge_b.x, edge_b.y}) != 0;
}
} // namespace detail

/// @brief Clips @p subject (any simple polygon, convex or not) against @p clip (Sutherland-
///        Hodgman) and returns their intersection as a new polygon. @p clip MUST be convex
///        AND counterclockwise-ordered (exactly what convex_hull() produces) -- the algorithm
///        processes it one directed edge at a time, keeping only the subject-polygon portion
///        to the left of every edge, so a clockwise or non-convex clip polygon silently
///        produces a wrong (or empty) result rather than an error. Returns an empty polygon
///        if the two don't overlap at all.
[[nodiscard]] inline std::vector<Point2D> clip_polygon(const std::vector<Point2D>& subject, const std::vector<Point2D>& clip) {
    static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
    datamunge_geometry_Point2D* out = nullptr;
    std::size_t n = 0;
    base::check(datamunge_geometry_clip_polygon(reinterpret_cast<const datamunge_geometry_Point2D*>(subject.data()),
                                                subject.size(),
                                                reinterpret_cast<const datamunge_geometry_Point2D*>(clip.data()),
                                                clip.size(), &out, &n));
    base::CBuffer<datamunge_geometry_Point2D> owned(out);
    std::vector<Point2D> output;
    output.reserve(n);
    for (std::size_t i = 0; i < n; ++i) output.push_back(Point2D{out[i].x, out[i].y});
    return output;
}

} // namespace datamunge::geometry
