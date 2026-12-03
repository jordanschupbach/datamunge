#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/point2d.hpp>
#include <datamunge/geometry/simplify_polyline.h>

#include <cmath>
#include <cstddef>
#include <vector>

namespace datamunge::geometry {

namespace detail {
inline double point_to_line_distance(const Point2D& p, const Point2D& a, const Point2D& b) {
    return datamunge_geometry_point_to_line_distance({p.x, p.y}, {a.x, a.y}, {b.x, b.y});
}
} // namespace detail

/// @brief Simplifies a polyline (Douglas-Peucker): recursively keeps only the point(s)
///        farthest from the current baseline segment whenever that distance exceeds
///        @p epsilon, discarding everything closer. Fewer than 3 points are returned
///        unchanged (nothing to simplify).
[[nodiscard]] inline std::vector<Point2D> simplify_polyline(const std::vector<Point2D>& points, double epsilon) {
    std::vector<datamunge_geometry_Point2D> c;
    c.reserve(points.size());
    for (const auto& p : points) c.push_back({p.x, p.y});
    datamunge_geometry_Point2D* kept = nullptr;
    std::size_t count = 0;
    base::check(datamunge_geometry_simplify_polyline(c.data(), c.size(), epsilon, &kept, &count));
    base::CBuffer<datamunge_geometry_Point2D> owned(kept);
    std::vector<Point2D> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.push_back({kept[i].x, kept[i].y});
    return out;
}

} // namespace datamunge::geometry
