#pragma once
#include <datamunge/geometry/shoelace.hpp>
#include <datamunge/geometry/point_in_polygon.hpp>

#include <datamunge/geometry/point2d.hpp>
#include <datamunge/geometry/polygon.h>
#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace datamunge::geometry {

/// @brief The centroid (center of mass, assuming uniform density) of the polygon's ENCLOSED
///        AREA -- not the average of its vertex coordinates, which is a different point for
///        any non-regular polygon. Throws std::invalid_argument for a degenerate
///        (zero-area, e.g. collinear or fewer-than-3-vertex) polygon, since the formula
///        divides by the signed area.
[[nodiscard]] inline Point2D polygon_centroid(const std::vector<Point2D>& vertices) {
    static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
    datamunge_geometry_Point2D c{};
    base::check(datamunge_geometry_polygon_centroid(
        reinterpret_cast<const datamunge_geometry_Point2D*>(vertices.data()), vertices.size(), &c));
    return Point2D{c.x, c.y};
}

/// @brief True if @p vertices form a convex polygon: every triple of consecutive vertices
///        turns the same way (all left turns or all right turns), with no reflex vertices.
///        Fewer than 3 vertices is never convex.
[[nodiscard]] inline bool is_convex_polygon(const std::vector<Point2D>& vertices) {
    return datamunge_geometry_is_convex_polygon(
               reinterpret_cast<const datamunge_geometry_Point2D*>(vertices.data()), vertices.size()) != 0;
}

} // namespace datamunge::geometry
