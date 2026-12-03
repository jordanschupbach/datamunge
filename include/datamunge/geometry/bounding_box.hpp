#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/bounding_box.h>
#include <datamunge/geometry/point2d.hpp>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace datamunge::geometry {

struct BoundingBox {
    Point2D min;
    Point2D max;
};

/// @brief The axis-aligned bounding box of @p points. Throws std::invalid_argument for an
///        empty point set.
[[nodiscard]] inline BoundingBox bounding_box(const std::vector<Point2D>& points) {
    std::vector<datamunge_geometry_Point2D> c;
    c.reserve(points.size());
    for (const auto& p : points) c.push_back({p.x, p.y});
    datamunge_geometry_BoundingBox bb{};
    base::check(datamunge_geometry_bounding_box(c.data(), c.size(), &bb));
    return {{bb.min.x, bb.min.y}, {bb.max.x, bb.max.y}};
}

} // namespace datamunge::geometry
