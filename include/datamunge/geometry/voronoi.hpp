#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/delaunay.hpp>
#include <datamunge/geometry/point2d.hpp>
#include <datamunge/geometry/voronoi.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace datamunge::geometry {

namespace detail {
inline Point2D circumcenter(const Point2D& a, const Point2D& b, const Point2D& c) {
    const datamunge_geometry_Point2D r = datamunge_geometry_circumcenter({a.x, a.y}, {b.x, b.y}, {c.x, c.y});
    return Point2D{r.x, r.y};
}
} // namespace detail

struct VoronoiDiagram {
    /// @brief The circumcenter of each Delaunay triangle -- the Voronoi diagram's vertices
    ///        (may repeat a coordinate if it's shared by multiple cells; kept as plain
    ///        resolved points rather than a shared, index-referenced pool for a simpler,
    ///        binding-friendly shape).
    std::vector<Point2D> vertices;
    /// @brief cells[i] is points[i]'s Voronoi cell boundary, as circumcenters in angular
    ///        order around points[i]. For an INTERIOR point this is a closed polygon (as with
    ///        any polygon in this module, the closing edge back to cells[i].front() is
    ///        implicit). For a point on the convex hull, the true Voronoi cell is unbounded --
    ///        this only returns its FINITE portion (an open polyline, missing the two rays to
    ///        infinity), since robustly constructing those rays is out of scope here. Empty
    ///        for a point that ended up in no Delaunay triangle (possible for an
    ///        exactly-duplicated input point).
    std::vector<std::vector<Point2D>> cells;
};

/// @brief The Voronoi diagram of @p points, computed as the dual of their Delaunay
///        triangulation (delaunay_triangulation()) -- see VoronoiDiagram's cells field for
///        the important caveat about unbounded cells at the convex hull boundary. Fewer than
///        3 points produce an empty diagram (matching delaunay_triangulation()).
[[nodiscard]] inline VoronoiDiagram voronoi_diagram(const std::vector<Point2D>& points) {
    static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));
    datamunge_geometry_VoronoiDiagram d{};
    base::check(datamunge_geometry_voronoi_diagram(reinterpret_cast<const datamunge_geometry_Point2D*>(points.data()),
                                                   points.size(), &d));
    const base::Handle<datamunge_geometry_VoronoiDiagram, datamunge_geometry_VoronoiDiagram_free> owned(&d);
    VoronoiDiagram result;
    result.vertices.reserve(d.vertex_count);
    for (std::size_t i = 0; i < d.vertex_count; ++i) result.vertices.push_back(Point2D{d.vertices[i].x, d.vertices[i].y});
    result.cells.resize(d.cell_count);
    for (std::size_t pi = 0; pi < d.cell_count; ++pi) {
        auto& cell = result.cells[pi];
        cell.reserve(d.cell_offsets[pi + 1] - d.cell_offsets[pi]);
        for (std::size_t k = d.cell_offsets[pi]; k < d.cell_offsets[pi + 1]; ++k)
            cell.push_back(Point2D{d.cell_points[k].x, d.cell_points[k].y});
    }
    return result;
}

} // namespace datamunge::geometry
