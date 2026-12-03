/// @file mesh2d.cpp
/// @brief Mesh2D builders and boundary extraction (wrappers over datamunge/fem/mesh2d.h).
#include <datamunge/fem/mesh2d.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fem/mesh2d.h>

namespace datamunge::fem {

namespace {

static_assert(sizeof(datamunge::geometry::Point2D) == sizeof(datamunge_geometry_Point2D));
static_assert(sizeof(datamunge::geometry::Triangle) == sizeof(datamunge_geometry_Triangle));

/// @brief The C view of a C++ point vector (same layout).
const datamunge_geometry_Point2D* cpoints(const std::vector<datamunge::geometry::Point2D>& p) {
    return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}

/// @brief The C view of a C++ face vector (same layout).
const datamunge_geometry_Triangle* ctriangles(const std::vector<datamunge::geometry::Triangle>& t) {
    return reinterpret_cast<const datamunge_geometry_Triangle*>(t.data());
}

/// @brief Owned C++ copy of C faces.
std::vector<datamunge::geometry::Triangle> take_triangles(datamunge_geometry_Triangle* t, std::size_t n) {
    const base::CBuffer<datamunge_geometry_Triangle> owned(t);
    std::vector<datamunge::geometry::Triangle> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back({t[i].a, t[i].b, t[i].c});
    return out;
}

} // namespace

Mesh2D make_rectangular_mesh2d(double x0, double y0, double x1, double y1, std::size_t nx, std::size_t ny) {
    datamunge_geometry_Point2D* nodes = nullptr;
    datamunge_geometry_Triangle* tris = nullptr;
    std::size_t node_count = 0, triangle_count = 0;
    base::check(datamunge_fem_make_rectangular_mesh2d(x0, y0, x1, y1, nx, ny, &nodes, &node_count, &tris, &triangle_count));
    const base::CBuffer<datamunge_geometry_Point2D> owned_nodes(nodes);
    Mesh2D mesh;
    mesh.triangles = take_triangles(tris, triangle_count);
    mesh.nodes.reserve(node_count);
    for (std::size_t i = 0; i < node_count; ++i) mesh.nodes.push_back({nodes[i].x, nodes[i].y});
    return mesh;
}

Mesh2D make_mesh2d_from_points(const std::vector<datamunge::geometry::Point2D>& points) {
    datamunge_geometry_Triangle* tris = nullptr;
    std::size_t count = 0;
    base::check(datamunge_fem_make_mesh2d_from_points(cpoints(points), points.size(), &tris, &count));
    Mesh2D mesh;
    mesh.triangles = take_triangles(tris, count);
    mesh.nodes = points;
    return mesh;
}

std::vector<int> boundary_nodes(const Mesh2D& mesh) {
    int* nodes = nullptr;
    std::size_t count = 0;
    base::check(datamunge_fem_boundary_nodes(ctriangles(mesh.triangles), mesh.triangles.size(), &nodes, &count));
    const base::CBuffer<int> owned(nodes);
    return std::vector<int>(nodes, nodes + count);
}

} // namespace datamunge::fem
