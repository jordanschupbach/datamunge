/// @file hull_algorithms.cpp
/// @brief Chan's algorithm, binary-search tangents, convex layers and random point clouds
///        (wrappers over datamunge/geometry/hull_algorithms.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/hull_algorithms.h>
#include <datamunge/geometry/hull_algorithms.hpp>

#include <utility>

namespace datamunge::geometry {

/// @brief Helpers private to this file.
namespace {

static_assert(sizeof(Point2D) == sizeof(datamunge_geometry_Point2D));

/// @brief C view of a point vector (same layout).
const datamunge_geometry_Point2D* cpoints(const std::vector<Point2D>& p) {
    return reinterpret_cast<const datamunge_geometry_Point2D*>(p.data());
}

/// @brief C++ copy of @p n C points.
std::vector<Point2D> copy_points(const datamunge_geometry_Point2D* p, std::size_t n) {
    std::vector<Point2D> out;
    out.reserve(n);
    for (std::size_t i = 0; i < n; ++i) out.push_back({p[i].x, p[i].y});
    return out;
}

/// @brief Owning guard for a C ChanResult.
using ChanHandle = base::Handle<datamunge_geometry_ChanResult, datamunge_geometry_ChanResult_free>;

} // namespace

TangentSearch convex_polygon_tangent(const std::vector<Point2D>& polygon, const Point2D& p) {
    datamunge_geometry_TangentSearch c{};
    base::check(datamunge_geometry_convex_polygon_tangent(cpoints(polygon), polygon.size(), {p.x, p.y}, &c));
    const base::Handle<datamunge_geometry_TangentSearch, datamunge_geometry_TangentSearch_free> owned(&c);
    TangentSearch out;
    out.index = c.index;
    out.probes.assign(c.probes, c.probes + c.probe_count);
    out.orientation_tests = c.orientation_tests;
    return out;
}

ChanResult chans_algorithm_trace(const std::vector<Point2D>& points, const ChanOptions& options) {
    const datamunge_geometry_ChanOptions o{options.initial_m, options.square_guess ? 1 : 0, options.binary_tangent ? 1 : 0,
                                           options.record_geometry ? 1 : 0};
    datamunge_geometry_ChanResult c{};
    base::check(datamunge_geometry_chans_algorithm_trace(cpoints(points), points.size(), &o, &c));
    const ChanHandle owned(&c);
    ChanResult result;
    result.hull = copy_points(c.hull, c.hull_count);
    result.rounds.reserve(c.round_count);
    for (std::size_t r = 0; r < c.round_count; ++r) {
        const auto& cr = c.rounds[r];
        ChanRound round;
        round.m                   = cr.m;
        round.groups              = cr.groups;
        round.group_hull_vertices = cr.group_hull_vertices;
        round.wrap_steps          = cr.wrap_steps;
        round.completed           = cr.completed != 0;
        round.hull_tests          = cr.hull_tests;
        round.wrap_tests          = cr.wrap_tests;
        if (cr.group_hull_offsets) {
            round.group_hulls.reserve(static_cast<std::size_t>(cr.groups));
            for (int g = 0; g < cr.groups; ++g)
                round.group_hulls.push_back(copy_points(cr.group_hull_points + cr.group_hull_offsets[g],
                                                        cr.group_hull_offsets[g + 1] - cr.group_hull_offsets[g]));
            round.wrap_path = copy_points(cr.wrap_path, cr.wrap_path_count);
        }
        result.rounds.push_back(std::move(round));
    }
    result.orientation_tests = c.orientation_tests;
    result.distinct_points   = c.distinct_points;
    return result;
}

std::vector<Point2D> chans_algorithm(std::vector<Point2D> points) { return chans_algorithm_trace(points).hull; }

std::vector<int> convex_layers(const std::vector<Point2D>& points) {
    std::vector<int> layer(points.size(), -1);
    base::check(datamunge_geometry_convex_layers(cpoints(points), points.size(), layer.data()));
    return layer;
}

std::vector<Point2D> random_point_cloud(int n, PointCloud cloud, std::uint64_t seed) {
    datamunge_geometry_Point2D* raw   = nullptr;
    std::size_t                 count = 0;
    base::check(datamunge_geometry_random_point_cloud(n, static_cast<datamunge_geometry_PointCloud>(cloud), seed, &raw,
                                                      &count));
    const base::CBuffer<datamunge_geometry_Point2D> owned(raw);
    return copy_points(raw, count);
}

} // namespace datamunge::geometry
