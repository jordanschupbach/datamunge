#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/geometry/frechet.h>
#include <datamunge/geometry/point2d.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace datamunge::geometry {

/// @brief The discrete Fréchet distance between two point sequences ("curves") p and q
///        (Eiter & Mannila, 1994): the minimum, over every monotone coupling between the two
///        curves, of the MAXIMUM pairwise distance along that coupling -- informally, the
///        shortest leash length needed for a person walking along p and a dog walking along q
///        (both only moving forward, never backward) to stay connected the whole way.
///        Computed via the standard O(n*m) dynamic program (bottom-up, not the naive
///        exponential recursion). Differs from DTW in exactly one respect: DTW sums
///        (cumulative cost) where Fréchet takes a max (bottleneck cost) -- Fréchet cares about
///        the worst single moment of divergence, DTW about total accumulated divergence.
[[nodiscard]] inline double discrete_frechet_distance(const std::vector<Point2D>& p, const std::vector<Point2D>& q) {
    std::vector<datamunge_geometry_Point2D> cp, cq;
    cp.reserve(p.size());
    cq.reserve(q.size());
    for (const auto& v : p) cp.push_back({v.x, v.y});
    for (const auto& v : q) cq.push_back({v.x, v.y});
    double out = 0;
    base::check(datamunge_geometry_discrete_frechet_distance(cp.data(), cp.size(), cq.data(), cq.size(), &out));
    return out;
}

} // namespace datamunge::geometry
