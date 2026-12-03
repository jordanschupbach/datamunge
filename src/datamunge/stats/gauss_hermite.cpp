/// @file gauss_hermite.cpp
/// @brief C++ wrapper over the C Gauss-Hermite rule (datamunge/stats/gauss_hermite.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gauss_hermite.h>
#include <datamunge/stats/gauss_hermite.hpp>

namespace datamunge::stats {

GaussHermiteRule normal_gauss_hermite(std::size_t points) {
    GaussHermiteRule rule;
    rule.nodes.resize(points);
    rule.weights.resize(points);
    base::check(datamunge_stats_normal_gauss_hermite(points, rule.nodes.data(), rule.weights.data()));
    return rule;
}

} // namespace datamunge::stats
