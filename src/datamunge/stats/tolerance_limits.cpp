/// @file tolerance_limits.cpp
/// @brief Tolerance limits (wrapper over the C API in tolerance_limits.h).

#include <datamunge/stats/tolerance_limits.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/tolerance_limits.h>

namespace datamunge::stats {

namespace {

/// @brief Converts a C interval.
ToleranceInterval convert(const datamunge_stats_ToleranceInterval& c) {
    return {c.lower, c.upper, c.factor, c.lower_rank, c.upper_rank, c.achieved_confidence, c.feasible != 0};
}

/// @brief C side.
datamunge_stats_ToleranceSide cside(ToleranceSide s) { return static_cast<datamunge_stats_ToleranceSide>(s); }

/// @brief C method.
datamunge_stats_NormalToleranceMethod cmethod(NormalToleranceMethod m) {
    return static_cast<datamunge_stats_NormalToleranceMethod>(m);
}

} // namespace

double normal_tolerance_factor(std::size_t n, double coverage, double confidence, ToleranceSide side,
                               NormalToleranceMethod method) {
    double out = 0;
    base::check(datamunge_stats_normal_tolerance_factor(n, coverage, confidence, cside(side), cmethod(method), &out));
    return out;
}

ToleranceInterval normal_tolerance_interval(const std::vector<double>& x, double coverage, double confidence,
                                            ToleranceSide side, NormalToleranceMethod method) {
    datamunge_stats_ToleranceInterval c{};
    base::check(datamunge_stats_normal_tolerance_interval(x.data(), x.size(), coverage, confidence, cside(side),
                                                          cmethod(method), &c));
    return convert(c);
}

ToleranceInterval nonparametric_tolerance_interval(const std::vector<double>& x, double coverage, double confidence,
                                                   ToleranceSide side) {
    datamunge_stats_ToleranceInterval c{};
    base::check(datamunge_stats_nonparametric_tolerance_interval(x.data(), x.size(), coverage, confidence, cside(side),
                                                                 &c));
    return convert(c);
}

} // namespace datamunge::stats
