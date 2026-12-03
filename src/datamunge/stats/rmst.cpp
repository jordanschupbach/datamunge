/// @file rmst.cpp
/// @brief C++ wrappers over the C API in rmst.h.

#include <datamunge/stats/rmst.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/rmst.h>

namespace datamunge::stats {

static_assert(sizeof(SurvivalObservation) == sizeof(datamunge_stats_SurvivalObservation));

/// @brief Conversions from the C records.
namespace {

/// @brief C++ estimate from the C record.
RmstEstimate from_c(const datamunge_stats_RmstEstimate& c) {
    return {c.tau, c.rmst, c.standard_error, c.lower, c.upper, c.rmtl};
}

/// @brief C++ contrast from the C record.
RmstContrast from_c(const datamunge_stats_RmstContrast& c) {
    return {c.estimate, c.standard_error, c.lower, c.upper, c.p_value};
}

/// @brief C view of follow-up records (layout-identical).
const datamunge_stats_SurvivalObservation* c_view(const std::vector<SurvivalObservation>& v) noexcept {
    return reinterpret_cast<const datamunge_stats_SurvivalObservation*>(v.data());
}

} // namespace

RmstEstimate rmst(const std::vector<SurvivalObservation>& observations, double tau, double confidence) {
    datamunge_stats_RmstEstimate e{};
    base::check(datamunge_stats_rmst(c_view(observations), observations.size(), tau, confidence, &e));
    return from_c(e);
}

RmstComparison rmst_compare(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                            double tau, double confidence) {
    datamunge_stats_RmstComparison r{};
    base::check(datamunge_stats_rmst_compare(c_view(observations), observations.size(), groups.data(), groups.size(),
                                             tau, confidence, &r));
    RmstComparison c;
    for (std::size_t g = 0; g < 2; ++g) {
        c.groups[g] = r.groups[g];
        c.arms[g] = from_c(r.arms[g]);
    }
    c.difference = from_c(r.difference);
    c.ratio = from_c(r.ratio);
    c.time_lost_ratio = from_c(r.time_lost_ratio);
    return c;
}

} // namespace datamunge::stats
