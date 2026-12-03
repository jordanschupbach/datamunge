/// @file staggered_did.cpp
/// @brief Callaway-Sant'Anna group-time effects and aggregations (C++ wrapper over staggered_did.h).
#include <datamunge/causal/staggered_did.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/staggered_did.h>

#include <stdexcept>

namespace datamunge::causal {
/// @brief Implementation helpers local to this translation unit.
namespace {
/// @brief Copies a C aggregated effect.
/// @param c The C effect.
/// @return The C++ effect.
AggregatedEffect from_c(const datamunge_causal_AggregatedEffect& c) {
    return {c.key, c.att, c.standard_error, c.lower, c.upper};
}

/// @brief Owns a C result.
struct Owner {
    datamunge_causal_StaggeredDid r{};
    ~Owner() { datamunge_causal_StaggeredDid_free(&r); }
};
} // namespace

StaggeredDid staggered_did(const std::vector<double>& unit, const std::vector<double>& period,
                           const std::vector<double>& cohort, const std::vector<double>& outcome,
                           const StaggeredDidOptions& options) {
    const std::size_t rows = unit.size();
    if (rows == 0 || period.size() != rows || cohort.size() != rows || outcome.size() != rows)
        throw std::invalid_argument("staggered_did: unit, period, cohort and outcome must have equal length");
    const datamunge_causal_StaggeredDidOptions o{
        options.control_group == DidControlGroup::not_yet_treated ? DATAMUNGE_CAUSAL_DID_NOT_YET_TREATED
                                                                  : DATAMUNGE_CAUSAL_DID_NEVER_TREATED,
        options.base_period == DidBasePeriod::universal ? DATAMUNGE_CAUSAL_DID_BASE_UNIVERSAL
                                                        : DATAMUNGE_CAUSAL_DID_BASE_VARYING,
        options.anticipation, options.confidence};
    Owner c;
    base::check(datamunge_causal_staggered_did(unit.data(), period.data(), cohort.data(), outcome.data(), rows, &o,
                                               &c.r));
    StaggeredDid out;
    out.group_time.reserve(c.r.group_time_count);
    for (std::size_t k = 0; k < c.r.group_time_count; ++k) {
        const auto& e = c.r.group_time[k];
        out.group_time.push_back({e.group, e.time, e.base, e.att, e.standard_error, e.lower, e.upper, e.treated,
                                  e.controls});
    }
    for (std::size_t k = 0; k < c.r.event_study_count; ++k) out.event_study.push_back(from_c(c.r.event_study[k]));
    out.dynamic_overall = from_c(c.r.dynamic_overall);
    for (std::size_t k = 0; k < c.r.by_group_count; ++k) out.by_group.push_back(from_c(c.r.by_group[k]));
    out.group_overall = from_c(c.r.group_overall);
    out.simple = from_c(c.r.simple);
    out.units = c.r.units;
    return out;
}

} // namespace datamunge::causal
