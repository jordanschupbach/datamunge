/// @file nelson_aalen.cpp
/// @brief C++ wrapper over the C API in nelson_aalen.h.

#include <datamunge/stats/nelson_aalen.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/nelson_aalen.h>

#include <cstddef>

namespace datamunge::stats {

static_assert(sizeof(SurvivalObservation) == sizeof(datamunge_stats_SurvivalObservation));
static_assert(sizeof(NelsonAalenPoint) == sizeof(datamunge_stats_NelsonAalenPoint));
static_assert(offsetof(NelsonAalenPoint, time) == offsetof(datamunge_stats_NelsonAalenPoint, time));
static_assert(offsetof(NelsonAalenPoint, at_risk) == offsetof(datamunge_stats_NelsonAalenPoint, at_risk));
static_assert(offsetof(NelsonAalenPoint, events) == offsetof(datamunge_stats_NelsonAalenPoint, events));
static_assert(offsetof(NelsonAalenPoint, censored) == offsetof(datamunge_stats_NelsonAalenPoint, censored));
static_assert(offsetof(NelsonAalenPoint, increment) == offsetof(datamunge_stats_NelsonAalenPoint, increment));
static_assert(offsetof(NelsonAalenPoint, cumulative_hazard) ==
              offsetof(datamunge_stats_NelsonAalenPoint, cumulative_hazard));
static_assert(offsetof(NelsonAalenPoint, standard_error) == offsetof(datamunge_stats_NelsonAalenPoint, standard_error));
static_assert(offsetof(NelsonAalenPoint, lower) == offsetof(datamunge_stats_NelsonAalenPoint, lower));
static_assert(offsetof(NelsonAalenPoint, upper) == offsetof(datamunge_stats_NelsonAalenPoint, upper));
static_assert(offsetof(NelsonAalenPoint, survival) == offsetof(datamunge_stats_NelsonAalenPoint, survival));
static_assert(static_cast<int>(HazardTies::nelson_aalen) == DATAMUNGE_STATS_HAZARD_TIES_NELSON_AALEN);
static_assert(static_cast<int>(HazardTies::fleming_harrington) == DATAMUNGE_STATS_HAZARD_TIES_FLEMING_HARRINGTON);
static_assert(static_cast<int>(HazardInterval::log) == DATAMUNGE_STATS_HAZARD_INTERVAL_LOG);
static_assert(static_cast<int>(HazardInterval::plain) == DATAMUNGE_STATS_HAZARD_INTERVAL_PLAIN);

std::vector<NelsonAalenPoint> nelson_aalen(const std::vector<SurvivalObservation>& observations,
                                           const NelsonAalenOptions& options) {
    datamunge_stats_NelsonAalenOptions o;
    o.ties = static_cast<datamunge_stats_HazardTies>(options.ties);
    o.interval = static_cast<datamunge_stats_HazardInterval>(options.interval);
    o.confidence = options.confidence;
    o.entry = options.entry.data();
    o.n_entry = options.entry.size();
    std::vector<NelsonAalenPoint> out(observations.size());
    std::size_t count = 0;
    base::check(datamunge_stats_nelson_aalen(
        reinterpret_cast<const datamunge_stats_SurvivalObservation*>(observations.data()), observations.size(), &o,
        reinterpret_cast<datamunge_stats_NelsonAalenPoint*>(out.data()), &count));
    out.resize(count);
    return out;
}

} // namespace datamunge::stats
