/// @file extremal_index.cpp
/// @brief C++ API over the C implementation (datamunge/stats/extremal_index.h).
#include <datamunge/stats/extremal_index.h>
#include <datamunge/stats/extremal_index.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {

ExtremalIndex extremal_index(const std::vector<double>& data, double threshold, const ExtremalIndexOptions& options) {
    const datamunge_stats_ExtremalIndexOptions o{
        options.method == ExtremalIndexMethod::runs ? DATAMUNGE_STATS_EXTREMAL_RUNS : DATAMUNGE_STATS_EXTREMAL_INTERVALS,
        options.run_length, options.bootstrap, options.confidence, options.seed};
    datamunge_stats_ExtremalIndex c{};
    base::check(datamunge_stats_extremal_index(data.data(), data.size(), threshold, &o, &c));
    ExtremalIndex e;
    e.threshold = c.threshold;
    e.observations = c.observations;
    e.exceedances = c.exceedances;
    e.theta = c.theta;
    e.all_gaps_short = c.all_gaps_short;
    e.clusters = c.clusters;
    e.run_length = c.run_length;
    e.lower = c.lower;
    e.upper = c.upper;
    e.bootstrap = c.bootstrap;
    return e;
}

Declustered decluster(const std::vector<double>& data, double threshold, std::size_t run_length) {
    struct Owner {
        datamunge_stats_Declustered c{};
        ~Owner() { datamunge_stats_Declustered_free(&c); }
    } owner;
    base::check(datamunge_stats_decluster(data.data(), data.size(), threshold, run_length, &owner.c));
    const auto& c = owner.c;
    Declustered d;
    d.exceedance_index.assign(c.exceedance_index, c.exceedance_index + c.exceedance_count);
    d.cluster.assign(c.cluster, c.cluster + c.exceedance_count);
    d.cluster_maxima.assign(c.cluster_maxima, c.cluster_maxima + c.cluster_count);
    d.cluster_maximum_index.assign(c.cluster_maximum_index, c.cluster_maximum_index + c.cluster_count);
    return d;
}

} // namespace datamunge::stats
