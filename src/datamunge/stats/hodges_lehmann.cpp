/// @file hodges_lehmann.cpp
/// @brief Hodges–Lehmann estimates (wrappers over the C API in hodges_lehmann.h).

#include <datamunge/stats/hodges_lehmann.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/hodges_lehmann.h>

namespace datamunge::stats {

namespace {

datamunge_stats_HodgesLehmannOptions to_c(const HodgesLehmannOptions& o) {
    return {o.conf_level, static_cast<datamunge_stats_Alternative>(o.alternative),
            static_cast<datamunge_stats_HodgesLehmannInterval>(o.method)};
}

HodgesLehmannResult from_c(const datamunge_stats_HodgesLehmannResult& c) {
    HodgesLehmannResult r;
    r.estimate = c.estimate;
    r.conf_int_lower = c.conf_int_lower;
    r.conf_int_upper = c.conf_int_upper;
    r.achieved_conf_level = c.achieved_conf_level;
    r.pair_count = c.pair_count;
    r.lower_rank = c.lower_rank;
    r.upper_rank = c.upper_rank;
    r.exact = c.exact != 0;
    return r;
}

} // namespace

HodgesLehmannResult hodges_lehmann_location(const std::vector<double>& x, const HodgesLehmannOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_HodgesLehmannResult c{};
    base::check(datamunge_stats_hodges_lehmann_location(x.data(), x.size(), &o, &c));
    return from_c(c);
}

HodgesLehmannResult hodges_lehmann_shift(const std::vector<double>& x, const std::vector<double>& y,
                                         const HodgesLehmannOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_HodgesLehmannResult c{};
    base::check(datamunge_stats_hodges_lehmann_shift(x.data(), x.size(), y.data(), y.size(), &o, &c));
    return from_c(c);
}

} // namespace datamunge::stats
