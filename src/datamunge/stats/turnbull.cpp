/// @file turnbull.cpp
/// @brief C++ wrappers over the C Turnbull estimator (stats/turnbull.h).

#include <datamunge/stats/turnbull.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/turnbull.h>

namespace datamunge::stats {

double TurnbullEstimate::survival(double time) const {
    std::vector<datamunge_stats_TurnbullInterval> c(intervals.size());
    for (std::size_t k = 0; k < intervals.size(); ++k)
        c[k] = {intervals[k].lower, intervals[k].upper, intervals[k].lower_closed ? 1 : 0, intervals[k].mass};
    return datamunge_stats_turnbull_survival(c.data(), c.size(), time);
}

TurnbullEstimate turnbull(const std::vector<CensoredTime>& times, const TurnbullOptions& options) {
    std::vector<datamunge_stats_CensoredTime> c(times.size());
    for (std::size_t i = 0; i < times.size(); ++i) c[i] = {times[i].lower, times[i].upper};
    const datamunge_stats_TurnbullOptions o{options.tolerance, options.max_iterations};
    datamunge_stats_TurnbullEstimate r{};
    base::check(datamunge_stats_turnbull(c.data(), c.size(), &o, &r));
    TurnbullEstimate e;
    try {
        e.intervals.reserve(r.n_intervals);
        for (std::size_t j = 0; j < r.n_intervals; ++j)
            e.intervals.push_back({r.intervals[j].lower, r.intervals[j].upper, r.intervals[j].lower_closed != 0,
                                   r.intervals[j].mass});
    } catch (...) {
        datamunge_stats_TurnbullEstimate_clear(&r);
        throw;
    }
    e.candidate_intervals = r.candidate_intervals;
    e.log_likelihood      = r.log_likelihood;
    e.kkt_violation       = r.kkt_violation;
    e.iterations          = r.iterations;
    e.converged           = r.converged != 0;
    datamunge_stats_TurnbullEstimate_clear(&r);
    return e;
}

} // namespace datamunge::stats
