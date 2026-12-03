/// @file changepoint.cpp
/// @brief PELT changepoints and the CROPS penalty path (wrappers over the C API in changepoint.h).

#include <datamunge/stats/changepoint.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/changepoint.h>

namespace datamunge::stats {

namespace {
datamunge_stats_PeltOptions to_c(const PeltOptions& o) {
    return {static_cast<datamunge_stats_ChangeCost>(o.cost), static_cast<datamunge_stats_ChangePenalty>(o.penalty),
            o.penalty_value, o.min_segment_length, o.noise_variance, o.known_mean.has_value() ? 1 : 0,
            o.known_mean.value_or(0.0)};
}
} // namespace

ChangepointResult pelt_changepoints(const std::vector<double>& x, const PeltOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_ChangepointResult c{};
    base::check(datamunge_stats_pelt_changepoints(x.data(), x.size(), &o, &c));
    ChangepointResult r;
    r.changepoints.assign(c.changepoints, c.changepoints + c.changepoint_count);
    r.means.assign(c.means, c.means + c.changepoint_count + 1);
    r.variances.assign(c.variances, c.variances + c.changepoint_count + 1);
    r.penalty = c.penalty;
    r.cost = c.cost;
    datamunge_stats_ChangepointResult_free(&c);
    return r;
}

std::vector<ChangepointPathStep> changepoint_penalty_path(const std::vector<double>& x, const PeltOptions& options,
                                                          double min_penalty, double max_penalty) {
    const auto o = to_c(options);
    datamunge_stats_ChangepointPathStep* steps = nullptr;
    std::size_t count = 0;
    base::check(datamunge_stats_changepoint_penalty_path(x.data(), x.size(), &o, min_penalty, max_penalty, &steps,
                                                         &count));
    std::vector<ChangepointPathStep> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& s = steps[i];
        out.push_back({s.penalty_low, s.penalty_high, s.changes, s.cost,
                       std::vector<std::size_t>(s.changepoints, s.changepoints + s.changes)});
    }
    datamunge_stats_changepoint_path_free(steps, count);
    return out;
}

} // namespace datamunge::stats
