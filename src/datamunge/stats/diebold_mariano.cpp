/// @file diebold_mariano.cpp
/// @brief Diebold–Mariano test (wrappers over the C API in diebold_mariano.h).

#include <datamunge/stats/diebold_mariano.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/diebold_mariano.h>

namespace datamunge::stats {

namespace {

datamunge_stats_DieboldMarianoOptions to_c(const DieboldMarianoOptions& o) {
    return {o.horizon, o.power, static_cast<datamunge_stats_Alternative>(o.alternative),
            static_cast<datamunge_stats_DmVariance>(o.variance)};
}

DieboldMarianoTest from_c(const datamunge_stats_DieboldMarianoTest& c) {
    DieboldMarianoTest r;
    r.statistic = c.statistic;
    r.p_value = c.p_value;
    r.mean_differential = c.mean_differential;
    r.variance = c.variance;
    r.correction = c.correction;
    r.horizon_used = c.horizon_used;
    r.observations = c.observations;
    return r;
}

} // namespace

DieboldMarianoTest diebold_mariano_test_differentials(const std::vector<double>& d, const DieboldMarianoOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_DieboldMarianoTest out{};
    base::check(datamunge_stats_diebold_mariano_test_differentials(d.data(), d.size(), &o, &out));
    return from_c(out);
}

DieboldMarianoTest diebold_mariano_test(const std::vector<double>& e1, const std::vector<double>& e2,
                                        const DieboldMarianoOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_DieboldMarianoTest out{};
    base::check(datamunge_stats_diebold_mariano_test(e1.data(), e1.size(), e2.data(), e2.size(), &o, &out));
    return from_c(out);
}

} // namespace datamunge::stats
