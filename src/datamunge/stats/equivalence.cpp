/// @file equivalence.cpp
/// @brief TOST and noninferiority tests (wrappers over the C API in equivalence.h).

#include <datamunge/stats/equivalence.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/equivalence.h>

namespace datamunge::stats {

namespace {

datamunge_stats_TostOptions to_c(const TostOptions& o) {
    return {o.lower_margin, o.upper_margin, o.alpha, o.equal_variance ? 1 : 0};
}

TostResult from_c(const datamunge_stats_TostResult& c) {
    TostResult r;
    r.estimate = c.estimate;
    r.std_error = c.std_error;
    r.df = c.df;
    r.t_lower = c.t_lower;
    r.t_upper = c.t_upper;
    r.p_lower = c.p_lower;
    r.p_upper = c.p_upper;
    r.p_value = c.p_value;
    r.conf_low = c.conf_low;
    r.conf_high = c.conf_high;
    r.equivalent = c.equivalent != 0;
    return r;
}

} // namespace

TostResult tost_mean(const std::vector<double>& x, const TostOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_TostResult out{};
    base::check(datamunge_stats_tost_mean(x.data(), x.size(), &o, &out));
    return from_c(out);
}

TostResult tost_mean_difference(const std::vector<double>& x, const std::vector<double>& y,
                                const TostOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_TostResult out{};
    base::check(datamunge_stats_tost_mean_difference(x.data(), x.size(), y.data(), y.size(), &o, &out));
    return from_c(out);
}

RiskDifferenceTest noninferiority_risk_difference(std::size_t successes1, std::size_t n1, std::size_t successes2,
                                                  std::size_t n2, double margin, double alpha,
                                                  RiskDifferenceMethod method) {
    datamunge_stats_RiskDifferenceTest c{};
    base::check(datamunge_stats_noninferiority_risk_difference(
        successes1, n1, successes2, n2, margin, alpha, static_cast<datamunge_stats_RiskDifferenceMethod>(method), &c));
    RiskDifferenceTest r;
    r.estimate = c.estimate;
    r.statistic = c.statistic;
    r.p_value = c.p_value;
    r.restricted_p1 = c.restricted_p1;
    r.restricted_p2 = c.restricted_p2;
    r.conf_low = c.conf_low;
    r.conf_high = c.conf_high;
    r.noninferior = c.noninferior != 0;
    return r;
}

} // namespace datamunge::stats
