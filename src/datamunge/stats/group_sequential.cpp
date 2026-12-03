/// @file group_sequential.cpp
/// @brief Group-sequential designs (wrappers over the C API in group_sequential.h).

#include <datamunge/stats/group_sequential.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/group_sequential.h>

namespace datamunge::stats {

namespace {

datamunge_stats_AlphaSpending to_c(const AlphaSpending& s) {
    return {static_cast<datamunge_stats_SpendingFunction>(s.function), s.alpha, s.parameter};
}

} // namespace

double alpha_spent(double t, const AlphaSpending& spending) {
    const auto s = to_c(spending);
    double out = 0;
    base::check(datamunge_stats_alpha_spent(t, &s, &out));
    return out;
}

GroupSequentialBoundary group_sequential_boundaries(const std::vector<double>& fractions,
                                                    const AlphaSpending& spending) {
    const auto s = to_c(spending);
    const std::size_t n = fractions.size();
    GroupSequentialBoundary b;
    b.z.resize(n);
    b.nominal_alpha.resize(n);
    b.cumulative_alpha.resize(n);
    base::check(datamunge_stats_group_sequential_boundaries(fractions.data(), n, &s, b.z.data(),
                                                            b.nominal_alpha.data(), b.cumulative_alpha.data()));
    b.fractions = fractions;
    return b;
}

CrossingProbabilities boundary_crossing_probabilities(const std::vector<double>& fractions,
                                                      const std::vector<double>& z, double drift) {
    const std::size_t n = fractions.size();
    CrossingProbabilities p;
    p.stage.resize(n);
    p.cumulative.resize(n);
    base::check(datamunge_stats_boundary_crossing_probabilities(fractions.data(), n, z.data(), z.size(), drift,
                                                                p.stage.data(), p.cumulative.data(), &p.total,
                                                                &p.expected_fraction));
    return p;
}

double drift_for_power(const std::vector<double>& fractions, const std::vector<double>& z, double power) {
    double out = 0;
    base::check(datamunge_stats_drift_for_power(fractions.data(), fractions.size(), z.data(), z.size(), power, &out));
    return out;
}

FutilityDesign group_sequential_futility(const std::vector<double>& fractions, const AlphaSpending& alpha_spending,
                                         const AlphaSpending& beta_spending) {
    const auto a = to_c(alpha_spending), b = to_c(beta_spending);
    const std::size_t n = fractions.size();
    FutilityDesign d;
    d.efficacy.resize(n);
    d.futility.resize(n);
    d.cumulative_alpha.resize(n);
    d.cumulative_beta.resize(n);
    datamunge_stats_FutilityDesign c{};
    base::check(datamunge_stats_group_sequential_futility(fractions.data(), n, &a, &b, d.efficacy.data(),
                                                          d.futility.data(), d.cumulative_alpha.data(),
                                                          d.cumulative_beta.data(), &c));
    d.fractions = fractions;
    d.alpha_spending = alpha_spending;
    d.beta_spending = beta_spending;
    d.drift = c.drift;
    d.fixed_drift = c.fixed_drift;
    d.inflation = c.inflation;
    return d;
}

} // namespace datamunge::stats
