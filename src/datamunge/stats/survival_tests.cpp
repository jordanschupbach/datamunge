/// @file survival_tests.cpp
/// @brief C++ wrapper over the C API in survival_tests.h.

#include <datamunge/stats/survival_tests.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survival_tests.h>

#include <algorithm>

namespace datamunge::stats {

static_assert(sizeof(SurvivalObservation) == sizeof(datamunge_stats_SurvivalObservation));

SurvivalGroupTest survival_group_test(const std::vector<SurvivalObservation>& observations, const std::vector<int>& groups,
                                      const SurvivalGroupTestOptions& options) {
    datamunge_stats_SurvivalGroupTestOptions o{options.rho, options.gamma, options.strata.data(), options.strata.size()};
    datamunge_stats_SurvivalGroupTest c{};
    base::check(datamunge_stats_survival_group_test(
        reinterpret_cast<const datamunge_stats_SurvivalObservation*>(observations.data()), observations.size(),
        groups.data(), groups.size(), &o, &c));
    struct Release {
        datamunge_stats_SurvivalGroupTest* p;
        ~Release() { datamunge_stats_SurvivalGroupTest_clear(p); }
    } release{&c};
    const std::size_t g = c.n_groups;
    SurvivalGroupTest r;
    r.groups.assign(c.groups, c.groups + g);
    r.observed.assign(c.observed, c.observed + g);
    r.expected.assign(c.expected, c.expected + g);
    r.variance = linalg::DenseMatrix<double>(g, g);
    std::copy(c.variance, c.variance + g * g, r.variance.data().begin());
    r.chi_square = c.chi_square;
    r.degrees_of_freedom = c.degrees_of_freedom;
    r.p_value = c.p_value;
    return r;
}

} // namespace datamunge::stats
