/// @file dunnett.cpp
/// @brief C++ wrapper over the C Dunnett test (dunnett.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/dunnett.h>
#include <datamunge/stats/dunnett.hpp>

namespace datamunge::stats {

DunnettResult dunnett_test(const std::vector<std::vector<double>>& groups, const DunnettOptions& options) {
    std::vector<const double*> pointers(groups.size());
    std::vector<std::size_t>   sizes(groups.size());
    for (std::size_t g = 0; g < groups.size(); ++g) {
        pointers[g] = groups[g].data();
        sizes[g]    = groups[g].size();
    }
    datamunge_stats_DunnettOptions o{};
    o.control                = options.control;
    o.alternative            = static_cast<datamunge_stats_Alternative>(options.alternative);
    o.conf_level             = options.conf_level;
    o.integration.abs_tol    = options.integration.abs_tol;
    o.integration.max_points = options.integration.max_points;
    o.integration.shifts     = options.integration.shifts;
    o.integration.seed       = options.integration.seed;
    std::vector<datamunge_stats_DunnettComparison> c(groups.size() > 1 ? groups.size() - 1 : 0);
    datamunge_stats_DunnettResult r{};
    base::check(datamunge_stats_dunnett_test(pointers.data(), sizes.data(), groups.size(), &o, c.data(), &r));
    DunnettResult result;
    result.comparisons.reserve(c.size());
    for (const auto& x : c)
        result.comparisons.push_back(
            {x.treatment, x.estimate, x.std_error, x.statistic, x.p_value, x.conf_low, x.conf_high});
    result.critical_value    = r.critical_value;
    result.df                = r.df;
    result.pooled_sd         = r.pooled_sd;
    result.integration_error = r.integration_error;
    return result;
}

} // namespace datamunge::stats
