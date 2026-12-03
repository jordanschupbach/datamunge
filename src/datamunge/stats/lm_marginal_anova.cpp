/// @file lm_marginal_anova.cpp
/// @brief Marginal term tests with the full linear model's error estimate (C++ wrapper over
///        datamunge/stats/lm_marginal_anova.h).

#include <datamunge/stats/lm.hpp>
#include <datamunge/stats/lm_marginal_anova.h>

#include <datamunge/base/bridge.hpp>

#include <map>
#include <stdexcept>

namespace datamunge::stats {

std::vector<AnovaRow> LM::marginal_anova(MarginalAnovaType type) const {
    if (type != MarginalAnovaType::II && type != MarginalAnovaType::III)
        throw std::invalid_argument("LM::marginal_anova: unknown ANOVA type");
    const auto& terms = design_.term_groups;
    if (terms.empty())
        return {};

    // Factor names become ids in string order, so containment tests compare the same way.
    std::map<std::string, std::size_t> ids;
    for (const auto& term : terms)
        for (const auto& factor : term.factors) ids.emplace(factor, 0);
    std::size_t next = 0;
    for (auto& [name, id] : ids) id = next++;
    std::vector<std::vector<std::size_t>> factors(terms.size());
    std::vector<datamunge_stats_LmTermGroup> groups(terms.size());
    for (std::size_t t = 0; t < terms.size(); ++t) {
        for (const auto& factor : terms[t].factors) factors[t].push_back(ids.at(factor));
        groups[t] = {terms[t].column_indices.data(), terms[t].column_indices.size(), factors[t].data(),
                     factors[t].size()};
    }
    std::vector<datamunge_stats_AnovaRow> rows(terms.size() + 1);
    base::check(datamunge_stats_lm_marginal_anova(
        coefficients_.data(), coefficients_.size(), covariance_.data().data(), xtx_inverse_.data().data(), sigma2_,
        degrees_of_freedom_, rss(), design_.has_intercept ? 1 : 0, groups.data(), groups.size(),
        static_cast<datamunge_stats_MarginalAnovaType>(type), rows.data()));
    std::vector<AnovaRow> result;
    result.reserve(rows.size());
    for (std::size_t t = 0; t < rows.size(); ++t)
        result.push_back({t < terms.size() ? terms[t].label : std::string("Residuals"), rows[t].degrees_of_freedom,
                          rows[t].sum_sq, rows[t].mean_sq, rows[t].f_value, rows[t].p_value});
    return result;
}

} // namespace datamunge::stats
