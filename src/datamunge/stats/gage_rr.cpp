/// @file gage_rr.cpp
/// @brief Gage R&R (wrapper over the C API in gage_rr.h).
#include <datamunge/stats/gage_rr.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/gage_rr.h>

namespace datamunge::stats {

GageStudy gage_rr(const std::vector<double>& values, std::size_t parts, std::size_t operators,
                  std::size_t replicates, const GageOptions& options) {
    const datamunge_stats_GageOptions o{options.tolerance, options.study_multiplier, options.pool_interaction_above};
    datamunge_stats_GageStudy c{};
    base::check(datamunge_stats_gage_rr(values.data(), values.size(), parts, operators, replicates, &o, &c));
    GageStudy g;
    g.parts = c.parts, g.operators = c.operators, g.replicates = c.replicates;
    g.interaction_pooled = c.interaction_pooled != 0;
    for (std::size_t i = 0; i < c.anova_count; ++i) {
        const auto& a = c.anova[i];
        g.anova.push_back({a.source, a.df, a.sum_of_squares, a.mean_square, a.f, a.p_value});
    }
    for (const auto& k : c.components) {
        GageComponent comp;
        comp.source = k.source;
        comp.variance = k.variance;
        comp.percent_contribution = k.percent_contribution;
        comp.sd = k.sd;
        comp.study_variation = k.study_variation;
        comp.percent_study_variation = k.percent_study_variation;
        comp.percent_tolerance = k.percent_tolerance;
        g.components.push_back(comp);
    }
    g.distinct_categories = c.distinct_categories;
    return g;
}

} // namespace datamunge::stats
