/// @file survey_tables.cpp
/// @brief Design-based two-way table tests (wrapper over the C API in survey_tables.h).

#include <datamunge/stats/survey_tables.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survey_tables.h>

namespace datamunge::stats {

namespace {

/// @brief Converts one C test.
SurveyTableTest convert(const datamunge_stats_SurveyTableTest& t) { return {t.statistic, t.df1, t.df2, t.p_value}; }

} // namespace

SurveyTableTests survey_table_test(const SurveyDesign& design, const std::vector<std::size_t>& rows,
                                   const std::vector<std::size_t>& cols) {
    const datamunge_stats_SurveyDesign d{design.weights.data(),         design.weights.size(),
                                         design.strata.data(),          design.strata.size(),
                                         design.clusters.data(),        design.clusters.size(),
                                         design.population_psus.data(), design.population_psus.size(),
                                         static_cast<datamunge_stats_LonelyPsu>(design.lonely_psu),
                                         design.confidence};
    datamunge_stats_SurveyTableTests c{};
    base::check(datamunge_stats_survey_table_test(&d, rows.data(), rows.size(), cols.data(), cols.size(), &c));
    SurveyTableTests out;
    out.rows = c.rows;
    out.cols = c.cols;
    out.proportions.assign(c.proportions, c.proportions + c.rows * c.cols);
    out.pearson = c.pearson;
    out.naive_p_value = c.naive_p_value;
    out.design_effects.assign(c.design_effects, c.design_effects + c.design_effect_count);
    out.design_df = c.design_df;
    out.first_order = convert(c.first_order);
    out.second_order = convert(c.second_order);
    out.wald = convert(c.wald);
    out.adjusted_wald = convert(c.adjusted_wald);
    datamunge_stats_SurveyTableTests_clear(&c);
    return out;
}

} // namespace datamunge::stats
