/// @file panel_fixed_effects.cpp
/// @brief Matrix-free absorption and clustered inference for additive panel models (C++ wrappers over
///        datamunge/stats/panel_fixed_effects.h).

#include <datamunge/stats/panel_fixed_effects.hpp>
#include <datamunge/stats/panel_fixed_effects.h>

#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::stats {

PanelContrastResult PanelFixedEffectsFit::test_contrast(const std::vector<double>& weights, double null_value) const {
    datamunge_stats_PanelContrastResult r{};
    base::check(datamunge_stats_PanelFixedEffectsFit_test_contrast(
        coefficients.data(), coefficients.size(), covariance.data().data(), covariance.rows(), covariance.cols(),
        cluster_df, weights.data(), weights.size(), null_value, &r));
    return {r.estimate, r.standard_error, r.t_statistic, r.df, r.p_value};
}

PanelFixedEffectsFit fit_two_way_fixed_effects(const linalg::DenseMatrix<double>& predictors,
    const std::vector<double>& response, const std::vector<std::int64_t>& unit, const std::vector<std::int64_t>& time,
    const PanelFixedEffectsOptions& options) {
    const auto n = predictors.rows();
    if (response.size() != n || unit.size() != n || time.size() != n)
        throw std::invalid_argument("panel fixed effects: invalid data or solver controls");
    datamunge_stats_PanelFixedEffectsOptions o{};
    o.clustering               = static_cast<datamunge_stats_PanelClustering>(options.clustering);
    o.finite_sample_adjustment = options.finite_sample_adjustment ? 1 : 0;
    o.tolerance                = options.tolerance;
    o.max_iterations           = options.max_iterations;

    /// @brief Owns the C fit.
    struct Owner {
        datamunge_stats_PanelFixedEffectsFit f{}; ///< The fit.
        ~Owner() { datamunge_stats_PanelFixedEffectsFit_free(&f); }
    } owner;
    base::check(datamunge_stats_fit_two_way_fixed_effects(predictors.data().data(), n, predictors.cols(),
                                                          response.data(), unit.data(), time.data(), o, &owner.f));
    const auto& f = owner.f;
    const auto  p = f.slopes;
    PanelFixedEffectsFit result;
    result.coefficients.assign(f.coefficients, f.coefficients + p);
    result.covariance = linalg::DenseMatrix<double>(p, p);
    for (std::size_t i = 0; i < p; ++i)
        for (std::size_t j = 0; j < p; ++j) result.covariance(i, j) = f.covariance[i * p + j];
    result.fitted.assign(f.fitted, f.fitted + f.observations);
    result.residuals.assign(f.residuals, f.residuals + f.observations);
    result.unit_levels.assign(f.unit_levels, f.unit_levels + f.nunits);
    result.time_levels.assign(f.time_levels, f.time_levels + f.nperiods);
    result.unit_effects.assign(f.unit_effects, f.unit_effects + f.nunits);
    result.time_effects.assign(f.time_effects, f.time_effects + f.nperiods);
    result.connected_components = f.connected_components;
    result.fixed_effect_rank    = f.fixed_effect_rank;
    result.residual_df          = f.residual_df;
    result.cluster_df           = f.cluster_df;
    return result;
}

} // namespace datamunge::stats
