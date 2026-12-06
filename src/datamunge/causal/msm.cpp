/// @file msm.cpp
/// @brief C++ adapters for longitudinal weights and marginal structural models.
#include <datamunge/causal/msm.hpp>
#include <datamunge/causal/msm.h>

#include "balance_impl.hpp"

namespace datamunge::causal {

LongitudinalWeights longitudinal_weights(const std::vector<std::size_t>& id, const LongitudinalWeightModel& model,
                                         const LongitudinalWeightOptions& options) {
    const datamunge_causal_LongitudinalWeightModel native_model{
        base::cview(model.event), detail::covariate_view(model.numerator), detail::covariate_view(model.denominator)};
    const datamunge_causal_LongitudinalWeightOptions native_options{
        static_cast<datamunge_causal_WeightRiskSet>(options.risk_set), options.stabilized, options.truncation};
    datamunge_causal_LongitudinalWeights fit{};
    const base::Handle<datamunge_causal_LongitudinalWeights, datamunge_causal_LongitudinalWeights_clear> owner(&fit);
    base::check(datamunge_causal_longitudinal_weights(datamunge_cvec_sz_of(id.data(), id.size()), native_model,
                                                     &native_options, &fit));
    const auto n = fit.size;
    LongitudinalWeights out;
    out.weights.assign(fit.weights, fit.weights + n);
    out.truncated.assign(fit.truncated, fit.truncated + n);
    out.numerator_probability.assign(fit.numerator_probability, fit.numerator_probability + n);
    out.denominator_probability.assign(fit.denominator_probability, fit.denominator_probability + n);
    out.at_risk.assign(fit.at_risk, fit.at_risk + n);
    if (fit.numerator_count)
        out.numerator_coefficients.assign(fit.numerator_coefficients, fit.numerator_coefficients + fit.numerator_count);
    out.denominator_coefficients.assign(fit.denominator_coefficients,
                                        fit.denominator_coefficients + fit.denominator_count);
    out.mean = fit.mean;
    out.min = fit.min;
    out.max = fit.max;
    return out;
}

MsmFit fit_marginal_structural_model(const std::vector<double>& outcome, const linalg::DenseMatrix<double>& design,
                                     const std::vector<double>& weights, const std::vector<std::size_t>& id,
                                     MsmFamily family, double confidence) {
    datamunge_causal_MsmFit fit{};
    const base::Handle<datamunge_causal_MsmFit, datamunge_causal_MsmFit_clear> owner(&fit);
    base::check(datamunge_causal_fit_marginal_structural_model(base::cview(outcome), detail::covariate_view(design),
        base::cview(weights), datamunge_cvec_sz_of(id.data(), id.size()), static_cast<datamunge_causal_MsmFamily>(family),
        confidence, &fit));
    const auto p = fit.size;
    return {{fit.coefficients, fit.coefficients + p}, {fit.standard_errors, fit.standard_errors + p},
        {fit.covariance, fit.covariance + p * p}, {fit.z_values, fit.z_values + p}, {fit.p_values, fit.p_values + p},
        {fit.lower, fit.lower + p}, {fit.upper, fit.upper + p}, fit.clusters, fit.iterations, fit.converged != 0};
}

} // namespace datamunge::causal
