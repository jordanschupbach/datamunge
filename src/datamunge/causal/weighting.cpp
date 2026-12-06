/// @file weighting.cpp
/// @brief C++ adapters for native entropy balancing and weighted treatment contrasts.
#include <datamunge/causal/weighting.hpp>
#include <datamunge/causal/weighting.h>

#include "balance_impl.hpp"

namespace datamunge::causal {

EntropyBalanceResult entropy_balance(const std::vector<int>& treatment, const linalg::DenseMatrix<double>& covariates,
                                     const EntropyBalanceOptions& options) {
    const datamunge_causal_EntropyBalanceOptions native_options{
        static_cast<datamunge_causal_WeightingEstimand>(options.estimand), options.moments,
        base::cview(options.base_weights), options.tolerance, options.max_iterations};
    datamunge_causal_EntropyBalanceResult result{};
    const base::Handle<datamunge_causal_EntropyBalanceResult, datamunge_causal_EntropyBalanceResult_clear> owner(&result);
    base::check(datamunge_causal_entropy_balance(base::cview(treatment), detail::covariate_view(covariates),
                                                &native_options, &result));
    return {{result.weights, result.weights + result.size},
            {result.effective_sample_size[0], result.effective_sample_size[1]}, result.max_weight_share,
            detail::balance_value(result.before), detail::balance_value(result.after), result.iterations,
            result.converged != 0};
}

MatchedEffect weighted_effect(const std::vector<double>& outcome, const std::vector<int>& treatment,
                              const std::vector<double>& weights, double confidence) {
    datamunge_causal_MatchedEffect result{};
    base::check(datamunge_causal_weighted_contrast(base::cview(outcome), base::cview(treatment),
                                                   base::cview(weights), {}, 0, confidence, &result));
    return detail::contrast_value(result);
}

MatchedEffect weighted_effect(const std::vector<double>& outcome, const std::vector<int>& treatment,
                              const std::vector<double>& weights, const linalg::DenseMatrix<double>& covariates,
                              double confidence) {
    datamunge_causal_MatchedEffect result{};
    base::check(datamunge_causal_weighted_effect_adjusted(base::cview(outcome), base::cview(treatment),
                                                          base::cview(weights), detail::covariate_view(covariates),
                                                          confidence, &result));
    return detail::contrast_value(result);
}

} // namespace datamunge::causal
