/// @file matching.cpp
/// @brief C++ adapters for native propensity matching and matched effects.
#include <datamunge/causal/matching.hpp>
#include <datamunge/causal/matching.h>

#include "balance_impl.hpp"

namespace datamunge::causal {

/// @brief Conversion helpers local to the C++ matching adapters.
namespace {
/// @brief Copies matching controls to their native equivalents.
/// @param opt C++ matching settings.
/// @return Native matching settings.
datamunge_causal_PropensityMatchOptions options_value(const PropensityMatchOptions& opt) {
    return {opt.ratio, opt.replace, opt.caliper.has_value(), opt.caliper.value_or(0), opt.logit_distance,
            static_cast<datamunge_causal_MatchOrder>(opt.order)};
}

/// @brief Copies native matching output to the existing C++ vectors.
/// @param c Owned native result; remains valid while the copy runs.
/// @return Independent C++ match.
PropensityMatch match_value(const datamunge_causal_PropensityMatch& c) {
    PropensityMatch result;
    result.propensity.assign(c.propensity, c.propensity + c.size);
    result.weights.assign(c.weights, c.weights + c.size);
    result.subclass.assign(c.subclass, c.subclass + c.size);
    result.matches.resize(c.size);
    for (std::size_t i = 0; i < c.size; ++i)
        result.matches[i].assign(c.controls + c.offsets[i], c.controls + c.offsets[i+1]);
    result.matched_treated = c.matched_treated;
    result.matched_controls = c.matched_controls;
    result.caliper_width = c.caliper_width;
    result.before = detail::balance_value(c.before);
    result.after = detail::balance_value(c.after);
    return result;
}
} // namespace

std::vector<double> propensity_scores(const std::vector<int>& treatment, const linalg::DenseMatrix<double>& covariates) {
    std::vector<double> result(treatment.size());
    base::check(datamunge_causal_propensity_scores(base::cview(treatment), detail::covariate_view(covariates),
                                                   base::view(result)));
    return result;
}

CovariateBalance covariate_balance(const std::vector<int>& treatment, const linalg::DenseMatrix<double>& covariates,
                                   const std::vector<double>& weights, const std::vector<double>& reference_sd) {
    datamunge_causal_CovariateBalance result{};
    const base::Handle<datamunge_causal_CovariateBalance, datamunge_causal_CovariateBalance_clear> owner(&result);
    base::check(datamunge_causal_covariate_balance(base::cview(treatment), detail::covariate_view(covariates),
                                                   base::cview(weights), base::cview(reference_sd), &result));
    return detail::balance_value(result);
}

PropensityMatch match_on_propensity(const std::vector<int>& treatment, const std::vector<double>& propensity,
                                    const linalg::DenseMatrix<double>& covariates, const PropensityMatchOptions& options) {
    const auto native = options_value(options);
    datamunge_causal_PropensityMatch result{};
    const base::Handle<datamunge_causal_PropensityMatch, datamunge_causal_PropensityMatch_clear> owner(&result);
    base::check(datamunge_causal_match_on_propensity(base::cview(treatment), base::cview(propensity),
                                                     detail::covariate_view(covariates), &native, &result));
    return match_value(result);
}

PropensityMatch propensity_score_match(const std::vector<int>& treatment, const linalg::DenseMatrix<double>& covariates,
                                       const PropensityMatchOptions& options) {
    const auto native = options_value(options);
    datamunge_causal_PropensityMatch result{};
    const base::Handle<datamunge_causal_PropensityMatch, datamunge_causal_PropensityMatch_clear> owner(&result);
    base::check(datamunge_causal_propensity_score_match(base::cview(treatment), detail::covariate_view(covariates),
                                                        &native, &result));
    return match_value(result);
}

MatchedEffect matched_effect(const std::vector<double>& outcome, const std::vector<int>& treatment,
                             const PropensityMatch& match, double confidence) {
    datamunge_causal_MatchedEffect result{};
    base::check(datamunge_causal_matched_effect(base::cview(outcome), base::cview(treatment),
        base::cview(match.weights), datamunge_cvec_sz_of(match.subclass.data(), match.subclass.size()),
        confidence, &result));
    return detail::contrast_value(result);
}

} // namespace datamunge::causal
