/// @file aipw.cpp
/// @brief C++ value and callback adapters for the native doubly robust estimators.
#include <datamunge/causal/aipw.hpp>
#include <datamunge/causal/aipw.h>

#include "balance_impl.hpp"

#include <algorithm>

namespace datamunge::causal {

/// @brief Callback conversions used by the C++ estimator adapters.
namespace {

/// @brief Owns the per-estimation copies of the user-supplied learners.
struct Learners {
    PropensityLearner propensity; ///< Optional treatment learner.
    OutcomeLearner outcome;       ///< Optional arm-specific outcome learner.
};

/// @brief Copies the contiguous callback design to the C++ learner matrix.
/// @param view Borrowed contiguous design supplied by native cross-fitting.
/// @return C++ matrix retaining row and column order.
linalg::DenseMatrix<double> matrix_value(datamunge_cmat_f64 view) {
    if (!view.cols) return {view.rows, 0};
    return {view.rows, view.cols, {view.data, view.data + view.rows * view.cols}};
}

/// @brief Checks a C++ prediction vector's length before filling the native view.
/// @param prediction Predictions returned by the C++ learner.
/// @param out Borrowed contiguous native prediction slots.
void copy_predictions(const std::vector<double>& prediction, datamunge_vec_f64 out) {
    if (prediction.size() != out.size)
        throw std::runtime_error("cross_fitted_aipw: a learner returned the wrong number of predictions or non-finite values");
    std::copy(prediction.begin(), prediction.end(), out.data);
}

/// @brief Calls the C++ propensity learner without unwinding through C.
/// @param train Training covariates.
/// @param treatment Training treatment column.
/// @param test Held-out covariates.
/// @param out Prediction storage.
/// @param context Borrowed Learners.
/// @return DATAMUNGE_OK or the status of a captured C++ exception.
datamunge_status predict_propensity(datamunge_cmat_f64 train, datamunge_cvec_i32 treatment,
                                   datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) noexcept {
    return base::guard([&] {
        const auto& learner = static_cast<const Learners*>(context)->propensity;
        copy_predictions(learner(matrix_value(train), {treatment.data, treatment.data + treatment.size},
                                 matrix_value(test)), out);
    });
}

/// @brief Calls the C++ outcome learner without unwinding through C.
/// @param train Training covariates in one arm.
/// @param outcome Training outcomes.
/// @param test Held-out covariates.
/// @param out Prediction storage.
/// @param context Borrowed Learners.
/// @return DATAMUNGE_OK or the status of a captured C++ exception.
datamunge_status predict_outcome(datamunge_cmat_f64 train, datamunge_cvec_f64 outcome,
                                datamunge_cmat_f64 test, datamunge_vec_f64 out, void* context) noexcept {
    return base::guard([&] {
        const auto& learner = static_cast<const Learners*>(context)->outcome;
        copy_predictions(learner(matrix_value(train), {outcome.data, outcome.data + outcome.size},
                                 matrix_value(test)), out);
    });
}

/// @brief Borrows fold labels and attaches the available learner callbacks.
/// @param folds Requested number of folds.
/// @param ids Optional explicit labels.
/// @param seed Stratified assignment seed.
/// @param learners Learner copies valid for the native call.
/// @return Native nuisance options.
datamunge_causal_NuisanceOptions nuisance_options(std::size_t folds, const std::vector<std::size_t>& ids,
                                                std::uint64_t seed, Learners& learners) {
    return {folds, datamunge_cvec_sz_of(ids.data(), ids.size()), seed,
            learners.propensity ? predict_propensity : nullptr, &learners,
            learners.outcome ? predict_outcome : nullptr, &learners};
}

} // namespace

std::vector<double> logistic_propensity_learner(const linalg::DenseMatrix<double>& train_x,
                                                const std::vector<int>& train_treatment,
                                                const linalg::DenseMatrix<double>& test_x) {
    std::vector<double> prediction(test_x.rows());
    base::check(datamunge_causal_logistic_propensity_learner(detail::covariate_view(train_x), base::cview(train_treatment),
                                                             detail::covariate_view(test_x), base::view(prediction)));
    return prediction;
}

std::vector<double> linear_outcome_learner(const linalg::DenseMatrix<double>& train_x,
                                           const std::vector<double>& train_outcome,
                                           const linalg::DenseMatrix<double>& test_x) {
    std::vector<double> prediction(test_x.rows());
    base::check(datamunge_causal_linear_outcome_learner(detail::covariate_view(train_x), base::cview(train_outcome),
                                                       detail::covariate_view(test_x), base::view(prediction)));
    return prediction;
}

AipwResult cross_fitted_aipw(const std::vector<double>& outcome, const std::vector<int>& treatment,
                             const linalg::DenseMatrix<double>& covariates, const AipwOptions& options) {
    Learners learners{options.propensity, options.outcome};
    const datamunge_causal_AipwOptions native{nuisance_options(options.folds, options.fold_ids, options.seed, learners),
                                            options.propensity_bound, options.confidence};
    datamunge_causal_AipwResult fit{};
    const base::Handle<datamunge_causal_AipwResult, datamunge_causal_AipwResult_clear> owner(&fit);
    base::check(datamunge_causal_cross_fitted_aipw(base::cview(outcome), base::cview(treatment),
                                                 detail::covariate_view(covariates), &native, &fit));
    const auto n = fit.size;
    return {fit.ate, fit.standard_error, fit.lower, fit.upper, fit.p_value, fit.treated_mean, fit.control_mean,
            {fit.influence, fit.influence + n}, {fit.propensity, fit.propensity + n},
            {fit.control_prediction, fit.control_prediction + n}, {fit.treated_prediction, fit.treated_prediction + n},
            {fit.fold_ids, fit.fold_ids + n}, fit.clipped};
}

TmleResult targeted_mle(const std::vector<double>& outcome, const std::vector<int>& treatment,
                        const linalg::DenseMatrix<double>& covariates, const TmleOptions& options) {
    Learners learners{options.propensity, options.outcome};
    const auto [lo, hi] = options.outcome_range.value_or(std::pair{0., 0.});
    const datamunge_causal_TmleOptions native{nuisance_options(options.folds, options.fold_ids, options.seed, learners),
        options.propensity_bound, options.outcome_bound, options.outcome_range.has_value(), lo, hi, options.confidence};
    datamunge_causal_TmleResult fit{};
    const base::Handle<datamunge_causal_TmleResult, datamunge_causal_TmleResult_clear> owner(&fit);
    base::check(datamunge_causal_targeted_mle(base::cview(outcome), base::cview(treatment),
                                             detail::covariate_view(covariates), &native, &fit));
    const auto n = fit.size;
    return {fit.ate, fit.standard_error, fit.lower, fit.upper, fit.p_value, fit.treated_mean, fit.control_mean,
            fit.initial_ate, {fit.epsilon[0], fit.epsilon[1]}, fit.iterations, fit.converged != 0,
            {fit.influence, fit.influence + n}, {fit.propensity, fit.propensity + n},
            {fit.fold_ids, fit.fold_ids + n}, fit.clipped};
}

} // namespace datamunge::causal
