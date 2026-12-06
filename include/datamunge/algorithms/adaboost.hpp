#pragma once

/// \file adaboost.hpp
/// \brief AdaBoost.M1 -- adaptive boosting of decision stumps into a strong
///        binary classifier (Freund & Schapire 1997).
///
/// *Boosting* builds a strong classifier as a weighted vote of many *weak*
/// classifiers, each only required to do slightly better than chance. AdaBoost
/// trains the weak learners sequentially on a *reweighted* view of the data: after
/// each round the examples the current ensemble gets wrong are up-weighted, so the
/// next weak learner is forced to concentrate on the hard cases. The weak learners
/// here are *decision stumps* -- one-level decision trees that threshold a single
/// feature.
///
/// With weak-learner error \f$\varepsilon_t<\tfrac12\f$ at round \f$t\f$, its vote is
/// \f$\alpha_t=\tfrac12\ln\frac{1-\varepsilon_t}{\varepsilon_t}>0\f$, and example
/// weights update as \f$D_i \leftarrow D_i\,e^{-\alpha_t y_i h_t(x_i)}\f$ (then
/// renormalized): correctly classified points shrink, misclassified points grow.
/// The final rule is the sign of the weighted vote,
/// \f$H(x)=\operatorname{sign}\!\big(\sum_t \alpha_t h_t(x)\big)\f$. A central result
/// is that the training error falls at least as fast as
/// \f$\prod_t 2\sqrt{\varepsilon_t(1-\varepsilon_t)}\f$ -- exponentially while each
/// learner beats chance -- and that boosting keeps improving *test* margins even
/// after training error hits zero.

#include <datamunge/algorithms/adaboost.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::algorithms {

/// A decision stump: threshold one feature, predict \f$\pm 1\f$, with an ensemble weight.
struct DecisionStump {
    std::size_t feature   = 0;    ///< Feature index tested.
    double      threshold = 0.0;  ///< Split point.
    int         polarity  = 1;    ///< Predict \c polarity if \f$x_{\text{feature}}\le\text{threshold}\f$, else \f$-\text{polarity}\f$.
    double      alpha     = 0.0;  ///< Vote weight \f$\alpha_t\f$ in the ensemble.

    /// Raw \f$\pm 1\f$ prediction of this stump (ignoring \c alpha).
    int classify(const std::vector<double>& x) const {
        return (x[feature] <= threshold) ? polarity : -polarity;
    }
};

/// A trained AdaBoost ensemble.
struct AdaBoostModel {
    std::vector<DecisionStump> stumps;          ///< Weak learners in training order, each carrying \c alpha.
    std::vector<double>        training_error;  ///< Ensemble 0/1 training error after each round.
    std::vector<double>        weak_error;      ///< Weighted error \f$\varepsilon_t\f$ of each weak learner.
};

/// @brief Implementation helpers for adaboost_train().
namespace detail {

/// @brief Row-major copy of @p X (first row's width); throws on shorter rows.
inline std::vector<double> flatten_features(const std::vector<std::vector<double>>& X, std::size_t& dim) {
    dim = X.empty() ? 0 : X.front().size();
    std::vector<double> flat;
    flat.reserve(X.size() * dim);
    for (const auto& row : X) {
        if (row.size() < dim) throw std::invalid_argument("adaboost: ragged feature rows");
        flat.insert(flat.end(), row.begin(), row.begin() + static_cast<std::ptrdiff_t>(dim));
    }
    return flat;
}

/// @brief C stump list of @p model.
inline std::vector<datamunge_algorithms_DecisionStump> c_stumps(const AdaBoostModel& model) {
    std::vector<datamunge_algorithms_DecisionStump> out;
    out.reserve(model.stumps.size());
    for (const auto& st : model.stumps) out.push_back({st.feature, st.threshold, st.polarity, st.alpha});
    return out;
}

/// @brief Fits the minimum-error stump for the current training weights.
///
/// Sorts each feature and sweeps its thresholds in O(n log n) time.
/// Ties favor the first feature, then the first threshold, then polarity +1.
/// @param X Feature rows without NaN.
/// @param y One label per row.
/// @param w One example weight per row.
/// @param best_error Receives the weighted error.
/// @return The chosen stump with zero vote weight.
/// @throws std::invalid_argument For a row shorter than the first or a NaN predictor.
inline DecisionStump train_stump(const std::vector<std::vector<double>>& X, const std::vector<int>& y,
                                 const std::vector<double>& w, double& best_error) {
    std::size_t dim  = 0;
    const auto  flat = flatten_features(X, dim);
    datamunge_algorithms_DecisionStump c{};
    base::check(datamunge_algorithms_adaboost_train_stump(flat.data(), X.size(), dim, y.data(), w.data(), &c,
                                                          &best_error));
    return {c.feature, c.threshold, c.polarity, c.alpha};
}

}  // namespace detail

/// \brief Train an AdaBoost.M1 ensemble of decision stumps.
///
/// Labels must be \f$\pm 1\f$. Example weights start uniform. Each round fits the
/// minimum weighted-error stump, computes its vote \f$\alpha_t\f$, reweights the
/// examples, and renormalizes. Training stops early if a weak learner achieves zero
/// weighted error (a perfect stump; it receives a large capped vote) or fails to
/// beat chance (\f$\varepsilon_t\ge\tfrac12\f$).
///
/// \param features   Row-major design matrix without NaN predictors.
/// \param labels     Class labels, each \f$+1\f$ or \f$-1\f$.
/// \param num_rounds Maximum number of boosting rounds.
/// \return The trained stumps and per-round errors.
/// \throws std::invalid_argument For a mismatched label count, a row shorter than the first, or a NaN predictor.
inline AdaBoostModel adaboost_train(const std::vector<std::vector<double>>& features,
                                    const std::vector<int>& labels, std::size_t num_rounds = 50) {
    if (features.size() != labels.size()) throw std::invalid_argument("adaboost: size mismatch");
    std::size_t dim  = 0;
    const auto  flat = detail::flatten_features(features, dim);
    struct Owner {
        datamunge_algorithms_AdaBoostModel m{};
        ~Owner() { datamunge_algorithms_AdaBoostModel_free(&m); }
    } owner;
    base::check(datamunge_algorithms_adaboost_train(flat.data(), features.size(), dim, labels.data(), labels.size(),
                                                    num_rounds, &owner.m));
    AdaBoostModel model;
    const auto&   m = owner.m;
    model.stumps.reserve(m.rounds);
    for (std::size_t t = 0; t < m.rounds; ++t)
        model.stumps.push_back({m.stumps[t].feature, m.stumps[t].threshold, m.stumps[t].polarity, m.stumps[t].alpha});
    model.training_error.assign(m.training_error, m.training_error + m.rounds);
    model.weak_error.assign(m.weak_error, m.weak_error + m.rounds);
    return model;
}

/// Raw weighted vote \f$\sum_t \alpha_t h_t(x)\f$ (its sign is the class; its magnitude the margin).
inline double adaboost_margin(const AdaBoostModel& model, const std::vector<double>& x) {
    const auto stumps = detail::c_stumps(model);
    double     s      = 0.0;
    base::check(datamunge_algorithms_adaboost_margin(stumps.data(), stumps.size(), x.data(), x.size(), &s));
    return s;
}

/// Predict \f$+1\f$ or \f$-1\f$ with the AdaBoost ensemble.
inline int adaboost_predict(const AdaBoostModel& model, const std::vector<double>& x) {
    return adaboost_margin(model, x) >= 0.0 ? 1 : -1;
}

}  // namespace datamunge::algorithms
