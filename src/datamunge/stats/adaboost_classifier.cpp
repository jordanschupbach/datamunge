/// @file adaboost_classifier.cpp
/// @brief Formula, DataFrame and graphics adapters for the native AdaBoost classifier.

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/adaboost_classifier.hpp>
#include <datamunge/stats/interpretation_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers for borrowing encoded rows and resolving labels.
namespace {

/// @brief Borrows a packed formula design matrix.
/// @param x Resolved design.
/// @return Read-only view valid for the lifetime of x.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Builds a labelled matrix after categorical predictor validation.
/// @param design Fitted design.
/// @param data Prediction frame.
/// @return Complete rows and response labels.
/// @throws std::invalid_argument For missing or incompatible columns.
ClassificationDesignData classification_matrix(const DesignInfo& design, const dstruct::DataFrame& data) {
    if (!data.has_column(design.response_name))
        throw std::invalid_argument("AdaBoostClassifier: data has no response column '" + design.response_name + "'");
    return design.build_classification_matrix(data);
}

} // namespace

AdaBoostClassifier::AdaBoostClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                       AdaBoostClassifierOptions options)
    : formula_(formula) {
    base::check(datamunge_stats_AdaBoostClassifier_check_rounds(options.n_rounds));
    design_ = formula_.resolve(data, ResponseKind::Categorical);
    const auto cd = design_.build_classification_matrix(data);
    predictor_names_ = design_.coefficient_names;
    observations_ = cd.X.rows();

    classes_ = cd.labels;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    if (classes_.size() != 2)
        throw std::invalid_argument("AdaBoostClassifier: response must have exactly 2 classes, found "
                                    + std::to_string(classes_.size()));

    const auto labels = encode(cd.labels);
    datamunge_stats_AdaBoostClassifier* native = nullptr;
    base::check(datamunge_stats_AdaBoostClassifier_fit(matrix_view(cd.X), base::cview(labels), options.n_rounds, &native));
    native_.reset(native, datamunge_stats_AdaBoostClassifier_free);
    const auto fitted = datamunge_stats_AdaBoostClassifier_ensemble(native_.get());
    model_.stumps.reserve(fitted.rounds);
    for (std::size_t t = 0; t < fitted.rounds; ++t) {
        const auto& stump = fitted.stumps[t];
        model_.stumps.push_back({stump.feature, stump.threshold, stump.polarity, stump.alpha});
    }
    if (fitted.rounds) {
        model_.training_error.assign(fitted.training_error, fitted.training_error + fitted.rounds);
        model_.weak_error.assign(fitted.weak_error, fitted.weak_error + fitted.rounds);
    }
}

std::vector<std::int32_t> AdaBoostClassifier::encode(const std::vector<std::string>& labels) const {
    std::vector<std::int32_t> encoded;
    encoded.reserve(labels.size());
    for (const auto& label : labels) encoded.push_back(label == classes_[1] ? 1 : -1);
    return encoded;
}

ClassificationDesignData AdaBoostClassifier::labelled_design(const dstruct::DataFrame& data) const {
    design_.validate_categorical_levels(data, "AdaBoostClassifier");
    return classification_matrix(design_, data);
}

std::vector<std::vector<int>> AdaBoostClassifier::round_predictions(const dstruct::DataFrame& data,
                                                                   std::vector<int>& labels) const {
    design_.validate_categorical_levels(data, "AdaBoostClassifier");
    labels.clear();
    const auto cd = classification_matrix(design_, data);
    const auto encoded = encode(cd.labels);
    labels.assign(encoded.begin(), encoded.end());
    std::vector<std::vector<int>> out(n_rounds());
    std::vector<std::int32_t> predictions(cd.X.rows());
    for (std::size_t t = 0; t < out.size(); ++t) {
        base::check(datamunge_stats_AdaBoostClassifier_round_predictions(
            native_.get(), matrix_view(cd.X), t, base::view(predictions)));
        out[t].assign(predictions.begin(), predictions.end());
    }
    return out;
}

dstruct::DataFrame AdaBoostClassifier::history() const {
    std::vector<datamunge_stats_AdaBoostRound> history(n_rounds());
    base::check(datamunge_stats_AdaBoostClassifier_history(native_.get(), history.data(), history.size()));
    std::vector<double> round, threshold, polarity, eps, alpha, z, bound, train;
    std::vector<std::string> feature;
    for (std::size_t t = 0; t < history.size(); ++t) {
        const auto& h = history[t];
        round.push_back(static_cast<double>(t + 1));
        feature.push_back(predictor_names_[h.stump.feature]);
        threshold.push_back(h.stump.threshold);
        polarity.push_back(h.stump.polarity);
        eps.push_back(h.weak_error);
        alpha.push_back(h.stump.alpha);
        z.push_back(h.normalization);
        bound.push_back(h.bound);
        train.push_back(h.training_error);
    }
    using DF = dstruct::DataFrame;
    return DF{{"round", DF::numeric_column_type(round)},         {"feature", DF::string_column_type(feature)},
              {"threshold", DF::numeric_column_type(threshold)}, {"polarity", DF::numeric_column_type(polarity)},
              {"weak_error", DF::numeric_column_type(eps)},      {"alpha", DF::numeric_column_type(alpha)},
              {"Z", DF::numeric_column_type(z)},                 {"bound", DF::numeric_column_type(bound)},
              {"train_error", DF::numeric_column_type(train)}};
}

std::vector<double> AdaBoostClassifier::decision_function(const dstruct::DataFrame& newdata, std::size_t rounds) const {
    design_.validate_categorical_levels(newdata, "AdaBoostClassifier");
    const auto dmx = design_.build_matrix(newdata, /*require_response=*/false);
    std::vector<double> scores(dmx.X.rows());
    base::check(datamunge_stats_AdaBoostClassifier_scores(native_.get(), matrix_view(dmx.X), rounds, base::view(scores)));
    std::vector<double> out(newdata.nrows(), std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < scores.size(); ++i) out[dmx.used_row_indices[i]] = scores[i];
    return out;
}

std::vector<std::string> AdaBoostClassifier::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "AdaBoostClassifier");
    const auto dmx = design_.build_matrix(newdata, /*require_response=*/false);
    std::vector<std::int32_t> labels(dmx.X.rows());
    base::check(datamunge_stats_AdaBoostClassifier_predict(native_.get(), matrix_view(dmx.X), base::view(labels)));
    std::vector<std::string> out(newdata.nrows());
    for (std::size_t i = 0; i < labels.size(); ++i)
        if (labels[i]) out[dmx.used_row_indices[i]] = classes_[labels[i] > 0 ? 1 : 0];
    return out;
}

double AdaBoostClassifier::error(const dstruct::DataFrame& data, std::size_t rounds) const {
    const auto cd = labelled_design(data);
    const auto labels = encode(cd.labels);
    double out = 0.0;
    base::check(datamunge_stats_AdaBoostClassifier_error(
        native_.get(), matrix_view(cd.X), base::cview(labels), rounds, &out));
    return out;
}

std::vector<double> AdaBoostClassifier::staged_error(const dstruct::DataFrame& data) const {
    const auto cd = labelled_design(data);
    const auto labels = encode(cd.labels);
    std::vector<double> out(n_rounds());
    base::check(datamunge_stats_AdaBoostClassifier_staged_error(
        native_.get(), matrix_view(cd.X), base::cview(labels), base::view(out)));
    return out;
}

std::vector<double> AdaBoostClassifier::margins(const dstruct::DataFrame& data, std::size_t rounds) const {
    const auto cd = labelled_design(data);
    const auto labels = encode(cd.labels);
    std::vector<double> out(cd.X.rows());
    base::check(datamunge_stats_AdaBoostClassifier_margins(
        native_.get(), matrix_view(cd.X), base::cview(labels), rounds, base::view(out)));
    return out;
}

dstruct::DataFrame AdaBoostClassifier::feature_importance() const {
    std::vector<double> weight(predictor_names_.size());
    base::check(datamunge_stats_AdaBoostClassifier_importance(native_.get(), base::view(weight)));
    using DF = dstruct::DataFrame;
    return DF{{"feature", DF::string_column_type(predictor_names_)}, {"importance", DF::numeric_column_type(weight)}}
        .arrange({"importance"}, {false});
}

graphics::RPlot AdaBoostClassifier::plot_decision_regions(const dstruct::DataFrame& data) const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray names(predictor_names_), classes(classes_);
    base::check(datamunge_stats_AdaBoostClassifier_plot_regions(native_.get(), names.data(), builder.c()));
    const auto cd = labelled_design(data);
    const auto y = encode(cd.labels);
    base::check(datamunge_stats_AdaBoostClassifier_plot_points(matrix_view(cd.X), base::cview(y), classes.data(),
        builder.c()));
    return plot;
}

graphics::RPlot AdaBoostClassifier::plot_feature_importance(std::size_t top) const {
    const auto table = feature_importance();
    auto plot = stats::plot_feature_importance(table.get_column("importance").values(),
        table.get_column<std::string>("feature").values(), {}, {}, top);
    return plot.title("AdaBoost feature importance").x_label("Share of stump votes");
}

} // namespace datamunge::stats
