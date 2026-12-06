/// @file knn_classifier.cpp
/// @brief Formula, DataFrame and plot adapters for native k-NN classification.

#include <datamunge/stats/knn_classifier.hpp>
#include <datamunge/stats/knn_classifier.h>

#include "../plot/detail/builder.hpp"
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>


#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief Formats @p v with fixed @p precision ("NaN" for NaN).
/// @param v          Value.
/// @param precision  Digits after the point.
/// @return The text.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Borrows the training matrix and class codes for a native call.
datamunge_stats_KNNClassifier native_model(const linalg::DenseMatrix<double>& x, const std::vector<std::size_t>& classes,
    std::size_t class_count, const KNNClassifierOptions& options) {
    const auto metric = options.metric == DistanceMetric::Euclidean
        ? DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN : DATAMUNGE_STATS_DISTANCE_METRIC_MANHATTAN;
    return {detail::knn_view(x), datamunge_cvec_sz_of(classes.data(), classes.size()), class_count,
        {options.k, metric, options.weighted, options.standardize}};
}

/// @brief Looks up a label by sorted class name, returning classes.size() for an unseen label.
std::size_t class_id(const std::vector<std::string>& classes, const std::string& label) {
    const auto pos = std::lower_bound(classes.begin(), classes.end(), label);
    return pos != classes.end() && *pos == label ? static_cast<std::size_t>(pos - classes.begin()) : classes.size();
}

/// @brief Translates fitted or observed string labels to class codes.
std::vector<std::size_t> class_ids(const std::vector<std::string>& classes, const std::vector<std::string>& labels) {
    std::vector<std::size_t> codes;
    codes.reserve(labels.size());
    for (const auto& label : labels) codes.push_back(class_id(classes, label));
    return codes;
}

/// @brief Columns for the lazily read scatter-plot coordinates.
struct CoordinateColumns {
    const dstruct::DataFrame& data; ///< Borrowed frame.
    const std::string& x;            ///< Horizontal feature.
    const std::string& y;            ///< Vertical feature.
};

/// @brief Gets both coordinates using the original typed DataFrame accessors.
datamunge_status scatter_point(std::size_t row, void* user, double* x, double* y, bool* present) noexcept {
    const auto& columns = *static_cast<const CoordinateColumns*>(user);
    return base::guard([&] {
        const auto x_value = columns.data.optional_double_at(columns.x, row);
        const auto y_value = columns.data.optional_double_at(columns.y, row);
        *present = x_value.has_value() && y_value.has_value();
        if (*present) {
            *x = *x_value;
            *y = *y_value;
        }
    });
}

} // namespace

KNNClassifier::KNNClassifier(const dstruct::DataFrame& data, const std::string& formula, KNNClassifierOptions options)
    : formula_(formula), options_(options) {
    fit(data);
}

void KNNClassifier::fit(const dstruct::DataFrame& data) {
    if (options_.k == 0) throw std::invalid_argument("KNNClassifier: k must be at least 1");

    design_ = formula_.resolve(data, ResponseKind::Categorical);
    auto cd = design_.build_classification_matrix(data);
    predictor_names_ = design_.coefficient_names;
    observations_ = cd.X.rows();
    training_X_ = std::move(cd.X);
    training_labels_ = std::move(cd.labels);

    classes_.clear();
    for (const auto& label : training_labels_)
        if (std::find(classes_.begin(), classes_.end(), label) == classes_.end()) classes_.push_back(label);
    std::sort(classes_.begin(), classes_.end());
    training_class_index_ = class_ids(classes_, training_labels_);

    const auto model = native_model(training_X_, training_class_index_, classes_.size(), options_);
    const std::size_t p = training_X_.cols();
    scaling_.mean.resize(p);
    scaling_.scale.resize(p);
    scaling_.ss.resize(p);
    multipliers_.resize(p);
    feature_min_.resize(p);
    feature_max_.resize(p);
    const datamunge_stats_KNNClassifierScaling scaling{p, scaling_.mean.data(), scaling_.scale.data(), scaling_.ss.data(),
        multipliers_.data(), feature_min_.data(), feature_max_.data()};
    std::vector<std::size_t> fitted(observations_);
    base::check(datamunge_stats_KNNClassifier_fit(&model, scaling, datamunge_vec_sz_of(fitted.data(), fitted.size())));
    fitted_classes_.clear();
    fitted_classes_.reserve(observations_);
    for (const auto id : fitted) fitted_classes_.push_back(classes_[id]);
}

std::vector<double> KNNClassifier::loo_accuracy_path(std::size_t max_k) const {
    const auto model = native_model(training_X_, training_class_index_, classes_.size(), options_);
    const datamunge_stats_KNNClassifierLooScaling scaling{
        training_X_.cols(), scaling_.mean.data(), scaling_.scale.data(), scaling_.ss.data()};
    std::vector<double> result(std::min(max_k, observations_ - 1));
    base::check(datamunge_stats_KNNClassifier_loo_accuracy_path(&model, scaling, max_k,
        datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

KNNNeighbors KNNClassifier::kneighbors(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "KNNClassifier::kneighbors");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    KNNNeighbors result;
    result.index.resize(newdata.nrows());
    result.distance.resize(newdata.nrows());
    const std::size_t k = std::min(options_.k, observations_);
    std::vector<datamunge_stats_KNNNeighborOutput> out;
    out.reserve(dm.used_row_indices.size());
    for (const auto row : dm.used_row_indices) {
        auto& index = result.index[row];
        auto& distance = result.distance[row];
        index.resize(k);
        distance.resize(k);
        out.push_back({datamunge_vec_sz_of(index.data(), k), datamunge_vec_f64_of(distance.data(), k)});
    }
    const auto model = native_model(training_X_, training_class_index_, classes_.size(), options_);
    base::check(datamunge_stats_KNNClassifier_kneighbors(&model, base::cview(multipliers_), detail::knn_view(dm.X),
        out.data(), out.size()));
    return result;
}

double KNNClassifier::training_accuracy() const {
    const auto fitted = class_ids(classes_, fitted_classes_);
    double result;
    base::check(datamunge_stats_KNNClassifier_training_accuracy(
        datamunge_cvec_sz_of(training_class_index_.data(), training_class_index_.size()),
        datamunge_cvec_sz_of(fitted.data(), fitted.size()), &result));
    return result;
}

linalg::DenseMatrix<double> KNNClassifier::confusion_matrix() const {
    const auto fitted = class_ids(classes_, fitted_classes_);
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> matrix(k, k);
    base::check(datamunge_stats_KNNClassifier_confusion_matrix(
        datamunge_cvec_sz_of(training_class_index_.data(), training_class_index_.size()),
        datamunge_cvec_sz_of(fitted.data(), fitted.size()), datamunge_mat_f64_of(matrix.data().data(), k, k)));
    return matrix;
}

std::string KNNClassifier::summary() const {
    std::ostringstream out;
    out << "Call:\nknn(formula = " << formula_.text() << ", k = " << options_.k << ", metric = "
        << (options_.metric == DistanceMetric::Euclidean ? "euclidean" : "manhattan")
        << ", weighted = " << (options_.weighted ? "true" : "false") << ")\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Leave-one-out accuracy: " << format_stat(training_accuracy() * 100.0, 2) << "%  (" << observations_
        << " observations)\n";

    return out.str();
}

void KNNClassifier::print_summary(std::ostream& os) const { os << summary(); }

void KNNClassifier::print_summary() const { print_summary(std::cout); }

std::vector<std::string> KNNClassifier::predict(const dstruct::DataFrame& newdata) const {
    return predict_impl(newdata, false).class_label;
}

KNNClassifierPrediction KNNClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    return predict_impl(newdata, true);
}

KNNClassifierPrediction KNNClassifier::predict_impl(const dstruct::DataFrame& newdata, bool include_shares) const {
    design_.validate_categorical_levels(newdata, "KNNClassifier::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    KNNClassifierPrediction result;
    result.class_label.resize(newdata.nrows());
    std::vector<datamunge_vec_f64> shares;
    if (include_shares) {
        result.vote_share.resize(newdata.nrows());
        shares.reserve(dm.used_row_indices.size());
        for (const auto row : dm.used_row_indices) {
            auto& share = result.vote_share[row];
            share.resize(classes_.size());
            shares.push_back(datamunge_vec_f64_of(share.data(), share.size()));
        }
    }
    const auto model = native_model(training_X_, training_class_index_, classes_.size(), options_);
    std::vector<std::size_t> predictions(dm.used_row_indices.size());
    base::check(datamunge_stats_KNNClassifier_predict(&model, base::cview(multipliers_), detail::knn_view(dm.X),
        datamunge_vec_sz_of(predictions.data(), predictions.size()), shares.data(), shares.size()));
    for (std::size_t i = 0; i < predictions.size(); ++i)
        result.class_label[dm.used_row_indices[i]] = classes_[predictions[i]];
    return result;
}

graphics::RPlot KNNClassifier::plot_classification(const dstruct::DataFrame& data, const std::string& x_feature,
    const std::string& y_feature) const {
    const auto predictions = predict(data);
    const std::size_t n = data.nrows();
    std::vector<std::size_t> actual(n), predicted(n);
    for (std::size_t i = 0; i < n; ++i) {
        const auto observed = data.optional_string_at(design_.response_name, i);
        actual[i] = observed ? class_id(classes_, *observed) : SIZE_MAX;
        predicted[i] = predictions[i].empty() ? SIZE_MAX : class_id(classes_, predictions[i]);
    }
    CoordinateColumns columns{data, x_feature, y_feature};
    const graphics::detail::TextArray labels(classes_);
    const datamunge_stats_KNNClassificationPlot input{datamunge_cvec_sz_of(actual.data(), n),
        datamunge_cvec_sz_of(predicted.data(), n), labels.data(), labels.size(), scatter_point, &columns,
        base::text(x_feature), base::text(y_feature)};
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_KNNClassifier_plot_classification(builder.c(), &input));
    return plot;
}

graphics::RPlot KNNClassifier::plot_decision_regions(const std::string& x_feature, const std::string& y_feature,
    std::size_t grid_resolution, std::optional<std::array<double, 4>> limits) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("KNNClassifier::plot_decision_regions: model must have exactly 2 predictors");
    const auto xi = static_cast<std::size_t>(
        std::find(predictor_names_.begin(), predictor_names_.end(), x_feature) - predictor_names_.begin());
    const auto yi = static_cast<std::size_t>(
        std::find(predictor_names_.begin(), predictor_names_.end(), y_feature) - predictor_names_.begin());
    if (xi == 2 || yi == 2 || xi == yi)
        throw std::invalid_argument("KNNClassifier::plot_decision_regions: x_feature/y_feature must match the "
                                    "model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1] + ")");

    const auto model = native_model(training_X_, training_class_index_, classes_.size(), options_);
    const graphics::detail::TextArray labels(classes_);
    const datamunge_stats_KNNDecisionPlot input{xi, yi, grid_resolution, limits ? limits->data() : nullptr,
        base::cview(feature_min_), base::cview(feature_max_), labels.data(), labels.size(),
        base::text(x_feature), base::text(y_feature)};
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_KNNClassifier_plot_decision_regions(builder.c(), &model, base::cview(multipliers_), &input));
    return plot;
}

double knn_asymptotic_risk(double eta, std::size_t k) {
    double result;
    base::check(datamunge_stats_knn_asymptotic_risk(eta, k, &result));
    return result;
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout KNNClassifier::plot_diagnostics() const {
  auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
  confusion.title("Training confusion matrix");
  return graphics::diagnostic_panels({confusion});
}

}  // namespace datamunge::stats
