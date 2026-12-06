/// @file decision_tree_classifier.cpp
/// @brief CART classification tree: sort-and-sweep split search, prediction, summaries and plots.

#include <datamunge/stats/decision_tree_classifier.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/interpretation_plots.hpp>
#include <datamunge/plot/tree_diagram.hpp>

#include <algorithm>
#include <cmath>
#include "../plot/detail/builder.hpp"
#include "../plot/detail/diagram.hpp"
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <span>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Formatting and colour helpers for the tree.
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

/// @brief Borrows a resolved numeric design.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

} // namespace

DecisionTreeClassifier::DecisionTreeClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                               DecisionTreeClassifierOptions options)
    : formula_(formula) {
    fit(data, std::move(options));
}

DecisionTreeClassifier::DecisionTreeClassifier(const Formula& formula, const DesignInfo& design,
    DecisionTreeClassifierOptions options, std::vector<std::string> classes,
    std::shared_ptr<const datamunge_stats_DecisionTreeClassifier> model)
    : formula_(formula), design_(design), options_(options), model_(std::move(model)), classes_(std::move(classes)) {
    predictor_names_ = design_.coefficient_names;
    cache_training_results();
}

void DecisionTreeClassifier::cache_training_results() {
    const auto fitted = datamunge_stats_DecisionTreeClassifier_view(model_.get()).fitted;
    const auto actual = datamunge_stats_DecisionTreeClassifier_responses(model_.get());
    observations_ = fitted.size;
    fitted_classes_.reserve(fitted.size);
    training_labels_.reserve(fitted.size);
    for (std::size_t i = 0; i < fitted.size; ++i) {
        fitted_classes_.push_back(classes_[fitted.data[i]]);
        training_labels_.push_back(classes_[actual.data[i]]);
    }
}

void DecisionTreeClassifier::fit(const dstruct::DataFrame& data, DecisionTreeClassifierOptions options) {
    options_ = options;
    design_ = formula_.resolve(data, ResponseKind::Categorical);
    auto cd = design_.build_classification_matrix(data);
    predictor_names_ = design_.coefficient_names;
    observations_ = cd.X.rows();
    classes_ = cd.labels;
    std::ranges::sort(classes_);
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    std::vector<std::size_t> class_index(observations_);
    for (std::size_t i = 0; i < observations_; ++i)
        class_index[i] = static_cast<std::size_t>(std::ranges::lower_bound(classes_, cd.labels[i]) - classes_.begin());
    const datamunge_stats_DecisionTreeClassifierOptions controls{options.max_depth, options.min_samples_split,
        options.min_samples_leaf, options.min_impurity_decrease,
        options.criterion == SplitCriterion::Gini ? DATAMUNGE_STATS_SPLIT_GINI : DATAMUNGE_STATS_SPLIT_ENTROPY,
        options.max_features, options.random_seed};
    datamunge_stats_DecisionTreeClassifier* ptr = nullptr;
    base::check(datamunge_stats_DecisionTreeClassifier_create(matrix_view(cd.X),
        datamunge_cvec_sz_of(class_index.data(), class_index.size()), classes_.size(), &controls, &ptr));
    model_ = std::shared_ptr<const datamunge_stats_DecisionTreeClassifier>(ptr, datamunge_stats_DecisionTreeClassifier_free);
    const auto fitted = datamunge_stats_DecisionTreeClassifier_view(model_.get()).fitted;
    fitted_classes_.reserve(fitted.size);
    for (std::size_t i = 0; i < fitted.size; ++i) fitted_classes_.push_back(classes_[fitted.data[i]]);
    training_labels_ = std::move(cd.labels);
}

std::size_t DecisionTreeClassifier::predict_row(const std::vector<double>& x) const {
    std::size_t out = 0;
    base::check(datamunge_stats_DecisionTreeClassifier_predict_row(model_.get(), base::cview(x), &out));
    return out;
}

dstruct::DataFrame DecisionTreeClassifier::node_frame() const {
    std::vector<double>                id, depth, left, right, n, impurity;
    std::vector<std::optional<double>> threshold;
    std::vector<std::string>           feature, cls;
    const auto tree = datamunge_stats_DecisionTreeClassifier_view(model_.get());
    for (std::size_t i = 0; i < tree.node_count; ++i) {
        const auto& node = tree.nodes[i];
        id.push_back(static_cast<double>(i));
        depth.push_back(static_cast<double>(node.depth));
        feature.push_back(node.leaf ? "" : predictor_names_[node.feature]);
        threshold.push_back(node.leaf ? std::nullopt : std::optional<double>(node.threshold));
        left.push_back(node.leaf ? -1.0 : static_cast<double>(node.left));
        right.push_back(node.leaf ? -1.0 : static_cast<double>(node.right));
        n.push_back(static_cast<double>(node.samples));
        impurity.push_back(node.impurity);
        cls.push_back(classes_[static_cast<std::size_t>(node.value)]);
    }
    dstruct::DataFrame frame;
    frame.add_column("node", id);
    frame.add_column("depth", depth);
    frame.add_column("feature", feature);
    frame.add_column("threshold", threshold);
    frame.add_column("left", left);
    frame.add_column("right", right);
    frame.add_column("n", n);
    frame.add_column("impurity", impurity);
    frame.add_column("class", cls);
    return frame;
}

std::size_t DecisionTreeClassifier::node_count() const {
    return datamunge_stats_DecisionTreeClassifier_view(model_.get()).node_count;
}

std::size_t DecisionTreeClassifier::leaf_count() const {
    return datamunge_stats_DecisionTreeClassifier_view(model_.get()).leaf_count;
}

std::size_t DecisionTreeClassifier::depth() const {
    return datamunge_stats_DecisionTreeClassifier_view(model_.get()).depth;
}

std::vector<BinaryTreeNode> DecisionTreeClassifier::tree_nodes() const {
    const auto tree = datamunge_stats_DecisionTreeClassifier_view(model_.get());
    std::vector<BinaryTreeNode> out;
    out.reserve(tree.node_count);
    for (const auto& node : std::span(tree.nodes, tree.node_count))
        out.push_back({.leaf = node.leaf != 0, .feature = node.feature, .threshold = node.threshold, .left = node.left,
                       .right = node.right, .depth = node.depth, .samples = node.samples, .value = node.value,
                       .impurity = node.impurity, .class_counts = {node.class_counts, node.class_counts + node.class_count}});
    return out;
}

graphics::Diagram DecisionTreeClassifier::plot_tree(std::size_t max_nodes) const {
    const graphics::detail::TextArray features(predictor_names_), labels(classes_);
    datamunge_plot_Diagram* diagram = nullptr;
    base::check(datamunge_stats_DecisionTreeClassifier_plot_tree(model_.get(), features.data(), labels.data(),
                                                              max_nodes, &diagram));
    return graphics::DiagramAccess::adopt(diagram);
}

std::vector<double> DecisionTreeClassifier::feature_importance() const {
    std::vector<double> out(predictor_names_.size());
    if (model_) base::check(datamunge_stats_DecisionTreeClassifier_feature_importance(model_.get(), base::view(out)));
    return out;
}

double DecisionTreeClassifier::training_accuracy() const {
    return datamunge_stats_DecisionTreeClassifier_view(model_.get()).accuracy;
}

linalg::DenseMatrix<double> DecisionTreeClassifier::confusion_matrix() const {
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> out(k, k, 0.0);
    if (model_) base::check(datamunge_stats_DecisionTreeClassifier_confusion_matrix(model_.get(),
        datamunge_mat_f64_of(out.data().data(), k, k)));
    return out;
}

void DecisionTreeClassifier::dump_node(std::ostream& os, std::size_t index, std::size_t indent) const {
    const auto& node = datamunge_stats_DecisionTreeClassifier_view(model_.get()).nodes[index];
    os << std::string(indent * 2, ' ');
    if (node.leaf) {
        os << "* class=" << classes_[static_cast<std::size_t>(node.value)] << "  n=" << node.samples
           << "  impurity=" << format_stat(node.impurity, 3) << "\n";
        return;
    }
    os << predictor_names_[node.feature] << " <= " << format_stat(node.threshold, 3) << "?  (n=" << node.samples
       << ", impurity=" << format_stat(node.impurity, 3) << ")\n";
    dump_node(os, node.left, indent + 1);
    dump_node(os, node.right, indent + 1);
}

std::string DecisionTreeClassifier::summary() const {
    std::ostringstream out;
    out << "Call:\ntree(formula = " << formula_.text() << ", criterion = \""
        << (options_.criterion == SplitCriterion::Gini ? "gini" : "entropy") << "\", max_depth = " << options_.max_depth
        << ")\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Tree: " << node_count() << " nodes, " << leaf_count() << " leaves, depth " << depth() << "\n\n";
    if (model_) dump_node(out, 0, 0);

    out << "\nFeature importance:\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nTraining accuracy: " << format_stat(training_accuracy() * 100.0, 2) << "%  (" << observations_
        << " observations)\n";

    return out.str();
}

void DecisionTreeClassifier::print_summary(std::ostream& os) const { os << summary(); }

void DecisionTreeClassifier::print_summary() const { print_summary(std::cout); }

std::vector<std::string> DecisionTreeClassifier::predict(const dstruct::DataFrame& newdata) const {
    return predict_frame(newdata, false).class_label;
}

DecisionTreeClassifierPrediction DecisionTreeClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    return predict_frame(newdata, true);
}

DecisionTreeClassifierPrediction DecisionTreeClassifier::predict_frame(const dstruct::DataFrame& newdata,
                                                                      bool include_probabilities) const {
    design_.validate_categorical_levels(newdata, "DecisionTreeClassifier::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);

    DecisionTreeClassifierPrediction result;
    result.class_label.assign(newdata.nrows(), "");
    const std::size_t n = dm.X.rows(), k = include_probabilities ? classes_.size() : 0;
    std::vector<std::size_t> labels(n);
    if (k && n > std::vector<double>().max_size() / k)
        throw std::length_error("DecisionTreeClassifier::predict: output is too large");
    std::vector<double> probabilities(n * k);
    const auto shares = include_probabilities ? datamunge_mat_f64_of(probabilities.data(), n, k) : datamunge_mat_f64{};
    base::check(datamunge_stats_DecisionTreeClassifier_predict(model_.get(), matrix_view(dm.X),
        datamunge_vec_sz_of(labels.data(), n), shares));
    if (include_probabilities) result.probability.resize(newdata.nrows());
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t row = dm.used_row_indices[i];
        result.class_label[row] = classes_[labels[i]];
        if (include_probabilities)
            result.probability[row].assign(probabilities.data() + i * k, probabilities.data() + (i + 1) * k);
    }
    return result;
}

graphics::RPlot DecisionTreeClassifier::plot_classification(const dstruct::DataFrame& data,
                                                               const std::string& x_feature,
                                                               const std::string& y_feature) const {
    const auto predictions = predict(data);
    const auto& response   = design_.response_name;

    auto plot = graphics::RPlot::create();
    for (std::size_t c = 0; c < classes_.size(); ++c) {
        std::vector<double> xs, ys;
        for (std::size_t i = 0; i < data.nrows(); ++i) {
            const auto actual = data.optional_string_at(response, i);
            if (!actual || *actual != classes_[c]) continue;
            const auto x = data.optional_double_at(x_feature, i);
            const auto y = data.optional_double_at(y_feature, i);
            if (!x || !y) continue;
            xs.push_back(*x);
            ys.push_back(*y);
        }
        plot.points(xs, ys, classes_[c], graphics::class_color(c)).marker(graphics::class_marker(c));
    }

    std::vector<double> mis_x, mis_y;
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        const auto actual = data.optional_string_at(response, i);
        if (!actual || i >= predictions.size() || predictions[i].empty() || predictions[i] == *actual) continue;
        const auto x = data.optional_double_at(x_feature, i);
        const auto y = data.optional_double_at(y_feature, i);
        if (!x || !y) continue;
        mis_x.push_back(*x);
        mis_y.push_back(*y);
    }
    if (!mis_x.empty()) plot.points(mis_x, mis_y, "misclassified", {15, 15, 15}, 9.0);

    plot.title("Decision Tree Classification").x_label(x_feature).y_label(y_feature);
    return plot;
}

graphics::RPlot DecisionTreeClassifier::plot_decision_regions(const std::string& x_feature,
                                                                 const std::string& y_feature,
                                                                 std::size_t grid_resolution) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("DecisionTreeClassifier::plot_decision_regions: model must have exactly 2 "
                                    "predictors");
    std::size_t xi = 2, yi = 2;
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_names_[j] == x_feature) xi = j;
        if (predictor_names_[j] == y_feature) yi = j;
    }
    if (xi == 2 || yi == 2)
        throw std::invalid_argument("DecisionTreeClassifier::plot_decision_regions: x_feature/y_feature must match "
                                    "the model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1]
                                    + ")");

    const graphics::detail::TextArray features(predictor_names_), labels(classes_);
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_DecisionTreeClassifier_plot_decision_regions(model_.get(), xi, yi,
        features.data(), labels.data(), grid_resolution, builder.c()));
    return plot;
}


graphics::RPlot DecisionTreeClassifier::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout DecisionTreeClassifier::plot_diagnostics() const {
  auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
  confusion.title("Training confusion matrix");
  return graphics::diagnostic_panels({confusion, plot_feature_importance()});
}

}  // namespace datamunge::stats
