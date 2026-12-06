/// @file random_forest_classifier.cpp
/// @brief Random forest classifier: fitting, out-of-bag summaries, importance and plots.

#include <datamunge/stats/random_forest_classifier.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/interpretation_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief DataFrame and text adapters for the native forest.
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

/// @brief Borrows a packed resolved design.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Sorts and deduplicates class labels in the traditional string order.
std::vector<std::string> class_order(const std::vector<std::string>& values) {
    auto classes = values;
    std::ranges::sort(classes);
    classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
    return classes;
}

/// @brief Encodes class labels in the supplied sorted class order.
std::vector<std::size_t> encode(const std::vector<std::string>& classes, const std::vector<std::string>& values) {
    std::vector<std::size_t> result;
    result.reserve(values.size());
    for (const auto& value : values)
        result.push_back(static_cast<std::size_t>(std::ranges::lower_bound(classes, value) - classes.begin()));
    return result;
}

/// @brief Holds the bag designs and their most recent borrowed views.
struct BagDesigns {
    const Formula& formula;                        ///< Original forest formula.
    const dstruct::DataFrame& data;                 ///< Complete training frame.
    const std::vector<std::string>& classes;        ///< Global class order.
    const std::vector<std::string>& features;       ///< Global predictor names.
    std::vector<DesignInfo> fitted;                 ///< The latest resolved design per tree.
    ClassificationDesignData scratch;              ///< Last bag's training matrix and labels.
    std::vector<std::size_t> labels;                ///< Last bag's local encoded labels.
    std::vector<std::size_t> class_map;              ///< Last bag's local-to-global class indices.
    std::vector<std::size_t> columns;                ///< Last bag's local-to-global feature indices.
    std::vector<std::size_t> importance;             ///< Last bag's global-to-local feature indices.
    std::vector<datamunge_text> names;                ///< Borrowed local predictor label views.
};

/// @brief Resolves one bag, allowing native fitting to retry invalid bag designs.
datamunge_status resolve_bag(void* user, std::size_t tree, datamunge_cvec_sz sample,
                            datamunge_stats_RandomForestClassifierBag* out) noexcept {
    return base::guard([&] {
        auto& state = *static_cast<BagDesigns*>(user);
        std::vector<std::size_t> rows(sample.size);
        for (std::size_t i = 0; i < sample.size; ++i) rows[i] = datamunge_cvec_sz_get(sample, i);
        const auto bag = state.data.take_rows(rows);
        auto& design = state.fitted[tree];
        try {
            design = state.formula.resolve(bag, ResponseKind::Categorical);
            state.scratch = design.build_classification_matrix(bag);
        } catch (const std::invalid_argument&) {
            return DATAMUNGE_INVALID_ARGUMENT;
        }
        const auto labels = class_order(state.scratch.labels);
        state.labels = encode(labels, state.scratch.labels);
        state.class_map = encode(state.classes, labels);
        state.columns.clear();
        state.names.clear();
        for (const auto& name : design.coefficient_names) {
            const auto global = std::ranges::find(state.features, name);
            state.columns.push_back(global == state.features.end() ? std::numeric_limits<std::size_t>::max() :
                                    static_cast<std::size_t>(global - state.features.begin()));
            state.names.push_back(base::text(name));
        }
        state.importance.clear();
        for (const auto& name : state.features) {
            const auto local = std::ranges::find(design.coefficient_names, name);
            state.importance.push_back(local == design.coefficient_names.end() ? std::numeric_limits<std::size_t>::max() :
                                       static_cast<std::size_t>(local - design.coefficient_names.begin()));
        }
        *out = {matrix_view(state.scratch.X), datamunge_cvec_sz_of(state.labels.data(), state.labels.size()),
            datamunge_cvec_sz_of(state.class_map.data(), state.class_map.size()),
            datamunge_cvec_sz_of(state.columns.data(), state.columns.size()),
            datamunge_cvec_sz_of(state.importance.data(), state.importance.size()), state.names.data()};
        return DATAMUNGE_OK;
    });
}

} // namespace

RandomForestClassifier::RandomForestClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                               RandomForestClassifierOptions options)
    : formula_(formula) {
    fit(data, std::move(options));
}

void RandomForestClassifier::fit(const dstruct::DataFrame& data, RandomForestClassifierOptions options) {
    options_ = options;
    const datamunge_stats_RandomForestClassifierOptions controls{options.n_trees, options.max_depth,
        options.min_samples_split, options.min_samples_leaf, options.max_features,
        options.criterion == SplitCriterion::Gini ? DATAMUNGE_STATS_SPLIT_GINI : DATAMUNGE_STATS_SPLIT_ENTROPY,
        options.bootstrap, options.sample_fraction, options.seed};
    base::check(datamunge_stats_RandomForestClassifierOptions_check(&controls));
    design_ = formula_.resolve(data, ResponseKind::Categorical);
    auto cd = design_.build_classification_matrix(data);
    predictor_names_ = design_.coefficient_names;
    observations_ = cd.X.rows();
    classes_ = class_order(cd.labels);
    const auto encoded = encode(classes_, cd.labels);
    const auto response = datamunge_cvec_sz_of(encoded.data(), encoded.size());
    const bool shared = design_.categorical_levels.empty() && std::ranges::all_of(design_.columns,
        [](const ResolvedColumn& column) { return column.kind == ResolvedColumnKind::Numeric; });
    datamunge_stats_RandomForestClassifier* ptr = nullptr;
    std::vector<DesignInfo> bag_designs;
    if (shared || classes_.size() < 2) {
        base::check(datamunge_stats_RandomForestClassifier_create(matrix_view(cd.X), response, classes_.size(),
                                                                 &controls, nullptr, nullptr, &ptr));
    } else {
        const auto complete = data.take_rows(cd.used_row_indices);
        BagDesigns bags{formula_, complete, classes_, predictor_names_, std::vector<DesignInfo>(options.n_trees),
                       {}, {}, {}, {}, {}, {}};
        base::check(datamunge_stats_RandomForestClassifier_create(matrix_view(cd.X), response, classes_.size(),
            &controls, resolve_bag, &bags, &ptr));
        bag_designs = std::move(bags.fitted);
    }
    model_ = std::shared_ptr<const datamunge_stats_RandomForestClassifier>(ptr, datamunge_stats_RandomForestClassifier_free);
    const auto fit = datamunge_stats_RandomForestClassifier_view(model_.get());
    max_features_used_ = fit.max_features;
    oob_accuracy_ = fit.oob_accuracy;
    fitted_classes_.reserve(fit.fitted.size);
    for (std::size_t i = 0; i < fit.fitted.size; ++i) fitted_classes_.push_back(classes_[fit.fitted.data[i]]);
    training_labels_ = std::move(cd.labels);

    trees_.reserve(fit.n_trees);
    for (std::size_t t = 0; t < fit.n_trees; ++t) {
        const auto bag = datamunge_stats_RandomForestClassifier_tree(model_.get(), t);
        std::vector<std::string> labels;
        labels.reserve(bag.classes.size);
        for (std::size_t c = 0; c < bag.classes.size; ++c) labels.push_back(classes_[bag.classes.data[c]]);
        const DecisionTreeClassifierOptions opts{.max_depth = options.max_depth, .min_samples_split = options.min_samples_split,
            .min_samples_leaf = options.min_samples_leaf, .criterion = options.criterion, .max_features = fit.max_features,
            .random_seed = bag.random_seed};
        trees_.push_back(DecisionTreeClassifier(formula_, shared ? design_ : bag_designs[t], opts, std::move(labels),
            std::shared_ptr<const datamunge_stats_DecisionTreeClassifier>(model_, bag.tree)));
    }
}

const DecisionTreeClassifier& RandomForestClassifier::tree(std::size_t t) const {
    if (t >= trees_.size()) throw std::out_of_range("RandomForestClassifier::tree: index out of range");
    return trees_[t];
}

std::vector<int> RandomForestClassifier::in_bag_counts(std::size_t t) const {
    if (t >= trees_.size()) throw std::out_of_range("RandomForestClassifier::in_bag_counts: index out of range");
    const auto counts = datamunge_stats_RandomForestClassifier_tree(model_.get(), t).in_bag;
    return {counts.data, counts.data + counts.size};
}

std::vector<std::vector<std::size_t>> RandomForestClassifier::training_leaves() const {
    const auto leaves = datamunge_stats_RandomForestClassifier_view(model_.get()).training_leaves;
    std::vector<std::vector<std::size_t>> result(leaves.rows);
    for (std::size_t t = 0; t < leaves.rows; ++t)
        result[t].assign(leaves.data + t * leaves.cols, leaves.data + (t + 1) * leaves.cols);
    return result;
}

std::vector<std::size_t> RandomForestClassifier::tree_votes(const std::vector<double>& x) const {
    std::vector<std::size_t> out(trees_.size());
    base::check(datamunge_stats_RandomForestClassifier_tree_votes(model_.get(), base::cview(x),
        datamunge_vec_sz_of(out.data(), out.size()), {}));
    return out;
}

std::vector<double> RandomForestClassifier::vote_share(const std::vector<double>& x) const {
    std::vector<double> out(classes_.size());
    base::check(datamunge_stats_RandomForestClassifier_tree_votes(model_.get(), base::cview(x), {}, base::view(out)));
    return out;
}

std::vector<int> RandomForestClassifier::oob_tree_counts() const {
    const auto counts = datamunge_stats_RandomForestClassifier_view(model_.get()).oob_count;
    return counts.size ? std::vector<int>(counts.data, counts.data + counts.size) : std::vector<int>{};
}

std::vector<std::vector<double>> RandomForestClassifier::oob_vote_share() const {
    const auto fit = datamunge_stats_RandomForestClassifier_view(model_.get());
    const std::size_t n = fit.oob_count.size, k = fit.classes;
    std::vector<std::vector<double>> out(n);
    if (!model_) return out;
    std::vector<double> shares(n * k);
    base::check(datamunge_stats_RandomForestClassifier_oob(model_.get(), datamunge_mat_f64_of(shares.data(), n, k), {}));
    for (std::size_t i = 0; i < n; ++i)
        if (fit.oob_count.data[i]) out[i].assign(shares.data() + i * k, shares.data() + (i + 1) * k);
    return out;
}

std::vector<std::string> RandomForestClassifier::oob_predictions() const {
    const auto classes = datamunge_stats_RandomForestClassifier_view(model_.get()).oob_class;
    std::vector<std::string> out(classes.size);
    for (std::size_t i = 0; i < classes.size; ++i)
        if (classes.data[i] != std::numeric_limits<std::size_t>::max()) out[i] = classes_[classes.data[i]];
    return out;
}

std::vector<double> RandomForestClassifier::oob_margins() const {
    if (!model_) return {};
    std::vector<double> out(observations_);
    base::check(datamunge_stats_RandomForestClassifier_oob(model_.get(), {}, base::view(out)));
    return out;
}

std::vector<double> RandomForestClassifier::oob_accuracy_path() const {
    const auto path = datamunge_stats_RandomForestClassifier_view(model_.get()).oob_path;
    return path.size ? std::vector<double>(path.data, path.data + path.size) : std::vector<double>{};
}

std::vector<std::vector<double>> RandomForestClassifier::oob_class_error_paths() const {
    const auto errors = datamunge_stats_RandomForestClassifier_view(model_.get()).oob_class_error;
    std::vector<std::vector<double>> out(errors.rows);
    for (std::size_t c = 0; c < errors.rows; ++c)
        out[c].assign(errors.data + c * errors.cols, errors.data + (c + 1) * errors.cols);
    return out;
}

std::vector<double> RandomForestClassifier::oob_tree_accuracies() const {
    const auto tree = datamunge_stats_RandomForestClassifier_view(model_.get()).oob_tree_accuracy;
    return tree.size ? std::vector<double>(tree.data, tree.data + tree.size) : std::vector<double>{};
}

RandomForestStrength RandomForestClassifier::strength_correlation() const {
    if (!model_) return {};
    datamunge_stats_RandomForestStrength out{};
    base::check(datamunge_stats_RandomForestClassifier_strength_correlation(model_.get(), &out));
    return {out.strength, out.margin_variance, out.mean_tree_sd, out.correlation, out.error_bound, out.rows};
}

RandomForestPermutationImportance RandomForestClassifier::permutation_importance(std::uint64_t seed) const {
    const std::size_t p = predictor_names_.size();
    RandomForestPermutationImportance out{predictor_names_, std::vector<double>(p), std::vector<double>(p)};
    if (model_) base::check(datamunge_stats_RandomForestClassifier_permutation_importance(model_.get(), seed,
        base::view(out.importance), base::view(out.standard_error)));
    return out;
}

std::vector<double> RandomForestClassifier::feature_importance() const {
    std::vector<double> out(predictor_names_.size());
    if (model_) base::check(datamunge_stats_RandomForestClassifier_feature_importance(model_.get(), base::view(out)));
    return out;
}

double RandomForestClassifier::training_accuracy() const {
    return datamunge_stats_RandomForestClassifier_view(model_.get()).accuracy;
}

linalg::DenseMatrix<double> RandomForestClassifier::confusion_matrix() const {
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> out(k, k, 0.0);
    if (model_) base::check(datamunge_stats_RandomForestClassifier_confusion_matrix(model_.get(),
        datamunge_mat_f64_of(out.data().data(), k, k)));
    return out;
}

std::string RandomForestClassifier::summary() const {
    std::ostringstream out;
    out << "Call:\nrandomForest(formula = " << formula_.text() << ", n_trees = " << options_.n_trees
        << ", max_features = " << max_features_used_
        << ", criterion = " << (options_.criterion == SplitCriterion::Gini ? "gini" : "entropy")
        << ", max_depth = " << options_.max_depth << ")\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Trees: " << trees_.size() << "  (max_features per split: " << max_features_used_ << " of "
        << predictor_names_.size() << ")\n\n";

    out << "Feature importance:\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nTraining accuracy: " << format_stat(training_accuracy() * 100.0, 2) << "%\n";
    out << "Out-of-bag accuracy: " << format_stat(oob_accuracy_ * 100.0, 2) << "%  (" << observations_
        << " observations)\n";

    return out.str();
}

void RandomForestClassifier::print_summary(std::ostream& os) const { os << summary(); }

void RandomForestClassifier::print_summary() const { print_summary(std::cout); }

std::vector<std::string> RandomForestClassifier::predict(const dstruct::DataFrame& newdata) const {
    return predict_frame(newdata, false).class_label;
}

RandomForestClassifierPrediction RandomForestClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    return predict_frame(newdata, true);
}

RandomForestClassifierPrediction RandomForestClassifier::predict_frame(const dstruct::DataFrame& newdata,
                                                                        bool include_shares) const {
    design_.validate_categorical_levels(newdata, "RandomForestClassifier::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    if (dm.X.cols() != predictor_names_.size())
        throw std::logic_error("RandomForestClassifier::predict: design has an unexpected number of columns");
    RandomForestClassifierPrediction result;
    result.class_label.resize(newdata.nrows());
    if (include_shares) result.vote_share.resize(newdata.nrows());
    const std::size_t n = dm.X.rows(), k = include_shares ? classes_.size() : 0;
    if (k && n > std::vector<double>().max_size() / k)
        throw std::length_error("RandomForestClassifier::predict: output is too large");
    std::vector<std::size_t> labels(n);
    std::vector<double> shares(n * k);
    base::check(datamunge_stats_RandomForestClassifier_predict(model_.get(), matrix_view(dm.X),
        datamunge_vec_sz_of(labels.data(), n), include_shares ? datamunge_mat_f64_of(shares.data(), n, k) : datamunge_mat_f64{}));
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t original = dm.used_row_indices[i];
        result.class_label[original] = classes_[labels[i]];
        if (include_shares) result.vote_share[original].assign(shares.data() + i * k, shares.data() + (i + 1) * k);
    }
    return result;
}

graphics::RPlot RandomForestClassifier::plot_classification(const dstruct::DataFrame& data,
                                                               const std::string& x_feature,
                                                               const std::string& y_feature) const {
    const auto  predictions = predict(data);
    const auto& response    = design_.response_name;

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

    plot.title("Random Forest Classification").x_label(x_feature).y_label(y_feature);
    return plot;
}

graphics::RPlot RandomForestClassifier::plot_decision_regions(const std::string& x_feature,
                                                              const std::string& y_feature, std::size_t grid_resolution,
                                                              std::optional<std::array<double, 4>> limits) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("RandomForestClassifier::plot_decision_regions: model must have exactly 2 "
                                    "predictors");
    std::size_t xi = 2, yi = 2;
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_names_[j] == x_feature) xi = j;
        if (predictor_names_[j] == y_feature) yi = j;
    }
    if (xi == 2 || yi == 2 || xi == yi)
        throw std::invalid_argument("RandomForestClassifier::plot_decision_regions: x_feature/y_feature must match "
                                    "the model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1]
                                    + ")");
    const graphics::detail::TextArray features(predictor_names_), labels(classes_);
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_RandomForestClassifier_plot_decision_regions(model_.get(), xi, yi,
        features.data(), labels.data(), grid_resolution, limits ? limits->data() : nullptr, builder.c()));
    return plot;
}


graphics::RPlot RandomForestClassifier::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout RandomForestClassifier::plot_diagnostics() const {
  auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
  confusion.title("Training confusion matrix");
  return graphics::diagnostic_panels({confusion, plot_feature_importance()});
}

}  // namespace datamunge::stats
