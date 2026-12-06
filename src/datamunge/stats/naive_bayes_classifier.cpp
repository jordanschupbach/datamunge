/// @file naive_bayes_classifier.cpp
/// @brief Formula, DataFrame and rendering adapters for native naïve Bayes.

#include <datamunge/stats/naive_bayes_classifier.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/classifier_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Text and row adaptation shared by the wrapper methods.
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

/// @brief Returns the sorted label's index, or classes.size() if absent.
std::size_t class_index(const std::vector<std::string>& classes, const std::string& label) {
    const auto pos = std::lower_bound(classes.begin(), classes.end(), label);
    return pos != classes.end() && *pos == label ? static_cast<std::size_t>(pos - classes.begin()) : classes.size();
}

/// @brief Raw plot columns borrowed by the native coordinate callback.
struct PlotColumns {
    const dstruct::DataFrame& data; ///< Data to plot.
    const std::string& x;          ///< Horizontal column.
    const std::string& y;          ///< Vertical column.
};

/// @brief Supplies requested raw coordinates, propagating DataFrame errors across C.
datamunge_status coordinates(std::size_t row, void* user, double* x, double* y, bool* present) noexcept {
    return base::guard([&] {
        const auto& source = *static_cast<PlotColumns*>(user);
        const auto a = source.data.optional_double_at(source.x, row);
        const auto b = source.data.optional_double_at(source.y, row);
        *present = a && b;
        if (*present) {
            *x = *a;
            *y = *b;
        }
    });
}

} // namespace

NaiveBayesClassifier::NaiveBayesClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                           NaiveBayesClassifierOptions options)
    : formula_(formula), options_(std::move(options)) {
    fit(data);
}

std::vector<std::size_t> NaiveBayesClassifier::filter_complete_rows(const dstruct::DataFrame& frame,
                                                                    bool require_response) const {
    std::vector<std::size_t> kept;
    for (std::size_t row = 0; row < frame.nrows(); ++row) {
        bool ok = !require_response || frame.optional_string_at(design_.response_name, row).has_value();
        for (std::size_t j = 0; ok && j < predictor_names_.size(); ++j)
            ok = predictor_is_categorical_[j] ? frame.optional_string_at(predictor_names_[j], row).has_value()
                                              : frame.optional_double_at(predictor_names_[j], row).has_value();
        if (ok) kept.push_back(row);
    }
    return kept;
}

void NaiveBayesClassifier::encode_row(const dstruct::DataFrame& frame, std::size_t row, std::span<double> x) const {
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_is_categorical_[j]) {
            const auto  value  = *frame.optional_string_at(predictor_names_[j], row);
            const auto& levels = levels_[j];
            const auto  it     = std::lower_bound(levels.begin(), levels.end(), value);
            if (it == levels.end() || *it != value)
                throw std::invalid_argument("NaiveBayesClassifier: level '" + value + "' of " + predictor_names_[j]
                                            + " was not seen in training");
            x[j] = static_cast<double>(it - levels.begin());
        } else {
            x[j] = *frame.optional_double_at(predictor_names_[j], row);
        }
    }
}

void NaiveBayesClassifier::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_NaiveBayesClassifierOptions controls{
        options_.laplace_smoothing, options_.var_smoothing, base::cview(options_.priors)};
    base::check(datamunge_stats_NaiveBayesClassifierOptions_check(&controls));
    design_ = formula_.resolve(data, ResponseKind::Categorical);

    std::set<std::string> seen;
    std::vector<std::size_t> level_counts;
    for (const auto& col : design_.columns) {
        if (col.kind != ResolvedColumnKind::Numeric && col.kind != ResolvedColumnKind::CategoricalDummy)
            throw std::invalid_argument("NaiveBayesClassifier: formula terms must be plain column references (no "
                                        "functions, interactions, or transforms)");
        if (!seen.insert(col.source_column).second) continue;
        const bool categorical = col.kind == ResolvedColumnKind::CategoricalDummy;
        predictor_names_.push_back(col.source_column);
        predictor_is_categorical_.push_back(categorical);
        levels_.push_back(categorical ? design_.categorical_levels.at(col.source_column) : std::vector<std::string>{});
        level_counts.push_back(levels_.back().size());
    }
    if (predictor_names_.empty()) throw std::invalid_argument("NaiveBayesClassifier: at least one predictor is required");
    const auto kept = filter_complete_rows(data, true);
    if (kept.empty())
        throw std::runtime_error("NaiveBayesClassifier: no complete rows remain after dropping missing values");
    observations_ = kept.size();
    const std::size_t p = predictor_names_.size();
    linalg::DenseMatrix<double> x(kept.size(), p, 0.0);
    training_labels_.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        training_labels_.push_back(*data.optional_string_at(design_.response_name, kept[i]));
        encode_row(data, kept[i], {x.data().data() + i * p, p});
    }
    classes_ = training_labels_;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    if (classes_.size() < 2)
        throw std::invalid_argument("NaiveBayesClassifier: response must have at least 2 distinct classes, found "
                                    + std::to_string(classes_.size()));
    std::vector<std::size_t> y;
    y.reserve(kept.size());
    for (const auto& label : training_labels_) y.push_back(class_index(classes_, label));

    datamunge_stats_NaiveBayesClassifier* model = nullptr;
    base::check(datamunge_stats_NaiveBayesClassifier_fit(datamunge_cmat_f64_of(x.data().data(), kept.size(), p),
        datamunge_cvec_sz_of(y.data(), y.size()), datamunge_cvec_sz_of(level_counts.data(), p),
        classes_.size(), &controls, &model));
    native_.reset(model, datamunge_stats_NaiveBayesClassifier_free);
    const auto fit = datamunge_stats_NaiveBayesClassifier_training(native_.get());
    class_priors_.assign(fit.priors.data, fit.priors.data + fit.priors.size);
    variance_floor_ = fit.variance_floor;
    fitted_classes_.reserve(kept.size());
    loo_fitted_classes_.reserve(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) {
        fitted_classes_.push_back(classes_[fit.fitted.data[i]]);
        loo_fitted_classes_.push_back(classes_[fit.loo_fitted.data[i]]);
    }
}

double NaiveBayesClassifier::training_accuracy() const {
    return datamunge_stats_NaiveBayesClassifier_accuracy(native_.get(), 0);
}

double NaiveBayesClassifier::loo_accuracy() const {
    return datamunge_stats_NaiveBayesClassifier_accuracy(native_.get(), 1);
}

linalg::DenseMatrix<double> NaiveBayesClassifier::confusion_matrix() const {
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> counts(k, k, 0.0);
    base::check(datamunge_stats_NaiveBayesClassifier_confusion_matrix(native_.get(),
        datamunge_mat_f64_of(counts.data().data(), k, k)));
    return counts;
}

datamunge_stats_NaiveBayesParameter NaiveBayesClassifier::parameter(
    std::size_t feature, std::size_t label, std::size_t level) const {
    datamunge_stats_NaiveBayesParameter result{};
    base::check(datamunge_stats_NaiveBayesClassifier_parameter(native_.get(), feature, label, level, &result));
    return result;
}

dstruct::DataFrame NaiveBayesClassifier::gaussian_frame() const {
    std::vector<std::string> predictor, cls;
    std::vector<double> count, mean, sd;
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_is_categorical_[j]) continue;
        for (std::size_t k = 0; k < classes_.size(); ++k) {
            const auto gaussian = parameter(j, k);
            predictor.push_back(predictor_names_[j]);
            cls.push_back(classes_[k]);
            count.push_back(gaussian.count);
            mean.push_back(gaussian.mean);
            sd.push_back(gaussian.sd);
        }
    }
    dstruct::DataFrame frame;
    frame.add_column("predictor", predictor);
    frame.add_column("class", cls);
    frame.add_column("n", count);
    frame.add_column("mean", mean);
    frame.add_column("sd", sd);
    return frame;
}

dstruct::DataFrame NaiveBayesClassifier::categorical_frame() const {
    std::vector<std::string> predictor, cls, level;
    std::vector<double> count, prob;
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (!predictor_is_categorical_[j]) continue;
        for (std::size_t k = 0; k < classes_.size(); ++k)
            for (std::size_t l = 0; l < levels_[j].size(); ++l) {
                const auto category = parameter(j, k, l);
                predictor.push_back(predictor_names_[j]);
                cls.push_back(classes_[k]);
                level.push_back(levels_[j][l]);
                count.push_back(category.count);
                prob.push_back(category.probability);
            }
    }
    dstruct::DataFrame frame;
    frame.add_column("predictor", predictor);
    frame.add_column("class", cls);
    frame.add_column("level", level);
    frame.add_column("count", count);
    frame.add_column("probability", prob);
    return frame;
}

dstruct::DataFrame NaiveBayesClassifier::posterior_terms(const dstruct::DataFrame& newdata, std::size_t row) const {
    design_.validate_categorical_levels(newdata, "NaiveBayesClassifier::posterior_terms");
    const auto kept = filter_complete_rows(newdata, false);
    if (std::find(kept.begin(), kept.end(), row) == kept.end())
        throw std::invalid_argument("NaiveBayesClassifier::posterior_terms: the row has a missing predictor");
    std::vector<double> x(predictor_names_.size());
    encode_row(newdata, row, x);
    std::vector<std::string> terms{"log prior"};
    for (const auto& predictor : predictor_names_) terms.push_back("log p(" + predictor + " | class)");
    terms.push_back("log joint");
    terms.push_back("posterior");
    const std::size_t k = classes_.size(), rows = terms.size();
    std::vector<double> values(k * rows);
    base::check(datamunge_stats_NaiveBayesClassifier_posterior_terms(native_.get(), base::cview(x),
        {values.data(), rows, k, 1, static_cast<std::ptrdiff_t>(rows)}));
    dstruct::DataFrame frame;
    frame.add_column("term", terms);
    for (std::size_t c = 0; c < k; ++c) {
        const auto first = values.begin() + static_cast<std::ptrdiff_t>(c * rows);
        frame.add_column(classes_[c], std::vector<double>(first, first + static_cast<std::ptrdiff_t>(rows)));
    }
    return frame;
}

std::string NaiveBayesClassifier::summary() const {
    std::ostringstream out;
    out << "Call:\nnaiveBayes(formula = " << formula_.text() << ")\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Class priors:\n";
    for (std::size_t k = 0; k < classes_.size(); ++k)
        out << "  " << classes_[k] << ": " << format_stat(class_priors_[k], 4) << "\n";

    out << "\nPredictors:\n";
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_is_categorical_[j]) {
            const auto& levels = levels_[j];
            out << "  " << predictor_names_[j] << " (categorical, levels: ";
            for (const auto& l : levels) out << l << " ";
            out << ")\n";
            for (std::size_t k = 0; k < classes_.size(); ++k) {
               out << "    " << classes_[k] << ": ";
                for (std::size_t l = 0; l < levels.size(); ++l)
                   out << levels[l] << "=" << format_stat(parameter(j, k, l).probability, 3) << " ";
               out << "\n";
            }
        } else {
            out << "  " << predictor_names_[j] << " (numeric, mean [sd] per class): ";
            for (std::size_t k = 0; k < classes_.size(); ++k) {
                const auto gaussian = parameter(j, k);
               out << classes_[k] << "=" << format_stat(gaussian.mean, 3) << " ["
                    << format_stat(gaussian.sd, 3) << "] ";
            }
            out << "\n";
        }
    }

    out << "\nTraining accuracy: " << format_stat(training_accuracy() * 100.0, 2)
        << "%, leave-one-out accuracy: " << format_stat(loo_accuracy() * 100.0, 2) << "%  (" << observations_
        << " observations)\n";

    return out.str();
}

void NaiveBayesClassifier::print_summary(std::ostream& os) const { os << summary(); }

void NaiveBayesClassifier::print_summary() const { print_summary(std::cout); }

std::vector<std::string> NaiveBayesClassifier::predict(const dstruct::DataFrame& newdata) const {
    return predict_detail(newdata).class_label;
}

NaiveBayesClassifierPrediction NaiveBayesClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "NaiveBayesClassifier::predict");
    NaiveBayesClassifierPrediction result;
    result.class_label.resize(newdata.nrows());
    result.probability.resize(newdata.nrows());
    const auto kept = filter_complete_rows(newdata, false);
    const std::size_t p = predictor_names_.size(), k = classes_.size();
    linalg::DenseMatrix<double> x(kept.size(), p, 0.0);
    linalg::DenseMatrix<double> probabilities(kept.size(), k, 0.0);
    std::vector<std::size_t> labels(kept.size());
    for (std::size_t i = 0; i < kept.size(); ++i) encode_row(newdata, kept[i], {x.data().data() + i * p, p});
    base::check(datamunge_stats_NaiveBayesClassifier_predict(native_.get(), datamunge_cmat_f64_of(x.data().data(), kept.size(), p),
        datamunge_mat_f64_of(probabilities.data().data(), kept.size(), k), datamunge_vec_sz_of(labels.data(), labels.size())));
    for (std::size_t i = 0; i < kept.size(); ++i) {
        result.class_label[kept[i]] = classes_[labels[i]];
        const auto* first = probabilities.data().data() + i * k;
        result.probability[kept[i]].assign(first, first + k);
    }
    return result;
}

graphics::RPlot NaiveBayesClassifier::plot_classification(const dstruct::DataFrame& data,
                                                          const std::string& x_feature,
                                                          const std::string& y_feature) const {
    const auto predictions = predict(data);
    std::vector<std::size_t> actual(data.nrows(), SIZE_MAX), predicted(data.nrows(), SIZE_MAX);
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        const auto label = data.optional_string_at(design_.response_name, i);
        if (label) actual[i] = class_index(classes_, *label);
        if (!predictions[i].empty()) predicted[i] = class_index(classes_, predictions[i]);
    }
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray labels(classes_);
    PlotColumns source{data, x_feature, y_feature};
    const datamunge_stats_NaiveBayesScatter input{datamunge_cvec_sz_of(actual.data(), actual.size()),
        datamunge_cvec_sz_of(predicted.data(), predicted.size()), labels.data(), classes_.size(), coordinates,
        &source, base::text(x_feature), base::text(y_feature)};
    base::check(datamunge_stats_NaiveBayesClassifier_plot_classification(&input, builder.c()));
    return plot;
}

graphics::RPlot NaiveBayesClassifier::plot_decision_regions(const std::string& x_feature, const std::string& y_feature,
                                                            std::size_t grid_resolution,
                                                            std::optional<std::array<double, 4>> limits) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("NaiveBayesClassifier::plot_decision_regions: model must have exactly 2 predictors");
    const auto begin = predictor_names_.begin(), end = predictor_names_.end();
    const auto x = std::find(begin, end, x_feature), y = std::find(begin, end, y_feature);
    if (x == end || y == end || x == y)
        throw std::invalid_argument("NaiveBayesClassifier::plot_decision_regions: x_feature/y_feature must match the "
                                    "model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1] + ")");
    const graphics::detail::TextArray names(predictor_names_), labels(classes_);
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_NaiveBayesClassifier_plot_decision_regions(native_.get(), static_cast<std::size_t>(x - begin),
        static_cast<std::size_t>(y - begin), names.data(), labels.data(), grid_resolution,
        limits ? limits->data() : nullptr, builder.c()));
    return plot;
}

graphics::RLayout NaiveBayesClassifier::plot_diagnostics() const {
    auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
    confusion.title("Training confusion matrix");
    return graphics::diagnostic_panels({confusion});
}

} // namespace datamunge::stats
