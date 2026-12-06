/// @file mlp_classifier.cpp
/// @brief DataFrame and compatibility-stream adapters for the native MLP.

#include <datamunge/stats/mlp_classifier.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/classifier_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers for borrowing the resolved design and preserving seeded C++ draws.
namespace {

/// @brief Formats a summary statistic or a NaN like the original reports.
/// @param v Statistic.
/// @param precision Decimal places.
/// @return Owned formatted text.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Borrows resolved predictors in row-major order.
/// @param x Design matrix.
/// @return View valid while x lives.
datamunge_cmat_f64 matrix_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Maps strings to sorted fitted labels; an unseen label counts as a mismatch.
/// @param classes Sorted training labels.
/// @param y Strings to encode in row order.
/// @return Class indices or the class count for unseen labels.
std::vector<std::size_t> encode(const std::vector<std::string>& classes, const std::vector<std::string>& y) {
    std::vector<std::size_t> out;
    out.reserve(y.size());
    for (const auto& value : y) {
        const auto it = std::lower_bound(classes.begin(), classes.end(), value);
        out.push_back(it != classes.end() && *it == value ? static_cast<std::size_t>(it - classes.begin()) : classes.size());
    }
    return out;
}

/// @brief Maps the legacy string control to its native activation.
/// @param activation Legacy option.
/// @return Native activation, or an invalid sentinel for validation.
datamunge_stats_MLPActivation activation_code(const std::string& activation) {
    if (activation == "relu") return DATAMUNGE_STATS_MLP_RELU;
    if (activation == "tanh") return DATAMUNGE_STATS_MLP_TANH;
    if (activation == "sigmoid") return DATAMUNGE_STATS_MLP_SIGMOID;
    return static_cast<datamunge_stats_MLPActivation>(3);
}

/// @brief Draws all weights of a layer with a fresh legacy normal distribution.
/// @param user Shared MT19937-64 engine.
/// @param deviation Initial standard deviation.
/// @param weights Layer weights in row-major order.
/// @param count Length of weights.
/// @return Status carrying any callback exception.
datamunge_status initialize(void* user, double deviation, double* weights, std::size_t count) noexcept {
    return base::guard([&] {
        auto& engine = *static_cast<std::mt19937_64*>(user);
        std::normal_distribution<double> dist(0.0, deviation);
        for (std::size_t i = 0; i < count; ++i) weights[i] = dist(engine);
    });
}

/// @brief Preserves the legacy C++ standard library's epoch permutation.
/// @param user Shared MT19937-64 engine.
/// @param rows Row order from the preceding epoch.
/// @param count Number of retained rows.
/// @return Status carrying any callback exception.
datamunge_status shuffle(void* user, std::size_t* rows, std::size_t count) noexcept {
    return base::guard([&] {
        std::shuffle(rows, rows + count, *static_cast<std::mt19937_64*>(user));
    });
}

} // namespace

MLPClassifier::MLPClassifier(const dstruct::DataFrame& data, const std::string& formula, MLPClassifierOptions options)
    : formula_(formula), options_(std::move(options)) {
    fit(data);
}

void MLPClassifier::fit(const dstruct::DataFrame& data) {
    const datamunge_stats_MLPClassifierOptions controls{
        datamunge_cvec_sz_of(options_.hidden_layer_sizes.data(), options_.hidden_layer_sizes.size()),
        activation_code(options_.activation), options_.learning_rate, options_.max_epochs, options_.batch_size,
        options_.l2, options_.seed, options_.standardize};
    base::check(datamunge_stats_MLPClassifierOptions_check(&controls));
    design_ = formula_.resolve(data, ResponseKind::Categorical);
    auto cd = design_.build_classification_matrix(data);
    predictor_names_ = design_.coefficient_names;
    observations_ = cd.X.rows();
    training_labels_ = std::move(cd.labels);
    classes_ = training_labels_;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    const auto target = encode(classes_, training_labels_);
    std::mt19937_64 engine(options_.seed);
    const datamunge_stats_MLPRandom random{&engine, initialize, shuffle};
    datamunge_stats_MLPClassifier* model = nullptr;
    base::check(datamunge_stats_MLPClassifier_fit(matrix_view(cd.X), datamunge_cvec_sz_of(target.data(), target.size()),
        classes_.size(), &controls, &random, &model));
    native_.reset(model, datamunge_stats_MLPClassifier_free);
    const auto fit = datamunge_stats_MLPClassifier_training(native_.get());
    loss_curve_.assign(fit.loss.data, fit.loss.data + fit.loss.size);
    fitted_classes_.reserve(fit.fitted.size);
    for (std::size_t i = 0; i < fit.fitted.size; ++i) fitted_classes_.push_back(classes_[fit.fitted.data[i]]);
    converged_ = fit.converged != 0;
}

std::vector<std::size_t> MLPClassifier::architecture() const {
    const auto units = datamunge_stats_MLPClassifier_training(native_.get()).architecture;
    return {units.data, units.data + units.size};
}

std::size_t MLPClassifier::n_parameters() const {
    return datamunge_stats_MLPClassifier_training(native_.get()).parameters;
}

double MLPClassifier::training_accuracy() const {
    return datamunge_stats_MLPClassifier_training_accuracy(native_.get());
}

linalg::DenseMatrix<double> MLPClassifier::confusion_matrix() const {
    const auto counts = datamunge_stats_MLPClassifier_training(native_.get()).confusion;
    return {counts.rows, counts.cols, std::vector<double>(counts.data, counts.data + counts.rows * counts.cols)};
}

MLPClassifierPrediction MLPClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "MLPClassifier::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> probabilities(dm.X.rows(), k, 0.0);
    std::vector<std::size_t> labels(dm.X.rows());
    base::check(datamunge_stats_MLPClassifier_predict(native_.get(), matrix_view(dm.X),
        datamunge_mat_f64_of(probabilities.data().data(), probabilities.rows(), k),
        datamunge_vec_sz_of(labels.data(), labels.size())));
    MLPClassifierPrediction result;
    result.class_label.resize(newdata.nrows());
    result.probabilities.resize(newdata.nrows());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const std::size_t row = dm.used_row_indices[i];
        result.class_label[row] = classes_[labels[i]];
        const double* first = probabilities.data().data() + i * k;
        result.probabilities[row].assign(first, first + k);
    }
    return result;
}

std::vector<std::string> MLPClassifier::predict(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "MLPClassifier::predict");
    const auto dm = design_.build_matrix(newdata, /*require_response=*/false);
    std::vector<std::size_t> labels(dm.X.rows());
    base::check(datamunge_stats_MLPClassifier_predict(native_.get(), matrix_view(dm.X), {},
        datamunge_vec_sz_of(labels.data(), labels.size())));
    std::vector<std::string> out(newdata.nrows());
    for (std::size_t i = 0; i < labels.size(); ++i) out[dm.used_row_indices[i]] = classes_[labels[i]];
    return out;
}

double MLPClassifier::accuracy(const dstruct::DataFrame& newdata) const {
    const auto cd = design_.build_classification_matrix(newdata);
    const auto labels = encode(classes_, cd.labels);
    double out = 0.0;
    base::check(datamunge_stats_MLPClassifier_accuracy(native_.get(), matrix_view(cd.X),
        datamunge_cvec_sz_of(labels.data(), labels.size()), &out));
    return out;
}

std::string MLPClassifier::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void MLPClassifier::print_summary() const { print_summary(std::cout); }

void MLPClassifier::print_summary(std::ostream& os) const {
    os << "Multi-Layer Perceptron Classifier\n";
    os << "Formula: " << formula_.text() << "\n";
    os << "Architecture: ";
    const auto arch = architecture();
    for (std::size_t i = 0; i < arch.size(); ++i) os << (i ? " -> " : "") << arch[i];
    os << " (" << options_.activation << " hidden, softmax output)\n";
    os << "Trainable parameters: " << n_parameters() << ", observations: " << observations_ << "\n";
    os << "Epochs: " << options_.max_epochs << ", learning rate: " << format_stat(options_.learning_rate);
    if (options_.l2 > 0.0) os << ", L2: " << format_stat(options_.l2);
    os << "\n";
    if (!loss_curve_.empty())
        os << "Final training cross-entropy: " << format_stat(loss_curve_.back()) << "\n";
    os << "Training accuracy: " << format_stat(training_accuracy()) << "\n";
}

graphics::RPlot MLPClassifier::plot_decision_regions(const std::string& x_feature, const std::string& y_feature,
                                                     std::size_t grid_resolution) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("MLPClassifier::plot_decision_regions: model must have exactly 2 predictors");
    const auto begin = predictor_names_.begin(), end = predictor_names_.end();
    const auto xi = std::find(begin, end, x_feature), yi = std::find(begin, end, y_feature);
    if (xi == end || yi == end)
        throw std::invalid_argument("MLPClassifier::plot_decision_regions: x_feature/y_feature must match the "
                                    "model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1] + ")");
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    const graphics::detail::TextArray labels(classes_);
    base::check(datamunge_stats_MLPClassifier_plot_regions(native_.get(), static_cast<std::size_t>(xi - begin),
        static_cast<std::size_t>(yi - begin), grid_resolution, base::text(x_feature), base::text(y_feature),
        labels.data(), builder.c()));
    return plot;
}

graphics::RPlot MLPClassifier::plot_loss_curve() const {
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_MLPClassifier_plot_loss(native_.get(), builder.c()));
    return plot;
}

graphics::RLayout MLPClassifier::plot_diagnostics() const {
    auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
    confusion.title("Training confusion matrix");
    return graphics::diagnostic_panels({confusion, plot_loss_curve()});
}

} // namespace datamunge::stats
