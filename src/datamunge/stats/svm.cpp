/// @file svm.cpp
/// @brief Formula and report adapters for the native one-vs-one SVM.

#include <datamunge/stats/svm.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/stats/classifier_plots.hpp>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

/// @brief Helpers for borrowing design arrays and formatting reports.
namespace {

/// @brief Formats a finite or special statistic for summary().
/// @param v Value.
/// @param precision Fixed decimal places (default four).
/// @return Formatted number.
std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    if (std::isinf(v)) return v > 0 ? "Inf" : "-Inf";
    std::ostringstream oss;
    const double mag = std::fabs(v);
    if (v != 0.0 && (mag >= 1e6 || mag < 1e-4)) {
        oss << std::scientific << std::setprecision(3) << v;
    } else {
        oss << std::fixed << std::setprecision(precision) << v;
    }
    return oss.str();
}

/// @brief Display spelling for a kernel.
/// @param kernel Kernel enum.
/// @return Static string, or unknown for an invalid enum.
const char* kernel_name(SVMKernel kernel) {
    switch (kernel) {
        case SVMKernel::Linear: return "linear";
        case SVMKernel::Polynomial: return "polynomial";
        case SVMKernel::Radial: return "radial";
        case SVMKernel::Sigmoid: return "sigmoid";
    }
    return "unknown";
}

/// @brief Borrows the resolved row-major design.
datamunge_cmat_f64 input_view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Borrows a row-major output.
datamunge_mat_f64 output_view(linalg::DenseMatrix<double>& x) {
    return datamunge_mat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Finds a fitted class index or returns the class count for an unseen label.
std::size_t class_id(const std::vector<std::string>& classes, const std::string& label) {
    const auto it = std::lower_bound(classes.begin(), classes.end(), label);
    return it != classes.end() && *it == label ? static_cast<std::size_t>(it - classes.begin()) : classes.size();
}

} // namespace

SVM::SVM(const dstruct::DataFrame& data, const std::string& formula, SVMOptions options) : formula_(formula) {
    fit(data, std::move(options));
}

void SVM::fit(const dstruct::DataFrame& data, SVMOptions options) {
    const datamunge_stats_SVMOptions controls{static_cast<int>(options.kernel), options.cost, options.gamma,
        options.coef0, options.degree, options.tolerance, options.max_passes, options.scale};
    base::check(datamunge_stats_SVMOptions_check(&controls));
    options_ = options;
    design_ = formula_.resolve(data, ResponseKind::Categorical);

    auto cd = design_.build_classification_matrix(data);
    observations_ = cd.X.rows();
    predictor_names_ = design_.coefficient_names;
    training_labels_ = std::move(cd.labels);
    training_rows_ = std::move(cd.used_row_indices);
    classes_ = training_labels_;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());
    std::vector<std::size_t> y;
    y.reserve(training_labels_.size());
    for (const auto& label : training_labels_) y.push_back(class_id(classes_, label));

    datamunge_stats_SVM* model = nullptr;
    base::check(datamunge_stats_SVM_fit(input_view(cd.X), datamunge_cvec_sz_of(y.data(), y.size()),
        classes_.size(), &controls, &model));
    native_.reset(model, datamunge_stats_SVM_free);
    const auto fit = datamunge_stats_SVM_training(native_.get());
    fitted_classes_.reserve(fit.fitted.size);
    for (std::size_t i = 0; i < fit.fitted.size; ++i) fitted_classes_.push_back(classes_[fit.fitted.data[i]]);
}

linalg::DenseMatrix<double> SVM::kernel_matrix() const {
    linalg::DenseMatrix<double> out(observations_, observations_, 0.0);
    base::check(datamunge_stats_SVM_kernel_matrix(native_.get(), output_view(out)));
    return out;
}

double SVM::training_accuracy() const { return datamunge_stats_SVM_training_accuracy(native_.get()); }

linalg::DenseMatrix<double> SVM::confusion_matrix() const {
    linalg::DenseMatrix<double> out(classes_.size(), classes_.size(), 0.0);
    base::check(datamunge_stats_SVM_confusion_matrix(native_.get(), output_view(out)));
    return out;
}

std::size_t SVM::num_support_vectors() const {
    return datamunge_stats_SVM_training(native_.get()).support_count;
}

std::vector<std::size_t> SVM::support_vectors_per_class() const {
    const auto support = datamunge_stats_SVM_training(native_.get()).support_per_class;
    return {support.data, support.data + support.size};
}

std::string SVM::summary() const {
    std::ostringstream out;
    out << "Call:\nsvm(formula = " << formula_.text() << ", kernel = \"" << kernel_name(options_.kernel)
        << "\", cost = " << format_stat(options_.cost) << ")\n\n";

    out << "Parameters:\n";
    out << "   SVM-Type: C-classification (one-vs-one)\n";
    out << " SVM-Kernel: " << kernel_name(options_.kernel) << "\n";
    out << "       cost: " << format_stat(options_.cost) << "\n";
    out << "      gamma: " << format_stat(datamunge_stats_SVM_training(native_.get()).gamma) << "\n";
    if (options_.kernel == SVMKernel::Polynomial || options_.kernel == SVMKernel::Sigmoid)
        out << "     coef.0: " << format_stat(options_.coef0) << "\n";
    if (options_.kernel == SVMKernel::Polynomial) out << "     degree: " << options_.degree << "\n";
    out << "\n";

    const auto per_class = support_vectors_per_class();
    out << "Number of Support Vectors: " << num_support_vectors() << "\n(";
    for (const auto count : per_class) out << " " << count;
    out << " )\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Training accuracy: " << format_stat(training_accuracy() * 100.0, 2) << "%  (" << observations_
        << " observations)\n";

    return out.str();
}

void SVM::print_summary(std::ostream& os) const { os << summary(); }

void SVM::print_summary() const { print_summary(std::cout); }

std::vector<std::string> SVM::predict(const dstruct::DataFrame& newdata) const {
    return predict_detail(newdata).class_label;
}

SVMPrediction SVM::predict_detail(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "SVM::predict");
    const auto dm = design_.build_matrix(newdata, false);
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> votes(dm.X.rows(), k, 0.0);
    std::vector<std::size_t> labels(dm.X.rows());
    base::check(datamunge_stats_SVM_predict(native_.get(), input_view(dm.X), datamunge_vec_sz_of(labels.data(), labels.size()),
        output_view(votes), {}));
    SVMPrediction result;
    result.class_label.resize(newdata.nrows());
    result.votes.resize(newdata.nrows());
    for (std::size_t i = 0; i < labels.size(); ++i) {
        const std::size_t row = dm.used_row_indices[i];
        result.class_label[row] = classes_[labels[i]];
        const double* first = votes.data().data() + i * k;
        result.votes[row].assign(first, first + k);
    }
    return result;
}

linalg::DenseMatrix<double> SVM::decision_function(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "SVM::decision_function");
    const auto dm = design_.build_matrix(newdata, false);
    const std::size_t pairs = datamunge_stats_SVM_training(native_.get()).pair_count;
    linalg::DenseMatrix<double> margins(dm.X.rows(), pairs, 0.0);
    base::check(datamunge_stats_SVM_predict(native_.get(), input_view(dm.X), {}, {}, output_view(margins)));
    linalg::DenseMatrix<double> out(newdata.nrows(), pairs, std::numeric_limits<double>::quiet_NaN());
    for (std::size_t i = 0; i < dm.X.rows(); ++i)
        std::copy_n(margins.data().data() + i * pairs, pairs, out.data().data() + dm.used_row_indices[i] * pairs);
    return out;
}

dstruct::DataFrame SVM::diagnostics() const {
    std::vector<std::string> positive, negative;
    std::vector<double> observations, support, bias, norm, hinge, primal, dual, gap, equality, kkt, sweeps;
    const std::size_t pairs = datamunge_stats_SVM_training(native_.get()).pair_count;
    for (std::size_t i = 0; i < pairs; ++i) {
        datamunge_stats_SVMPair p{};
        base::check(datamunge_stats_SVM_pair(native_.get(), i, &p));
        positive.push_back(classes_[p.positive_class]); negative.push_back(classes_[p.negative_class]);
        observations.push_back(p.observations); support.push_back(p.support_count);
        bias.push_back(p.bias); norm.push_back(p.norm_squared); hinge.push_back(p.hinge_loss);
        primal.push_back(p.primal); dual.push_back(p.dual); gap.push_back(p.gap);
        equality.push_back(p.equality_residual); kkt.push_back(p.max_kkt_violation); sweeps.push_back(p.sweeps);
    }
    dstruct::DataFrame out;
    out.add_column("positive_class", positive); out.add_column("negative_class", negative);
    out.add_column("observations", observations); out.add_column("support_vectors", support);
    out.add_column("bias", bias); out.add_column("norm_squared", norm); out.add_column("hinge_loss", hinge);
    out.add_column("primal", primal); out.add_column("dual", dual); out.add_column("gap", gap);
    out.add_column("equality_residual", equality); out.add_column("max_kkt_violation", kkt);
    out.add_column("sweeps", sweeps);
    return out;
}

dstruct::DataFrame SVM::training_details() const {
    std::vector<std::string> positive, negative, labels;
    std::vector<double> rows, signs, alpha, decision, margin, slack;
    const std::size_t pairs = datamunge_stats_SVM_training(native_.get()).pair_count;
    for (std::size_t i = 0; i < pairs; ++i) {
        datamunge_stats_SVMPair p{};
        base::check(datamunge_stats_SVM_pair(native_.get(), i, &p));
        for (std::size_t j = 0; j < p.observations; ++j) {
            datamunge_stats_SVMPairRow row{};
            base::check(datamunge_stats_SVM_pair_row(native_.get(), i, j, &row));
            positive.push_back(classes_[p.positive_class]); negative.push_back(classes_[p.negative_class]);
            labels.push_back(classes_[row.label]); rows.push_back(training_rows_[row.row]); signs.push_back(row.sign);
            alpha.push_back(row.alpha); decision.push_back(row.decision); margin.push_back(row.margin); slack.push_back(row.slack);
        }
    }
    dstruct::DataFrame out;
    out.add_column("positive_class", positive); out.add_column("negative_class", negative);
    out.add_column("row", rows); out.add_column("label", labels); out.add_column("y", signs);
    out.add_column("alpha", alpha); out.add_column("decision", decision);
    out.add_column("margin", margin); out.add_column("slack", slack);
    return out;
}

double SVM::error(const dstruct::DataFrame& data) const {
    if (!data.has_column(design_.response_name)) throw std::invalid_argument("SVM::error: missing response");
    const auto predicted = predict_detail(data);
    std::vector<std::size_t> actual(data.nrows(), SIZE_MAX), guess(data.nrows(), SIZE_MAX);
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        const auto label = data.optional_string_at(design_.response_name, i);
        if (label) actual[i] = class_id(classes_, *label);
        if (!predicted.votes[i].empty()) guess[i] = class_id(classes_, predicted.class_label[i]);
    }
    double out = 0.0;
    base::check(datamunge_stats_SVM_error(datamunge_cvec_sz_of(actual.data(), actual.size()),
        datamunge_cvec_sz_of(guess.data(), guess.size()), &out));
    return out;
}

graphics::RPlot SVM::plot_decision_regions(const std::string& x_feature, const std::string& y_feature,
    std::size_t grid_resolution, std::optional<std::array<double,4>> limits) const {
    if (predictor_names_.size() != 2 || x_feature == y_feature)
        throw std::invalid_argument("SVM::plot_decision_regions: two distinct numeric predictors required");
    const auto first = predictor_names_.begin(), end = predictor_names_.end();
    const auto x = std::find(first, end, x_feature), y = std::find(first, end, y_feature);
    if (x == end || y == end || !design_.categorical_levels.empty())
        throw std::invalid_argument("SVM::plot_decision_regions: names must match the two numeric predictors");
    const graphics::detail::TextArray names(predictor_names_), labels(classes_);
    auto plot = graphics::RPlot::create();
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_SVM_plot_decision_regions(native_.get(), static_cast<std::size_t>(x - first),
        static_cast<std::size_t>(y - first), names.data(), labels.data(), grid_resolution,
        limits ? limits->data() : nullptr, builder.c()));
    return plot;
}

graphics::RLayout SVM::plot_diagnostics() const {
    auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
    confusion.title("Training confusion matrix");
    return graphics::diagnostic_panels({confusion});
}

} // namespace datamunge::stats
