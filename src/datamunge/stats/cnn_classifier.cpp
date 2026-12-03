/// @file cnn_classifier.cpp
/// @brief C++ wrapper over the C convolutional classifier (datamunge/stats/cnn_classifier.h);
///        class labels, accuracy, confusion matrix and summaries stay C++.
#include <datamunge/stats/cnn_classifier.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/cnn_classifier.h>

#include "../plot/detail/builder.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

namespace {

std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64{m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief C options of the C++ options.
datamunge_stats_CNNClassifierOptions c_options(const CNNClassifierOptions& o) {
    return {o.n_filters, o.kernel_size, o.pool_size, o.dense_hidden, o.learning_rate,
            o.max_epochs, o.batch_size, o.l2, o.seed};
}

/// @brief Copies a rows x cols row-major C array into a matrix.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows, cols, 0.0);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

} // namespace

CNNClassifier::CNNClassifier(const std::vector<linalg::DenseMatrix<double>>& images,
                             const std::vector<std::string>& labels, CNNClassifierOptions options)
    : options_(options) {
    const auto o = c_options(options_);
    base::check(datamunge_stats_cnn_classifier_check(images.size(), labels.size(), &o));
    training_labels_ = labels;
    fit(images);
}

std::size_t CNNClassifier::n_parameters() const {
    std::size_t total = filters_.size() * options_.kernel_size * options_.kernel_size + conv_bias_.size();
    total += W1_.rows() * W1_.cols() + b1_.size();
    total += W2_.rows() * W2_.cols() + b2_.size();
    return total;
}

namespace {
/// @brief C view of the parameters of a classifier.
template <class Filters>
datamunge_stats_CNNClassifierModel model_of(const Filters& filters, std::vector<double>& gathered,
                                            const std::vector<double>& conv_bias, const linalg::DenseMatrix<double>& W1,
                                            const std::vector<double>& b1, const linalg::DenseMatrix<double>& W2,
                                            const std::vector<double>& b2, std::size_t k, std::size_t pool,
                                            std::size_t height, std::size_t width, std::size_t conv_h,
                                            std::size_t conv_w, std::size_t pool_h, std::size_t pool_w,
                                            std::size_t flat_dim) {
    gathered.clear();
    for (const auto& f : filters)
        gathered.insert(gathered.end(), f.data().begin(), f.data().end());
    return {filters.size(), k, pool, height, width, conv_h, conv_w, pool_h, pool_w, flat_dim, W1.rows(), W2.rows(),
            gathered.data(), const_cast<double*>(conv_bias.data()), const_cast<double*>(W1.data().data()),
            const_cast<double*>(b1.data()), const_cast<double*>(W2.data().data()), const_cast<double*>(b2.data())};
}
} // namespace

std::vector<double> CNNClassifier::forward_probs(const linalg::DenseMatrix<double>& image) const {
    std::vector<double> gathered;
    const auto m = model_of(filters_, gathered, conv_bias_, W1_, b1_, W2_, b2_, options_.kernel_size,
                            options_.pool_size, height_, width_, conv_h_, conv_w_, pool_h_, pool_w_, flat_dim_);
    std::vector<double> probs(classes_.size());
    base::check(datamunge_stats_cnn_classifier_forward(&m, cview(image), probs.data()));
    return probs;
}

void CNNClassifier::fit(const std::vector<linalg::DenseMatrix<double>>& images) {
    const std::size_t n = images.size();
    std::vector<std::string> classes;
    for (const auto& label : training_labels_)
        if (std::find(classes.begin(), classes.end(), label) == classes.end()) classes.push_back(label);
    std::sort(classes.begin(), classes.end());
    std::vector<std::size_t> target(n);
    for (std::size_t i = 0; i < n; ++i)
        target[i] = static_cast<std::size_t>(
            std::lower_bound(classes.begin(), classes.end(), training_labels_[i]) - classes.begin());
    std::vector<datamunge_cmat_f64> views;
    views.reserve(n);
    for (const auto& im : images) views.push_back(cview(im));
    const auto o = c_options(options_);
    struct Guard {
        datamunge_stats_CNNClassifierResult r{};
        ~Guard() { datamunge_stats_CNNClassifierResult_free(&r); }
    } g;
    base::check(datamunge_stats_cnn_classifier_fit(views.data(), n, target.data(), classes.size(), &o, &g.r));
    const auto& m = g.r.model;
    const std::size_t k = m.kernel_size, F = m.n_filters, Hh = m.dense_hidden, K = m.n_classes;
    std::vector<linalg::DenseMatrix<double>> filters;
    for (std::size_t f = 0; f < F; ++f) filters.push_back(matrix(m.filters + f * k * k, k, k));
    std::vector<std::string> fitted(n);
    for (std::size_t i = 0; i < n; ++i) fitted[i] = classes[g.r.fitted[i]];
    height_ = m.height;
    width_ = m.width;
    conv_h_ = m.conv_h;
    conv_w_ = m.conv_w;
    pool_h_ = m.pool_h;
    pool_w_ = m.pool_w;
    flat_dim_ = m.flat_dim;
    observations_ = n;
    classes_ = std::move(classes);
    filters_ = std::move(filters);
    conv_bias_.assign(m.conv_bias, m.conv_bias + F);
    W1_ = matrix(m.w1, Hh, m.flat_dim);
    b1_.assign(m.b1, m.b1 + Hh);
    W2_ = matrix(m.w2, K, Hh);
    b2_.assign(m.b2, m.b2 + K);
    loss_curve_.assign(g.r.loss_curve, g.r.loss_curve + g.r.epochs);
    fitted_classes_ = std::move(fitted);
}

double CNNClassifier::training_accuracy() const {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < fitted_classes_.size(); ++i)
        if (fitted_classes_[i] == training_labels_[i]) ++correct;
    return fitted_classes_.empty() ? 0.0 : static_cast<double>(correct) / static_cast<double>(fitted_classes_.size());
}

linalg::DenseMatrix<double> CNNClassifier::confusion_matrix() const {
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> matrix(k, k, 0.0);
    for (std::size_t i = 0; i < training_labels_.size(); ++i) {
        const auto a = std::lower_bound(classes_.begin(), classes_.end(), training_labels_[i]);
        const auto pidx = std::lower_bound(classes_.begin(), classes_.end(), fitted_classes_[i]);
        matrix(static_cast<std::size_t>(a - classes_.begin()), static_cast<std::size_t>(pidx - classes_.begin())) +=
            1.0;
    }
    return matrix;
}

CNNClassifierPrediction CNNClassifier::predict_detail(const std::vector<linalg::DenseMatrix<double>>& images) const {
    CNNClassifierPrediction result;
    result.class_label.reserve(images.size());
    result.probabilities.reserve(images.size());
    std::vector<double> gathered;
    const auto m = model_of(filters_, gathered, conv_bias_, W1_, b1_, W2_, b2_, options_.kernel_size,
                            options_.pool_size, height_, width_, conv_h_, conv_w_, pool_h_, pool_w_, flat_dim_);
    for (const auto& img : images) {
        std::vector<double> probs(classes_.size());
        base::check(datamunge_stats_cnn_classifier_forward(&m, cview(img), probs.data()));
        const auto best = static_cast<std::size_t>(std::max_element(probs.begin(), probs.end()) - probs.begin());
        result.class_label.push_back(classes_[best]);
        result.probabilities.push_back(std::move(probs));
    }
    return result;
}

std::vector<std::string> CNNClassifier::predict(const std::vector<linalg::DenseMatrix<double>>& images) const {
    return predict_detail(images).class_label;
}

double CNNClassifier::accuracy(const std::vector<linalg::DenseMatrix<double>>& images,
                               const std::vector<std::string>& labels) const {
    const auto preds = predict(images);
    std::size_t correct = 0;
    for (std::size_t i = 0; i < preds.size(); ++i)
        if (preds[i] == labels[i]) ++correct;
    return preds.empty() ? 0.0 : static_cast<double>(correct) / static_cast<double>(preds.size());
}

linalg::DenseMatrix<double> CNNClassifier::relevance(const linalg::DenseMatrix<double>& image,
                                                     int target_class) const {
    std::vector<double> gathered;
    const auto m = model_of(filters_, gathered, conv_bias_, W1_, b1_, W2_, b2_, options_.kernel_size,
                            options_.pool_size, height_, width_, conv_h_, conv_w_, pool_h_, pool_w_, flat_dim_);
    linalg::DenseMatrix<double> R_input(height_, width_, 0.0);
    base::check(datamunge_stats_cnn_classifier_relevance(
        &m, cview(image), target_class,
        datamunge_mat_f64{R_input.data().data(), height_, width_, static_cast<std::ptrdiff_t>(width_), 1}));
    return R_input;
}

std::string CNNClassifier::summary() const {
    std::ostringstream oss;
    print_summary(oss);
    return oss.str();
}

void CNNClassifier::print_summary() const { print_summary(std::cout); }

void CNNClassifier::print_summary(std::ostream& os) const {
    os << "Convolutional Neural Network Classifier\n";
    os << "Input: " << height_ << "x" << width_ << " grayscale, " << observations_ << " images, " << classes_.size()
       << " classes\n";
    os << "Architecture: conv(" << options_.n_filters << " x " << options_.kernel_size << "x" << options_.kernel_size
       << ") -> relu -> maxpool(" << options_.pool_size << ") -> flatten(" << flat_dim_ << ") -> dense("
       << options_.dense_hidden << ") -> softmax(" << classes_.size() << ")\n";
    os << "Trainable parameters: " << n_parameters() << "\n";
    os << "Epochs: " << options_.max_epochs << ", learning rate: " << format_stat(options_.learning_rate) << "\n";
    if (!loss_curve_.empty()) os << "Final training cross-entropy: " << format_stat(loss_curve_.back()) << "\n";
    os << "Training accuracy: " << format_stat(training_accuracy()) << "\n";
}

graphics::RPlot CNNClassifier::plot_loss_curve() const {
    graphics::RPlot plot;
    graphics::detail::Builder b(plot);
    base::check(datamunge_stats_cnn_classifier_plot_loss(b.c(), loss_curve_.data(), loss_curve_.size()));
    return plot;
}

} // namespace datamunge::stats
