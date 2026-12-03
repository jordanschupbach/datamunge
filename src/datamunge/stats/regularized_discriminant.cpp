/// @file regularized_discriminant.cpp
/// @brief Regularized discriminant analysis (wrapper over the C API in regularized_discriminant.h).

#include <datamunge/stats/regularized_discriminant.hpp>

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Releases a heap-allocated C fit.
void release(datamunge_stats_RegularizedDiscriminantFit* fit) {
    datamunge_stats_RegularizedDiscriminantFit_clear(fit);
    delete fit;
}

} // namespace

DiscriminantPrediction RegularizedDiscriminantFit::predict(const linalg::DenseMatrix<double>& predictors) const {
    if (!fit_)
        throw std::invalid_argument("discriminant analysis: incompatible prediction rows");
    const auto n = predictors.rows();
    // Validate before allocating the posterior (the C call repeats these checks).
    if (predictors.cols() != fit_->p)
        throw std::invalid_argument("discriminant analysis: incompatible prediction rows");
    if (fit_->classes > 0 && n > (static_cast<std::size_t>(PTRDIFF_MAX) / sizeof(long double)) / fit_->classes) {
        base::check(datamunge_stats_RegularizedDiscriminantFit_predict(fit_.get(), cview(predictors), nullptr,
                                                                       datamunge_mat_f64_of(nullptr, 0, 0)));
    }
    std::vector<std::size_t> index(n);
    DiscriminantPrediction result{{}, linalg::DenseMatrix<double>(n, fit_->classes)};
    base::check(datamunge_stats_RegularizedDiscriminantFit_predict(
        fit_.get(), cview(predictors), index.data(),
        datamunge_mat_f64_of(result.posterior.data().data(), n, fit_->classes)));
    result.class_label.reserve(n);
    for (const auto k : index)
        result.class_label.push_back(classes_[k]);
    return result;
}

RegularizedDiscriminantFit fit_regularized_discriminant(const linalg::DenseMatrix<double>& predictors,
    const std::vector<std::string>& labels, const RegularizedDiscriminantOptions& options) {
    std::vector<datamunge_text> texts;
    texts.reserve(labels.size());
    for (const auto& label : labels)
        texts.push_back({label.data(), label.size()});
    datamunge_stats_RegularizedDiscriminantOptions copt{
        options.pooling, options.shrinkage, static_cast<datamunge_stats_DiscriminantCovariance>(options.normalization),
        options.priors.data(), options.priors.size()};
    std::shared_ptr<datamunge_stats_RegularizedDiscriminantFit> fit(new datamunge_stats_RegularizedDiscriminantFit{},
                                                                    release);
    base::check(datamunge_stats_fit_regularized_discriminant(cview(predictors), texts.data(), texts.size(), &copt,
                                                             fit.get()));
    const auto classes = fit->classes, p = fit->p;
    RegularizedDiscriminantFit result;
    result.classes_.reserve(classes);
    for (std::size_t k = 0; k < classes; ++k)
        result.classes_.emplace_back(fit->labels[k], fit->label_sizes[k]);
    result.priors_.assign(fit->priors, fit->priors + classes);
    result.means_ = linalg::DenseMatrix<double>(classes, p);
    std::copy(fit->means, fit->means + classes * p, result.means_.data().begin());
    result.covariances_.reserve(classes);
    for (std::size_t k = 0; k < classes; ++k) {
        auto& c = result.covariances_.emplace_back(p, p);
        std::copy(fit->covariances + k * p * p, fit->covariances + (k + 1) * p * p, c.data().begin());
    }
    result.fit_ = std::move(fit);
    return result;
}

RegularizedDiscriminantFit fit_quadratic_discriminant(const linalg::DenseMatrix<double>& predictors,
    const std::vector<std::string>& labels, const std::vector<double>& priors) {
    return fit_regularized_discriminant(predictors,labels,{.priors=priors});
}

} // namespace datamunge::stats
