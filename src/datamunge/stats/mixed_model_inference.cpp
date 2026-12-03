/// @file mixed_model_inference.cpp
/// @brief Satterthwaite and Kenward–Roger contrast tests (wrapper over
///        datamunge/stats/mixed_model_inference.h).

#include <datamunge/stats/mixed_model_inference.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/mixed_model_inference.h>

#include <vector>

namespace datamunge::stats {
/// @brief C view helpers.
namespace {

/// @brief Read-only C view of a row-major matrix.
datamunge_cmat_f64 cmat(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

} // namespace

MixedModelContrastTest mixed_model_contrast_test(const VarianceComponentsFit& fit,
    const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
    const std::vector<linalg::DenseMatrix<double>>& random_designs, const linalg::DenseMatrix<double>& contrast,
    MixedModelDF method, const std::vector<double>& null_value) {
    std::vector<std::size_t> effect_sizes;
    effect_sizes.reserve(fit.effects.size());
    for (const auto& e : fit.effects) effect_sizes.push_back(e.size());
    std::vector<datamunge_cmat_f64> randoms;
    randoms.reserve(random_designs.size());
    for (const auto& z : random_designs) randoms.push_back(cmat(z));
    const datamunge_stats_MixedModelFitView view{fit.coefficients.data(), fit.coefficients.size(), fit.fitted.size(),
        fit.variances.data(), fit.variances.size(), effect_sizes.data(), effect_sizes.size(), fit.residual_variance,
        static_cast<int>(fit.status), fit.reml ? 1 : 0};
    datamunge_stats_MixedModelContrastTest r{};
    const auto st = datamunge_stats_mixed_model_contrast_test(&view, cmat(design), response.data(), response.size(),
        randoms.data(), randoms.size(), cmat(contrast), static_cast<int>(method), null_value.data(), null_value.size(), &r);
    const base::CBuffer<double> owned(r.covariance);
    base::check(st);
    return {linalg::DenseMatrix<double>(r.p, r.p, std::vector<double>(r.covariance, r.covariance + r.p * r.p)),
        r.statistic, r.numerator_df, r.denominator_df, r.scale, r.p_value};
}

} // namespace datamunge::stats
