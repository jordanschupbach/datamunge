/// @file variance_components.cpp
/// @brief Gaussian variance-components models (wrapper over the C API in variance_components.h).

#include <datamunge/stats/variance_components.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/variance_components.h>

namespace datamunge::stats {

namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief C views of the random designs.
std::vector<datamunge_cmat_f64> cviews(const std::vector<linalg::DenseMatrix<double>>& designs) {
    std::vector<datamunge_cmat_f64> views;
    views.reserve(designs.size());
    for (const auto& z : designs)
        views.push_back(cview(z));
    return views;
}

} // namespace

std::vector<double> VarianceComponentsFit::predict(const linalg::DenseMatrix<double>& fixed_design,
    const std::vector<linalg::DenseMatrix<double>>& random_designs) const {
    std::vector<const double*> effect_data;
    std::vector<std::size_t> effect_counts;
    for (const auto& e : effects) {
        effect_data.push_back(e.data());
        effect_counts.push_back(e.size());
    }
    const auto views = cviews(random_designs);
    std::vector<double> result(fixed_design.rows());
    base::check(datamunge_stats_variance_components_predict(coefficients.data(), coefficients.size(),
                                                            effect_data.data(), effect_counts.data(), effects.size(),
                                                            cview(fixed_design), views.data(), views.size(),
                                                            result.data()));
    return result;
}

VarianceComponentsFit fit_variance_components(const linalg::DenseMatrix<double>& fixed_design,
    const std::vector<double>& response, const std::vector<linalg::DenseMatrix<double>>& random_designs,
    const VarianceComponentsOptions& options) {
    const datamunge_stats_VarianceComponentsOptions o{options.reml ? 1 : 0, options.max_iterations,
                                                      options.tolerance};
    const auto views = cviews(random_designs);
    datamunge_stats_VarianceComponentsFit c{};
    base::check(datamunge_stats_fit_variance_components(cview(fixed_design), response.data(), response.size(),
                                                        views.data(), views.size(), &o, &c));
    VarianceComponentsFit result{std::vector<double>(c.coefficients, c.coefficients + c.p),
                                 linalg::DenseMatrix<double>(c.p, c.p),
                                 std::vector<double>(c.variances, c.variances + c.blocks),
                                 c.residual_variance,
                                 {},
                                 std::vector<double>(c.fitted, c.fitted + c.n),
                                 c.log_likelihood,
                                 static_cast<VarianceComponentsStatus>(c.status),
                                 c.reml != 0};
    std::copy(c.covariance, c.covariance + c.p * c.p, result.covariance.data().begin());
    for (std::size_t b = 0; b < c.blocks; ++b)
        result.effects.emplace_back(c.effects[b], c.effects[b] + c.effect_counts[b]);
    datamunge_stats_VarianceComponentsFit_clear(&c);
    return result;
}

} // namespace datamunge::stats
