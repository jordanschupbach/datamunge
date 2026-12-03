/// @file mmrm.cpp
/// @brief Mixed models for repeated measures (wrapper over mmrm.h).

#include <datamunge/stats/mmrm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/mmrm.h>

#include <algorithm>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ MMRM types.
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts and releases a C fit.
/// @param c C fit (cleared on return).
/// @return The C++ fit.
MMRMFit convert(datamunge_stats_MMRMFit& c) {
    struct Release {
        datamunge_stats_MMRMFit* f;
        ~Release() { datamunge_stats_MMRMFit_clear(f); }
    } release{&c};
    MMRMFit result{{}, linalg::DenseMatrix<double>(c.p, c.p), {}, linalg::DenseMatrix<double>(c.q, c.q), {},
        0, static_cast<MMRMStatus>(c.status)};
    result.coefficients.assign(c.coefficients, c.coefficients + c.p);
    std::copy(c.covariance, c.covariance + c.p * c.p, result.covariance.data().begin());
    result.visit_levels.assign(c.visit_levels, c.visit_levels + c.q);
    std::copy(c.visit_covariance, c.visit_covariance + c.q * c.q, result.visit_covariance.data().begin());
    result.fitted.assign(c.fitted, c.fitted + c.n);
    result.log_likelihood = c.log_likelihood;
    return result;
}

/// @brief C controls from the C++ options.
datamunge_stats_MMRMOptions coptions(const MMRMOptions& options) {
    return {options.reml ? 1 : 0, options.max_iterations, options.tolerance};
}

} // namespace

std::vector<double> MMRMFit::predict(const linalg::DenseMatrix<double>& design) const {
    std::vector<double> predictions(design.rows());
    base::check(datamunge_stats_mmrm_predict(coefficients.data(), coefficients.size(), cview(design),
                                             predictions.data()));
    return predictions;
}

MMRMFit fit_mmrm(const linalg::DenseMatrix<double>& design, const std::vector<double>& response,
    const std::vector<std::size_t>& subject, const std::vector<std::size_t>& visit, const MMRMOptions& options) {
    const auto o = coptions(options);
    datamunge_stats_MMRMFit c{};
    base::check(datamunge_stats_fit_mmrm(cview(design), response.data(), response.size(), subject.data(),
                                         subject.size(), visit.data(), visit.size(), &o, &c));
    return convert(c);
}

MMRMFit fit_mmrm(const std::vector<double>& response, const std::vector<std::size_t>& subject,
    const std::vector<std::size_t>& visit, const MMRMOptions& options) {
    const auto o = coptions(options);
    datamunge_stats_MMRMFit c{};
    base::check(datamunge_stats_fit_mmrm_means(response.data(), response.size(), subject.data(), subject.size(),
                                               visit.data(), visit.size(), &o, &c));
    return convert(c);
}

} // namespace datamunge::stats
