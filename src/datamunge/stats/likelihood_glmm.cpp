/// @file likelihood_glmm.cpp
/// @brief Adaptive group integrals and their derivatives for a single Gaussian random intercept.

#include <datamunge/stats/likelihood_glmm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/likelihood_glmm.h>

#include <cstring>

namespace datamunge::stats {
namespace {

/// @brief Owns a C fit for the duration of the copy into the C++ result.
struct FitOwner {
    datamunge_stats_LikelihoodGLMMFit fit{};
    ~FitOwner() { datamunge_stats_LikelihoodGLMMFit_free(&fit); }
};

} // namespace

std::vector<double> LikelihoodGLMMFit::predict(const linalg::DenseMatrix<double>& design,
    const std::vector<std::size_t>& groups, const std::vector<double>& offset) const {
    std::vector<double> result(design.rows());
    base::check(datamunge_stats_likelihood_glmm_predict(
        static_cast<datamunge_stats_GLMMFamily>(family), coefficients.data(), coefficients.size(),
        group_levels.data(), group_levels.size(), group_modes.data(), group_modes.size(), design.data().data(),
        design.rows(), design.cols(), groups.data(), groups.size(), offset.data(), offset.size(), result.data()));
    return result;
}

LikelihoodGLMMFit fit_likelihood_glmm(const linalg::DenseMatrix<double>& design,
    const std::vector<std::size_t>& counts, const std::vector<std::size_t>& groups, const LikelihoodGLMMOptions& options) {
    const datamunge_stats_LikelihoodGLMMOptions c{static_cast<datamunge_stats_GLMMFamily>(options.family),
                                                  options.quadrature_points,
                                                  options.trials.data(),
                                                  options.trials.size(),
                                                  options.offset.data(),
                                                  options.offset.size(),
                                                  options.max_iterations,
                                                  options.tolerance};
    FitOwner owner;
    base::check(datamunge_stats_fit_likelihood_glmm(design.data().data(), design.rows(), design.cols(), counts.data(),
                                                    counts.size(), groups.data(), groups.size(), &c, &owner.fit));
    const auto& f = owner.fit;
    LikelihoodGLMMFit result{static_cast<GLMMFamily>(f.family),
                             std::vector<double>(f.coefficients, f.coefficients + f.ncoefficients),
                             f.random_intercept_sd,
                             std::vector<std::size_t>(f.group_levels, f.group_levels + f.ngroups),
                             std::vector<double>(f.group_modes, f.group_modes + f.ngroups),
                             std::vector<double>(f.fitted, f.fitted + f.nfitted),
                             f.log_likelihood,
                             {},
                             static_cast<LikelihoodGLMMStatus>(f.status)};
    if (f.covariance_dim != 0) {
        result.covariance = linalg::DenseMatrix<double>(f.covariance_dim, f.covariance_dim);
        std::memcpy(result.covariance.data().data(), f.covariance, f.covariance_dim * f.covariance_dim * sizeof(double));
    }
    return result;
}

} // namespace datamunge::stats
