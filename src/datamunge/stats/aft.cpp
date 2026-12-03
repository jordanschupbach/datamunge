/// @file aft.cpp
/// @brief Parametric accelerated failure time models (wrapper over aft.h).

#include <datamunge/stats/aft.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/aft.h>

#include <algorithm>

namespace datamunge::stats {

double AftFit::predict_quantile(const std::vector<double>& covariates, double p) const {
    double out = 0;
    base::check(datamunge_stats_aft_predict_quantile(static_cast<datamunge_stats_AftDistribution>(distribution),
                                                     coefficients.data(), coefficients.size(), scale,
                                                     covariates.data(), covariates.size(), p, &out));
    return out;
}

double AftFit::predict_survival(double time, const std::vector<double>& covariates) const {
    double out = 0;
    base::check(datamunge_stats_aft_predict_survival(static_cast<datamunge_stats_AftDistribution>(distribution),
                                                     coefficients.data(), coefficients.size(), scale, time,
                                                     covariates.data(), covariates.size(), &out));
    return out;
}

AftFit fit_aft(const std::vector<CensoredTime>& times, const linalg::DenseMatrix<double>& covariates,
               const AftOptions& options) {
    std::vector<datamunge_stats_CensoredTime> c(times.size());
    for (std::size_t i = 0; i < times.size(); ++i)
        c[i] = {times[i].lower, times[i].upper};
    const datamunge_stats_AftOptions o{static_cast<datamunge_stats_AftDistribution>(options.distribution),
                                       options.confidence, options.max_iterations, options.tolerance};
    datamunge_stats_AftFit f{};
    base::check(datamunge_stats_fit_aft(
        c.data(), c.size(), datamunge_cmat_f64_of(covariates.data().data(), covariates.rows(), covariates.cols()), &o,
        &f));
    struct Release {
        datamunge_stats_AftFit* f;
        ~Release() { datamunge_stats_AftFit_clear(f); }
    } release{&f};
    const std::size_t q = f.coefficient_count, p = f.degrees_of_freedom, m = f.covariance_size;
    AftFit fit;
    fit.distribution = static_cast<AftDistribution>(f.distribution);
    fit.coefficients.assign(f.coefficients, f.coefficients + q);
    fit.standard_errors.assign(f.standard_errors, f.standard_errors + q);
    fit.scale = f.scale;
    fit.log_scale_standard_error = f.log_scale_standard_error;
    fit.covariance = linalg::DenseMatrix<double>(m, m);
    std::copy(f.covariance, f.covariance + m * m, fit.covariance.data().begin());
    fit.time_ratios.assign(f.time_ratios, f.time_ratios + p);
    fit.time_ratio_lower.assign(f.time_ratio_lower, f.time_ratio_lower + p);
    fit.time_ratio_upper.assign(f.time_ratio_upper, f.time_ratio_upper + p);
    fit.log_likelihood = f.log_likelihood;
    fit.null_log_likelihood = f.null_log_likelihood;
    fit.chi_square = f.chi_square;
    fit.degrees_of_freedom = p;
    fit.p_value = f.p_value;
    fit.iterations = f.iterations;
    fit.converged = f.converged != 0;
    return fit;
}

} // namespace datamunge::stats
