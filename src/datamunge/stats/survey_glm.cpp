/// @file survey_glm.cpp
/// @brief Design-based GLMs (wrapper over the C API in survey_glm.h).

#include <datamunge/stats/survey_glm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/survey_glm.h>

#include <memory>

namespace datamunge::stats {

SurveyGlmFit fit_survey_glm(const SurveyDesign& design, const linalg::DenseMatrix<double>& x,
                            const std::vector<double>& y, const SurveyGlmOptions& options) {
    const datamunge_stats_SurveyDesign d{design.weights.data(),         design.weights.size(),
                                         design.strata.data(),          design.strata.size(),
                                         design.clusters.data(),        design.clusters.size(),
                                         design.population_psus.data(), design.population_psus.size(),
                                         static_cast<datamunge_stats_LonelyPsu>(design.lonely_psu),
                                         design.confidence};
    const auto domain_size = options.domain.size();
    std::unique_ptr<bool[]> domain(domain_size ? new bool[domain_size] : nullptr);
    for (std::size_t i = 0; i < domain_size; ++i)
        domain[i] = options.domain[i];
    const datamunge_stats_SurveyGlmOptions o{static_cast<datamunge_stats_SurveyGlmFamily>(options.family),
                                             domain.get(), domain_size, options.max_iterations, options.tolerance};
    datamunge_stats_SurveyGlmFit c{};
    base::check(datamunge_stats_fit_survey_glm(&d, datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols()),
                                               y.data(), y.size(), &o, &c));
    SurveyGlmFit fit;
    const auto p = c.p;
    fit.coefficients.assign(c.coefficients, c.coefficients + p);
    fit.standard_errors.assign(c.standard_errors, c.standard_errors + p);
    fit.covariance = linalg::DenseMatrix<double>(p, p, std::vector<double>(c.covariance, c.covariance + p * p));
    fit.t_values.assign(c.t_values, c.t_values + p);
    fit.p_values.assign(c.p_values, c.p_values + p);
    fit.lower.assign(c.lower, c.lower + p);
    fit.upper.assign(c.upper, c.upper + p);
    fit.model_standard_errors.assign(c.model_standard_errors, c.model_standard_errors + p);
    fit.design_effects.assign(c.design_effects, c.design_effects + p);
    fit.fitted.assign(c.fitted, c.fitted + c.n);
    fit.df_residual = c.df_residual;
    fit.iterations = c.iterations;
    fit.converged = c.converged != 0;
    datamunge_stats_SurveyGlmFit_clear(&c);
    return fit;
}

SurveyGlmWald survey_glm_wald_test(const SurveyGlmFit& fit, const std::vector<std::size_t>& indices) {
    datamunge_stats_SurveyGlmWald w{};
    base::check(datamunge_stats_survey_glm_wald_test(
        fit.coefficients.data(), fit.coefficients.size(),
        datamunge_cmat_f64_of(fit.covariance.data().data(), fit.covariance.rows(), fit.covariance.cols()),
        fit.df_residual, indices.data(), indices.size(), &w));
    return {w.chi_square, w.statistic, w.df1, w.df2, w.p_value};
}

} // namespace datamunge::stats
