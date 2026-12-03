/// @file meta_analysis.cpp
/// @brief Inverse-variance pooling and heterogeneity statistics (wrapper over the C API in meta_analysis.h).
#include <datamunge/stats/meta_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/meta_analysis.h>

namespace datamunge::stats {

namespace {

/// @brief Converts random-effects options to C.
/// @param o The options.
/// @return The C options.
datamunge_stats_RandomEffectsOptions to_c(const RandomEffectsOptions& o) {
    return {static_cast<int>(o.estimator), o.confidence, static_cast<int>(o.inference), o.t_prediction ? 1 : 0,
            o.max_iterations, o.tolerance};
}

/// @brief Copies n doubles into a vector.
/// @param p Data (may be null when n is 0).
/// @param n Count.
/// @return The vector.
std::vector<double> vec(const double* p, std::size_t n) { return n ? std::vector<double>(p, p + n) : std::vector<double>(); }

/// @brief Moves a C meta-analysis into C++ and releases it.
/// @param c The C result (cleared on return).
/// @return The result.
MetaAnalysis take(datamunge_stats_MetaAnalysis& c) {
    struct Release {
        datamunge_stats_MetaAnalysis* p;
        ~Release() { datamunge_stats_MetaAnalysis_clear(p); }
    } release{&c};
    MetaAnalysis m;
    m.k = c.k;
    m.estimate = c.estimate;
    m.standard_error = c.standard_error;
    m.statistic = c.statistic;
    m.p_value = c.p_value;
    m.df = c.df;
    m.variance_scale = c.variance_scale;
    m.lower = c.lower;
    m.upper = c.upper;
    m.weights = vec(c.weights, c.k);
    m.q = c.q;
    m.q_df = c.q_df;
    m.q_p_value = c.q_p_value;
    m.i2 = c.i2;
    m.h2 = c.h2;
    m.tau2 = c.tau2;
    m.tau = c.tau;
    m.tau2_lower = c.tau2_lower;
    m.tau2_upper = c.tau2_upper;
    m.prediction_lower = c.prediction_lower;
    m.prediction_upper = c.prediction_upper;
    m.iterations = c.iterations;
    m.converged = c.converged != 0;
    return m;
}

} // namespace

MetaAnalysis common_effect_meta(const std::vector<double>& effects, const std::vector<double>& variances,
                                double confidence) {
    datamunge_stats_MetaAnalysis c{};
    base::check(datamunge_stats_common_effect_meta(effects.data(), effects.size(), variances.data(), variances.size(),
                                                   confidence, &c));
    return take(c);
}

MetaAnalysis random_effects_meta(const std::vector<double>& effects, const std::vector<double>& variances,
                                 const RandomEffectsOptions& options) {
    const auto o = to_c(options);
    datamunge_stats_MetaAnalysis c{};
    base::check(datamunge_stats_random_effects_meta(effects.data(), effects.size(), variances.data(), variances.size(),
                                                    &o, &c));
    return take(c);
}

MetaRegression meta_regression(const std::vector<double>& effects, const std::vector<double>& variances,
                               const linalg::DenseMatrix<double>& moderators, const MetaRegressionOptions& options) {
    const datamunge_stats_MetaRegressionOptions o{to_c(options.model), options.influence ? 1 : 0};
    datamunge_stats_MetaRegression c{};
    base::check(datamunge_stats_meta_regression(
        effects.data(), effects.size(), variances.data(), variances.size(),
        datamunge_cmat_f64_of(moderators.data().data(), moderators.rows(), moderators.cols()), &o, &c));
    struct Release {
        datamunge_stats_MetaRegression* p;
        ~Release() { datamunge_stats_MetaRegression_clear(p); }
    } release{&c};
    const std::size_t k = c.k, p = c.p;
    MetaRegression r;
    r.k = k;
    r.p = p;
    r.coefficients = vec(c.coefficients, p);
    r.standard_errors = vec(c.standard_errors, p);
    r.statistics = vec(c.statistics, p);
    r.p_values = vec(c.p_values, p);
    r.lower = vec(c.lower, p);
    r.upper = vec(c.upper, p);
    r.covariance = linalg::DenseMatrix<double>(p, p, vec(c.covariance, p * p));
    r.df = c.df;
    r.variance_scale = c.variance_scale;
    r.qm = c.qm;
    r.qm_df = c.qm_df;
    r.qm_p_value = c.qm_p_value;
    r.qe = c.qe;
    r.qe_df = c.qe_df;
    r.qe_p_value = c.qe_p_value;
    r.tau2 = c.tau2;
    r.tau2_lower = c.tau2_lower;
    r.tau2_upper = c.tau2_upper;
    r.i2 = c.i2;
    r.h2 = c.h2;
    r.r2 = c.r2;
    r.fitted = vec(c.fitted, k);
    r.residuals = vec(c.residuals, k);
    r.weights = vec(c.weights, k);
    r.iterations = c.iterations;
    r.converged = c.converged != 0;
    const auto& ci = c.influence;
    if (ci.count > 0) {
        MetaInfluence& inf = r.influence;
        const std::size_t n = ci.count;
        inf.hat = vec(ci.hat, n);
        inf.weight = vec(ci.weight, n);
        inf.standardized_residuals = vec(ci.standardized_residuals, n);
        inf.studentized_residuals = vec(ci.studentized_residuals, n);
        inf.dffits = vec(ci.dffits, n);
        inf.cooks_distance = vec(ci.cooks_distance, n);
        inf.covariance_ratio = vec(ci.covariance_ratio, n);
        inf.tau2_deleted = vec(ci.tau2_deleted, n);
        inf.qe_deleted = vec(ci.qe_deleted, n);
        inf.dfbetas.reserve(n);
        inf.influential.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            inf.dfbetas.push_back(vec(ci.dfbetas + i * ci.p, ci.p));
            inf.influential.push_back(ci.influential[i] != 0);
        }
    }
    return r;
}

EggerTest egger_test(const std::vector<double>& effects, const std::vector<double>& variances,
                     const EggerOptions& options) {
    const datamunge_stats_EggerOptions o{static_cast<int>(options.predictor), static_cast<int>(options.model),
                                         options.sample_sizes.data(), options.sample_sizes.size(),
                                         options.inverse_variance_weights ? 1 : 0, to_c(options.random_effects)};
    datamunge_stats_EggerTest e{};
    base::check(datamunge_stats_egger_test(effects.data(), effects.size(), variances.data(), variances.size(), &o, &e));
    EggerTest out;
    out.slope = e.slope;
    out.slope_se = e.slope_se;
    out.statistic = e.statistic;
    out.df = e.df;
    out.p_value = e.p_value;
    out.limit_estimate = e.limit_estimate;
    out.limit_se = e.limit_se;
    out.limit_lower = e.limit_lower;
    out.limit_upper = e.limit_upper;
    out.dispersion = e.dispersion;
    out.tau2 = e.tau2;
    return out;
}

} // namespace datamunge::stats
