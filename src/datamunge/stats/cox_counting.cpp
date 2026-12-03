/// @file cox_counting.cpp
/// @brief C++ wrappers over the C API in cox_counting.h.

#include <datamunge/stats/cox_counting.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/cox_counting.h>

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace datamunge::stats {

static_assert(sizeof(CountingRecord) == sizeof(datamunge_stats_CountingRecord));
static_assert(offsetof(CountingRecord, start) == offsetof(datamunge_stats_CountingRecord, start));
static_assert(offsetof(CountingRecord, stop) == offsetof(datamunge_stats_CountingRecord, stop));
static_assert(offsetof(CountingRecord, event) == offsetof(datamunge_stats_CountingRecord, event));
static_assert(sizeof(ChiSquareTest) == sizeof(datamunge_stats_ChiSquareTest));
static_assert(offsetof(ChiSquareTest, statistic) == offsetof(datamunge_stats_ChiSquareTest, statistic));
static_assert(offsetof(ChiSquareTest, degrees_of_freedom) ==
              offsetof(datamunge_stats_ChiSquareTest, degrees_of_freedom));
static_assert(offsetof(ChiSquareTest, p_value) == offsetof(datamunge_stats_ChiSquareTest, p_value));
static_assert(static_cast<int>(TimeTransform::km) == DATAMUNGE_STATS_TIME_TRANSFORM_KM);
static_assert(static_cast<int>(TimeTransform::rank) == DATAMUNGE_STATS_TIME_TRANSFORM_RANK);
static_assert(static_cast<int>(TimeTransform::identity) == DATAMUNGE_STATS_TIME_TRANSFORM_IDENTITY);
static_assert(static_cast<int>(TimeTransform::log) == DATAMUNGE_STATS_TIME_TRANSFORM_LOG);

/// @brief Conversions between the C and C++ records.
namespace {

/// @brief C view of the records (layout-identical).
const datamunge_stats_CountingRecord* c_view(const std::vector<CountingRecord>& v) noexcept {
    return reinterpret_cast<const datamunge_stats_CountingRecord*>(v.data());
}

/// @brief Read-only row-major view of a dense matrix.
datamunge_cmat_f64 c_view(const linalg::DenseMatrix<double>& m) noexcept {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief C options viewing the C++ options.
datamunge_stats_CoxCountingOptions c_options(const CoxCountingOptions& o) noexcept {
    datamunge_stats_CoxCountingOptions c;
    c.ties = static_cast<datamunge_stats_CoxTies>(o.ties);
    c.max_iterations = o.max_iterations;
    c.tolerance = o.tolerance;
    c.strata = o.strata.data();
    c.n_strata = o.strata.size();
    c.clusters = o.clusters.data();
    c.n_clusters = o.clusters.size();
    return c;
}

/// @brief Copy of a C chi-square test.
ChiSquareTest from_c(const datamunge_stats_ChiSquareTest& t) noexcept {
    return {t.statistic, t.degrees_of_freedom, t.p_value};
}

/// @brief p x p matrix from a row-major C array.
linalg::DenseMatrix<double> matrix(const double* data, std::size_t rows, std::size_t cols) {
    linalg::DenseMatrix<double> m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

/// @brief Read-only C view of a C++ fit (the C side never writes through it).
struct FitView {
    std::vector<datamunge_stats_CoxBaseline> baselines; ///< Baseline views.
    datamunge_stats_CoxCountingFit fit{};               ///< The view.

    /// @brief Views @p f.
    /// @param f Fit to view.
    explicit FitView(const CoxCountingFit& f) {
        baselines.reserve(f.baselines.size());
        for (const auto& b : f.baselines)
            baselines.push_back({b.stratum, b.event_times.size(), const_cast<double*>(b.event_times.data()),
                                 const_cast<double*>(b.cumulative_hazard.data())});
        fit.p = f.coefficients.size();
        fit.coefficients = const_cast<double*>(f.coefficients.data());
        fit.reference = const_cast<double*>(f.reference.data());
        fit.n_baselines = baselines.size();
        fit.baselines = baselines.data();
    }
};

} // namespace

double CoxCountingFit::predict_survival(double time, const std::vector<double>& covariates, int stratum) const {
    const FitView view(*this);
    double out = 0;
    base::check(datamunge_stats_CoxCountingFit_predict_survival(&view.fit, time, covariates.data(), covariates.size(),
                                                                stratum, &out));
    return out;
}

CoxCountingFit fit_cox_counting(const std::vector<CountingRecord>& records, const linalg::DenseMatrix<double>& covariates,
                                const CoxCountingOptions& options) {
    const auto o = c_options(options);
    datamunge_stats_CoxCountingFit c{};
    base::check(datamunge_stats_fit_cox_counting(c_view(records), records.size(), c_view(covariates), &o, &c));
    struct Release {
        datamunge_stats_CoxCountingFit* p;
        ~Release() { datamunge_stats_CoxCountingFit_clear(p); }
    } release{&c};
    const std::size_t p = c.p;
    CoxCountingFit fit;
    fit.coefficients.assign(c.coefficients, c.coefficients + p);
    fit.standard_errors.assign(c.standard_errors, c.standard_errors + p);
    fit.covariance = matrix(c.covariance, p, p);
    fit.reference.assign(c.reference, c.reference + p);
    fit.log_likelihood = c.log_likelihood;
    fit.null_log_likelihood = c.null_log_likelihood;
    fit.likelihood_ratio = from_c(c.likelihood_ratio);
    fit.wald = from_c(c.wald);
    fit.score = from_c(c.score);
    fit.iterations = c.iterations;
    fit.converged = c.converged;
    fit.events = c.events;
    fit.baselines.reserve(c.n_baselines);
    for (std::size_t s = 0; s < c.n_baselines; ++s) {
        const auto& b = c.baselines[s];
        CoxBaseline baseline;
        baseline.stratum = b.stratum;
        baseline.event_times.assign(b.event_times, b.event_times + b.n_event_times);
        baseline.cumulative_hazard.assign(b.cumulative_hazard, b.cumulative_hazard + b.n_event_times);
        fit.baselines.push_back(std::move(baseline));
    }
    if (c.robust_covariance) {
        fit.robust_covariance = matrix(c.robust_covariance, p, p);
        fit.robust_standard_errors.assign(c.robust_standard_errors, c.robust_standard_errors + p);
    }
    fit.robust_wald = from_c(c.robust_wald);
    fit.clusters = c.clusters;
    return fit;
}

ProportionalHazardsTest test_proportional_hazards(const std::vector<CountingRecord>& records,
                                                  const linalg::DenseMatrix<double>& covariates, const CoxCountingFit& fit,
                                                  const CoxCountingOptions& options, TimeTransform transform) {
    const auto o = c_options(options);
    datamunge_stats_ProportionalHazardsTest c{};
    base::check(datamunge_stats_test_proportional_hazards(
        c_view(records), records.size(), c_view(covariates), fit.coefficients.data(), fit.coefficients.size(), &o,
        static_cast<datamunge_stats_TimeTransform>(transform), &c));
    struct Release {
        datamunge_stats_ProportionalHazardsTest* p;
        ~Release() { datamunge_stats_ProportionalHazardsTest_clear(p); }
    } release{&c};
    const std::size_t p = c.p, rows = c.n_events;
    ProportionalHazardsTest result;
    result.terms.reserve(p);
    for (std::size_t a = 0; a < p; ++a)
        result.terms.push_back(from_c(c.terms[a]));
    result.global = from_c(c.global);
    result.event_records.assign(c.event_records, c.event_records + rows);
    result.event_strata.assign(c.event_strata, c.event_strata + rows);
    result.event_times.assign(c.event_times, c.event_times + rows);
    result.transformed_times.assign(c.transformed_times, c.transformed_times + rows);
    result.schoenfeld = matrix(c.schoenfeld, rows, p);
    result.scaled_schoenfeld = matrix(c.scaled_schoenfeld, rows, p);
    return result;
}

CoxResiduals cox_residuals(const std::vector<CountingRecord>& records, const linalg::DenseMatrix<double>& covariates,
                           const CoxCountingFit& fit, const CoxCountingOptions& options) {
    // A C fit view always has p reference values; a C++ fit may not.
    if (fit.reference.size() != fit.coefficients.size())
        throw std::invalid_argument("cox_residuals: records, covariates and fit do not match");
    const FitView view(fit);
    const auto o = c_options(options);
    CoxResiduals out;
    out.martingale.resize(records.size());
    out.deviance.resize(records.size());
    base::check(datamunge_stats_cox_residuals(c_view(records), records.size(), c_view(covariates), &view.fit, &o,
                                              out.martingale.data(), out.deviance.data()));
    return out;
}

} // namespace datamunge::stats
