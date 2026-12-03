/// @file missing_data.cpp
/// @brief Missing-data patterns, multivariate normal EM and Little's test (wrapper over missing_data.h).

#include <datamunge/stats/missing_data.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/missing_data.h>

namespace datamunge::stats {
namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief C controls from the C++ options.
datamunge_stats_MvnEmOptions coptions(const MvnEmOptions& options) {
    return {options.max_iterations, options.tolerance};
}

/// @brief Copies the C summary into @p r (mean and covariance already in place).
void assign(MvnEmResult& r, const datamunge_stats_MvnEmResult& c) {
    r.log_likelihood = c.log_likelihood;
    r.iterations = c.iterations;
    r.converged = c.converged != 0;
    r.convergence_rate = c.convergence_rate;
    r.cases = c.cases;
    r.patterns = c.patterns;
}

} // namespace

std::vector<MissingPattern> missing_patterns(const linalg::DenseMatrix<double>& data) {
    datamunge_stats_MissingPatterns c{};
    base::check(datamunge_stats_missing_patterns(cview(data), &c));
    struct Release {
        datamunge_stats_MissingPatterns* p;
        ~Release() { datamunge_stats_MissingPatterns_clear(p); }
    } release{&c};
    std::vector<MissingPattern> patterns(c.count);
    for (std::size_t g = 0; g < c.count; ++g) {
        patterns[g].observed.assign(c.observed + g * c.cols, c.observed + (g + 1) * c.cols);
        patterns[g].rows.assign(c.rows + c.starts[g], c.rows + c.starts[g + 1]);
    }
    return patterns;
}

MvnEmResult em_multivariate_normal(const linalg::DenseMatrix<double>& data, const MvnEmOptions& options) {
    const auto o = coptions(options);
    MvnEmResult r;
    r.mean.resize(data.cols());
    r.covariance = linalg::DenseMatrix<double>(data.cols(), data.cols());
    datamunge_stats_MvnEmResult c{};
    base::check(datamunge_stats_em_multivariate_normal(cview(data), &o, &c, r.mean.data(), r.covariance.data().data()));
    assign(r, c);
    return r;
}

LittleMcarTest little_mcar_test(const linalg::DenseMatrix<double>& data, const MvnEmOptions& options) {
    const auto o = coptions(options);
    LittleMcarTest t;
    t.fit.mean.resize(data.cols());
    t.fit.covariance = linalg::DenseMatrix<double>(data.cols(), data.cols());
    datamunge_stats_LittleMcarTest c{};
    base::check(datamunge_stats_little_mcar_test(cview(data), &o, &c, t.fit.mean.data(),
                                                t.fit.covariance.data().data()));
    t.statistic = c.statistic;
    t.df = c.df;
    t.p_value = c.p_value;
    t.patterns = c.patterns;
    assign(t.fit, c.fit);
    return t;
}

MvnRegression mvn_regression(const std::vector<double>& mean, const linalg::DenseMatrix<double>& covariance,
                             std::size_t response, const std::vector<std::size_t>& predictors) {
    MvnRegression r;
    std::vector<double> slopes(predictors.size());
    datamunge_stats_MvnRegression c{};
    base::check(datamunge_stats_mvn_regression(mean.data(), mean.size(), cview(covariance), response,
                                              predictors.data(), predictors.size(), &c, slopes.data()));
    r.intercept = c.intercept;
    if (!predictors.empty())
        r.slopes = std::move(slopes);
    r.residual_variance = c.residual_variance;
    r.r_squared = c.r_squared;
    return r;
}

} // namespace datamunge::stats
