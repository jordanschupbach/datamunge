/// @file partial_correlation.cpp
/// @brief Partial and semipartial correlations (wrapper over the C API in partial_correlation.h).
#include <datamunge/stats/partial_correlation.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/partial_correlation.h>

namespace datamunge::stats {
namespace {

/// @brief Dense matrix alias.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a vector.
datamunge_cvec_f64 cvec(const std::vector<double>& v) { return datamunge_cvec_f64_of(v.data(), v.size()); }

/// @brief Mutable C view of a dense matrix.
datamunge_mat_f64 view(Matrix& m) { return datamunge_mat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Shared conversion for partial_correlation() and semipartial_correlation().
template <class Call>
AdjustedCorrelation adjusted(const std::vector<double>& x, const std::vector<double>& y,
                             const std::vector<std::vector<double>>& covariates, const PartialOptions& options,
                             Call call) {
    std::vector<datamunge_cvec_f64> z;
    z.reserve(covariates.size());
    for (const auto& c : covariates)
        z.push_back(cvec(c));
    const datamunge_stats_PartialOptions o{
        options.method == PartialMethod::spearman ? DATAMUNGE_STATS_PARTIAL_SPEARMAN : DATAMUNGE_STATS_PARTIAL_PEARSON,
        options.confidence, options.bootstrap, options.seed};
    datamunge_stats_AdjustedCorrelation c{};
    base::check(call(cvec(x), cvec(y), z.data(), z.size(), &o, &c));
    AdjustedCorrelation r;
    r.estimate = c.estimate;
    r.statistic = c.statistic;
    r.df = c.df;
    r.p_value = c.p_value;
    r.lower = c.lower;
    r.upper = c.upper;
    r.bootstrap_lower = c.bootstrap_lower;
    r.bootstrap_upper = c.bootstrap_upper;
    r.n = c.n;
    r.covariates = c.covariates;
    return r;
}

} // namespace

AdjustedCorrelation partial_correlation(const std::vector<double>& x, const std::vector<double>& y,
                                        const std::vector<std::vector<double>>& covariates,
                                        const PartialOptions& options) {
    return adjusted(x, y, covariates, options, datamunge_stats_partial_correlation);
}

AdjustedCorrelation semipartial_correlation(const std::vector<double>& x, const std::vector<double>& y,
                                            const std::vector<std::vector<double>>& covariates,
                                            const PartialOptions& options) {
    return adjusted(x, y, covariates, options, datamunge_stats_semipartial_correlation);
}

PartialCorrelationMatrix partial_correlation_matrix(const linalg::DenseMatrix<double>& covariance, std::size_t n) {
    const std::size_t p = covariance.rows();
    const bool valid = covariance.cols() == p && p >= 2 && n > p;
    PartialCorrelationMatrix m;
    m.n = n;
    if (valid) {
        m.partial = Matrix(p, p);
        m.partial_p_value = Matrix(p, p);
        m.semipartial = Matrix(p, p);
        m.semipartial_p_value = Matrix(p, p);
    }
    base::check(datamunge_stats_partial_correlation_matrix(
        datamunge_cmat_f64_of(covariance.data().data(), covariance.rows(), covariance.cols()), n, view(m.partial),
        view(m.partial_p_value), view(m.semipartial), view(m.semipartial_p_value)));
    return m;
}

} // namespace datamunge::stats
