/// @file polychoric.cpp
/// @brief Polychoric and tetrachoric correlations (wrapper over the C API in polychoric.h).
#include <datamunge/stats/polychoric.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/polychoric.h>

namespace datamunge::stats {
namespace {

/// @brief C options.
datamunge_stats_PolychoricOptions coptions(const PolychoricOptions& o) {
    return {o.estimator == PolychoricEstimator::maximum_likelihood ? DATAMUNGE_STATS_POLYCHORIC_MAXIMUM_LIKELIHOOD
                                                                   : DATAMUNGE_STATS_POLYCHORIC_TWO_STEP,
            o.confidence, o.max_iterations, o.tolerance};
}

/// @brief Owns a C result until it has been converted.
struct Owned {
    datamunge_stats_PolychoricCorrelation value{}; ///< C result.
    ~Owned() { datamunge_stats_PolychoricCorrelation_clear(&value); }
};

/// @brief Runs one C estimate and converts it.
template <class Call>
PolychoricCorrelation run(Call call) {
    Owned c;
    base::check(call(&c.value));
    const auto& v = c.value;
    PolychoricCorrelation out;
    out.rho = v.rho;
    out.standard_error = v.standard_error;
    out.lower = v.lower;
    out.upper = v.upper;
    out.row_thresholds.assign(v.row_thresholds, v.row_thresholds + (v.rows - 1));
    out.column_thresholds.assign(v.column_thresholds, v.column_thresholds + (v.columns - 1));
    if (v.row_threshold_se) {
        out.row_threshold_se.assign(v.row_threshold_se, v.row_threshold_se + (v.rows - 1));
        out.column_threshold_se.assign(v.column_threshold_se, v.column_threshold_se + (v.columns - 1));
    }
    out.log_likelihood = v.log_likelihood;
    out.chi_square = v.chi_square;
    out.df = v.df;
    out.p_value = v.p_value;
    out.n = v.n;
    out.iterations = v.iterations;
    out.converged = v.converged != 0;
    return out;
}

} // namespace

double bivariate_normal_cdf(double h, double k, double rho) {
    double out = 0;
    base::check(datamunge_stats_bivariate_normal_cdf(h, k, rho, &out));
    return out;
}

PolychoricCorrelation polychoric_correlation(const std::vector<std::vector<double>>& table,
                                             const PolychoricOptions& options) {
    std::vector<datamunge_cvec_f64> rows;
    rows.reserve(table.size());
    for (const auto& row : table)
        rows.push_back(datamunge_cvec_f64_of(row.data(), row.size()));
    const auto o = coptions(options);
    return run([&](datamunge_stats_PolychoricCorrelation* out) {
        return datamunge_stats_polychoric_correlation(rows.data(), rows.size(), &o, out);
    });
}

PolychoricCorrelation polychoric_correlation(const std::vector<int>& x, const std::vector<int>& y,
                                             const PolychoricOptions& options) {
    const auto o = coptions(options);
    return run([&](datamunge_stats_PolychoricCorrelation* out) {
        return datamunge_stats_polychoric_correlation_codes(x.data(), x.size(), y.data(), y.size(), &o, out);
    });
}

PolychoricCorrelation tetrachoric_correlation(double a, double b, double c, double d,
                                              const PolychoricOptions& options) {
    const auto o = coptions(options);
    return run([&](datamunge_stats_PolychoricCorrelation* out) {
        return datamunge_stats_tetrachoric_correlation(a, b, c, d, &o, out);
    });
}

linalg::DenseMatrix<double> polychoric_matrix(const std::vector<std::vector<int>>& columns) {
    const std::size_t p = columns.size();
    std::vector<const int*> data;
    std::vector<std::size_t> sizes;
    data.reserve(p);
    sizes.reserve(p);
    for (const auto& c : columns)
        data.push_back(c.data()), sizes.push_back(c.size());
    linalg::DenseMatrix<double> m;
    if (p >= 2)
        m = linalg::DenseMatrix<double>(p, p, 1.0);
    base::check(datamunge_stats_polychoric_matrix(data.data(), sizes.data(), p,
                                                  datamunge_mat_f64_of(m.data().data(), m.rows(), m.cols())));
    return m;
}

} // namespace datamunge::stats
