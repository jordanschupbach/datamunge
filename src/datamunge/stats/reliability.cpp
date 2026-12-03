/// @file reliability.cpp
/// @brief Cronbach's alpha, one-factor ML and McDonald's omega (wrapper over the C API in reliability.h).
#include <datamunge/stats/reliability.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/reliability.h>

namespace datamunge::stats {

namespace {

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts (and releases) a C one-factor fit.
OneFactorFit convert(datamunge_stats_OneFactorFit& f) {
    OneFactorFit fit;
    fit.loadings.assign(f.loadings, f.loadings + f.items);
    fit.uniquenesses.assign(f.uniquenesses, f.uniquenesses + f.items);
    fit.chi_square = f.chi_square;
    fit.df = f.df;
    fit.p_value = f.p_value;
    fit.iterations = f.iterations;
    fit.converged = f.converged != 0;
    fit.heywood = f.heywood != 0;
    datamunge_stats_OneFactorFit_clear(&f);
    return fit;
}

} // namespace

AlphaEstimate cronbach_alpha(const linalg::DenseMatrix<double>& data, double confidence) {
    datamunge_stats_AlphaEstimate c{};
    base::check(datamunge_stats_cronbach_alpha(cview(data), confidence, &c));
    AlphaEstimate a;
    a.n = c.n, a.items = c.items;
    a.alpha = c.alpha;
    a.standardized_alpha = c.standardized_alpha;
    a.average_r = c.average_r;
    a.standard_error = c.standard_error;
    a.feldt_lower = c.feldt_lower;
    a.feldt_upper = c.feldt_upper;
    a.asymptotic_lower = c.asymptotic_lower;
    a.asymptotic_upper = c.asymptotic_upper;
    a.item_statistics.reserve(c.items);
    for (std::size_t j = 0; j < c.items; ++j) {
        const auto& s = c.item_statistics[j];
        a.item_statistics.push_back({s.mean, s.sd, s.item_rest, s.alpha_if_deleted});
    }
    datamunge_stats_AlphaEstimate_clear(&c);
    return a;
}

OneFactorFit one_factor_fit(const linalg::DenseMatrix<double>& covariance, std::size_t n,
                            std::size_t max_iterations, double tolerance) {
    datamunge_stats_OneFactorFit f{};
    base::check(datamunge_stats_one_factor_fit(cview(covariance), n, max_iterations, tolerance, &f));
    return convert(f);
}

OmegaEstimate mcdonald_omega(const linalg::DenseMatrix<double>& data, const OmegaOptions& options) {
    const datamunge_stats_OmegaOptions copt{options.confidence, options.replicates, options.seed};
    datamunge_stats_OmegaEstimate c{};
    base::check(datamunge_stats_mcdonald_omega(cview(data), &copt, &c));
    OmegaEstimate o;
    o.n = c.n;
    o.omega = c.omega;
    o.omega_observed = c.omega_observed;
    o.alpha = c.alpha;
    o.fit = convert(c.fit);
    o.replicates = c.replicates;
    o.omega_lower = c.omega_lower;
    o.omega_upper = c.omega_upper;
    o.alpha_lower = c.alpha_lower;
    o.alpha_upper = c.alpha_upper;
    return o;
}

} // namespace datamunge::stats
