/// @file copula.cpp
/// @brief C++ wrappers over the C elliptical copulas (datamunge/stats/copula.h).
#include <datamunge/stats/copula.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/copula.h>

namespace datamunge::stats {
namespace {
/// @brief Borrowed C view of a dense matrix.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
/// @brief C family of a C++ family.
datamunge_stats_CopulaFamily to_c(CopulaFamily family) { return static_cast<datamunge_stats_CopulaFamily>(family); }
} // namespace

linalg::DenseMatrix<double> pseudo_observations(const linalg::DenseMatrix<double>& x) {
    linalg::DenseMatrix<double> u(x.rows(), x.cols(), 0.0);
    base::check(datamunge_stats_pseudo_observations(view(x), u.data().data()));
    return u;
}

double copula_log_density(const std::vector<double>& u, const linalg::DenseMatrix<double>& correlation,
                          CopulaFamily family, double df) {
    double out = 0;
    base::check(datamunge_stats_copula_log_density(u.data(), u.size(), view(correlation), to_c(family), df, &out));
    return out;
}

CopulaFit fit_copula(const linalg::DenseMatrix<double>& u, const CopulaOptions& options) {
    const datamunge_stats_CopulaOptions o{to_c(options.family),
                                          static_cast<datamunge_stats_CopulaMethod>(options.method), options.df,
                                          options.max_iterations, options.tolerance};
    datamunge_stats_CopulaFit c{};
    base::check(datamunge_stats_fit_copula(view(u), &o, &c));
    const base::Handle<datamunge_stats_CopulaFit, datamunge_stats_CopulaFit_clear> guard(&c);
    const auto d = c.d;
    CopulaFit fit;
    fit.family = static_cast<CopulaFamily>(c.family);
    fit.correlation = linalg::DenseMatrix<double>(d, d, std::vector<double>(c.correlation, c.correlation + d * d));
    fit.df = c.df;
    fit.log_likelihood = c.log_likelihood;
    fit.aic = c.aic;
    fit.bic = c.bic;
    fit.parameters = c.parameters;
    fit.n = c.n;
    fit.tail_dependence =
        linalg::DenseMatrix<double>(d, d, std::vector<double>(c.tail_dependence, c.tail_dependence + d * d));
    fit.projected = c.projected;
    return fit;
}

double t_copula_tail_dependence(double rho, double df) {
    double out = 0;
    base::check(datamunge_stats_t_copula_tail_dependence(rho, df, &out));
    return out;
}

linalg::DenseMatrix<double> simulate_copula(const linalg::DenseMatrix<double>& correlation, CopulaFamily family,
                                            double df, std::size_t n, std::uint64_t seed) {
    base::check(datamunge_stats_simulate_copula(view(correlation), to_c(family), df, 0, seed, nullptr));
    linalg::DenseMatrix<double> u(n, correlation.rows(), 0.0);
    base::check(datamunge_stats_simulate_copula(view(correlation), to_c(family), df, n, seed, u.data().data()));
    return u;
}

} // namespace datamunge::stats
