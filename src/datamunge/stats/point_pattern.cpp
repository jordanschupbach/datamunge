/// @file point_pattern.cpp
/// @brief Point-pattern summaries and Poisson intensity regression (wrapper over the C API in point_pattern.h).
#include <datamunge/stats/point_pattern.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/point_pattern.h>

namespace datamunge::stats {
namespace {

/// @brief Dense matrix alias.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief C window.
datamunge_stats_RectangleWindow cwin(const RectangleWindow& w) { return {w.xmin, w.xmax, w.ymin, w.ymax}; }

/// @brief C edge correction.
datamunge_stats_EdgeCorrection ccorr(EdgeCorrection c) { return static_cast<datamunge_stats_EdgeCorrection>(c); }

/// @brief Calls the covariate function and lends its row to the C code until the next call.
struct Covariates {
    const PointCovariates& f; ///< User function.
    std::vector<double> row;  ///< Last row.
};

/// @brief Trampoline for PointCovariates.
datamunge_status covariates_trampoline(void* user, double x, double y, const double** values, std::size_t* size) {
    return base::guard([&] {
        auto& c = *static_cast<Covariates*>(user);
        c.row = c.f(x, y);
        *values = c.row.data();
        *size = c.row.size();
    });
}

/// @brief Runs a summary that writes one value per distance.
template <class Call>
std::vector<double> per_distance(const std::vector<double>& r, Call call) {
    std::vector<double> out(r.size());
    base::check(call(out.data()));
    return out;
}

/// @brief Owns a C fit until it has been converted.
struct OwnedFit {
    datamunge_stats_PoissonProcessFit value{}; ///< C result.
    ~OwnedFit() { datamunge_stats_PoissonProcessFit_clear(&value); }
};

/// @brief Owns a C quadrature scheme until it has been converted.
struct OwnedScheme {
    datamunge_stats_QuadratureScheme value{}; ///< C result.
    ~OwnedScheme() { datamunge_stats_QuadratureScheme_clear(&value); }
};

} // namespace

std::vector<double> ripley_k(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                             const std::vector<double>& r, EdgeCorrection correction) {
    const auto w = cwin(window);
    return per_distance(r, [&](double* out) {
        return datamunge_stats_ripley_k(cview(points), &w, r.data(), r.size(), ccorr(correction), out);
    });
}

std::vector<double> besag_l(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                            const std::vector<double>& r, EdgeCorrection correction) {
    const auto w = cwin(window);
    return per_distance(r, [&](double* out) {
        return datamunge_stats_besag_l(cview(points), &w, r.data(), r.size(), ccorr(correction), out);
    });
}

std::vector<double> pair_correlation(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                     const std::vector<double>& r, const PairCorrelationOptions& options) {
    const auto w = cwin(window);
    const datamunge_stats_PairCorrelationOptions o{ccorr(options.correction), options.bandwidth, options.stoyan,
                                                   options.divide_by_distance ? 1 : 0};
    return per_distance(r, [&](double* out) {
        return datamunge_stats_pair_correlation(cview(points), &w, r.data(), r.size(), &o, out);
    });
}

QuadratureScheme berman_turner_quadrature(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                          std::size_t nx, std::size_t ny) {
    const auto w = cwin(window);
    OwnedScheme c;
    base::check(datamunge_stats_berman_turner_quadrature(cview(points), &w, nx, ny, &c.value));
    QuadratureScheme q;
    q.points = Matrix(c.value.rows, 2);
    std::copy(c.value.points, c.value.points + 2 * c.value.rows, q.points.data().begin());
    q.weights.assign(c.value.weights, c.value.weights + c.value.rows);
    q.data_points = c.value.data_points;
    return q;
}

PoissonProcessFit poisson_process_regression(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                             const PointCovariates& covariates, const PoissonProcessOptions& options) {
    const auto w = cwin(window);
    const datamunge_stats_PoissonProcessOptions o{options.grid_x, options.grid_y, options.max_iterations,
                                                  options.tolerance};
    Covariates user{covariates, {}};
    OwnedFit c;
    base::check(datamunge_stats_poisson_process_regression(cview(points), &w, covariates_trampoline, &user, &o,
                                                           &c.value));
    const auto& v = c.value;
    PoissonProcessFit fit;
    fit.coefficients.assign(v.coefficients, v.coefficients + v.p);
    fit.standard_errors.assign(v.standard_errors, v.standard_errors + v.p);
    fit.covariance = Matrix(v.p, v.p);
    std::copy(v.covariance, v.covariance + v.p * v.p, fit.covariance.data().begin());
    fit.log_likelihood = v.log_likelihood;
    fit.aic = v.aic;
    fit.expected_count = v.expected_count;
    fit.iterations = v.iterations;
    fit.converged = v.converged != 0;
    return fit;
}

double poisson_process_intensity(const PoissonProcessFit& fit, const PointCovariates& covariates, double x, double y) {
    Covariates user{covariates, {}};
    double out = 0;
    base::check(datamunge_stats_poisson_process_intensity(fit.coefficients.data(), fit.coefficients.size(),
                                                          covariates_trampoline, &user, x, y, &out));
    return out;
}

std::vector<double> nearest_neighbour_g(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                        const std::vector<double>& r) {
    const auto w = cwin(window);
    return per_distance(r, [&](double* out) {
        return datamunge_stats_nearest_neighbour_g(cview(points), &w, r.data(), r.size(), out);
    });
}

std::vector<double> empty_space_f(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                  const std::vector<double>& r, std::size_t grid) {
    const auto w = cwin(window);
    return per_distance(r, [&](double* out) {
        return datamunge_stats_empty_space_f(cview(points), &w, r.data(), r.size(), grid, out);
    });
}

linalg::DenseMatrix<double> simulate_csr(std::size_t n, const RectangleWindow& window, std::uint64_t seed) {
    const auto w = cwin(window);
    if (!(window.xmax > window.xmin) || !(window.ymax > window.ymin) || !std::isfinite(window.area()))
        base::check(datamunge_stats_simulate_csr(0, &w, seed, datamunge_mat_f64_of(nullptr, 0, 2)));
    Matrix p(n, 2);
    base::check(datamunge_stats_simulate_csr(n, &w, seed, datamunge_mat_f64_of(p.data().data(), n, 2)));
    return p;
}

PointPatternEnvelope csr_envelope(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                  const std::vector<double>& r, PointPatternSummary summary,
                                  std::size_t simulations, std::uint64_t seed, EdgeCorrection correction) {
    const auto w = cwin(window);
    PointPatternEnvelope e;
    e.summary = summary, e.r = r, e.simulations = simulations;
    e.observed.resize(r.size());
    e.theoretical.resize(r.size());
    e.lower.resize(r.size());
    e.upper.resize(r.size());
    base::check(datamunge_stats_csr_envelope(cview(points), &w, r.data(), r.size(),
                                             static_cast<datamunge_stats_PointPatternSummary>(summary), simulations,
                                             seed, ccorr(correction), e.observed.data(), e.theoretical.data(),
                                             e.lower.data(), e.upper.data()));
    return e;
}

std::vector<std::vector<double>> kernel_intensity(const linalg::DenseMatrix<double>& points,
                                                  const RectangleWindow& window, const std::vector<double>& x,
                                                  const std::vector<double>& y, const KernelIntensityOptions& options) {
    const auto w = cwin(window);
    const datamunge_stats_KernelIntensityOptions o{options.bandwidth, options.edge_correction ? 1 : 0};
    std::vector<double> flat(x.size() * y.size());
    base::check(datamunge_stats_kernel_intensity(cview(points), &w, x.data(), x.size(), y.data(), y.size(), &o,
                                                 flat.data()));
    std::vector<std::vector<double>> z(x.size());
    for (std::size_t i = 0; i < x.size(); ++i)
        z[i].assign(flat.begin() + static_cast<std::ptrdiff_t>(i * y.size()),
                    flat.begin() + static_cast<std::ptrdiff_t>((i + 1) * y.size()));
    return z;
}

} // namespace datamunge::stats
