/// @file cointegration.cpp
/// @brief Johansen tests, VECM fits and forecasts (wrapper over the C API in cointegration.h).

#include <datamunge/stats/cointegration.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/cointegration.h>

#include <stdexcept>
#include <vector>

namespace datamunge::stats {
namespace {

/// @brief Matrix alias used throughout.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Copies a library-allocated row-major block into a dense matrix.
/// @param data Elements (rows * cols).
/// @param rows Rows.
/// @param cols Columns.
/// @return The matrix.
Matrix matrix(const double* data, std::size_t rows, std::size_t cols) {
    return Matrix(rows, cols, std::vector<double>(data, data + rows * cols));
}

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return View over its row-major storage.
datamunge_cmat_f64 cview(const Matrix& m) {
    return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief C enum of a VECM term placement.
/// @param t C++ placement.
/// @return The C value (other values keep their numeric value and act as none).
datamunge_stats_VecmTerm c_term(VecmTerm t) {
    return static_cast<datamunge_stats_VecmTerm>(static_cast<int>(t));
}

} // namespace

JohansenTest johansen_test(const linalg::DenseMatrix<double>& y, const JohansenOptions& options) {
    datamunge_stats_JohansenTest c{};
    const datamunge_stats_JohansenOptions o{
        static_cast<datamunge_stats_JohansenDeterministic>(static_cast<int>(options.deterministic)),
        options.lagged_differences};
    base::check(datamunge_stats_johansen_test(cview(y), o, &c));
    struct Release {
        datamunge_stats_JohansenTest* p;
        ~Release() { datamunge_stats_JohansenTest_clear(p); }
    } release{&c};
    const std::size_t K = c.variables;
    JohansenTest r;
    r.eigenvalues.assign(c.eigenvalues, c.eigenvalues + K);
    r.eigenvectors = matrix(c.eigenvectors, K, K);
    r.trace.assign(c.trace, c.trace + K);
    r.max_eigenvalue.assign(c.max_eigenvalue, c.max_eigenvalue + K);
    r.trace_critical.reserve(K);
    r.max_eigenvalue_critical.reserve(K);
    for (std::size_t i = 0; i < K; ++i) {
        r.trace_critical.push_back({c.trace_critical[3 * i], c.trace_critical[3 * i + 1], c.trace_critical[3 * i + 2]});
        r.max_eigenvalue_critical.push_back(
            {c.max_eigenvalue_critical[3 * i], c.max_eigenvalue_critical[3 * i + 1], c.max_eigenvalue_critical[3 * i + 2]});
    }
    r.trace_rank = c.trace_rank;
    r.max_eigenvalue_rank = c.max_eigenvalue_rank;
    r.observations = c.observations;
    return r;
}

VecmModel fit_vecm(const linalg::DenseMatrix<double>& y, const VecmOptions& options) {
    datamunge_stats_VecmModel c{};
    const datamunge_stats_VecmOptions o{options.rank, options.lagged_differences, c_term(options.constant),
                                        c_term(options.trend)};
    base::check(datamunge_stats_fit_vecm(cview(y), o, &c));
    struct Release {
        datamunge_stats_VecmModel* p;
        ~Release() { datamunge_stats_VecmModel_clear(p); }
    } release{&c};
    const std::size_t K = c.variables, r = c.rank, k = c.lagged_differences, p = k + 1;
    const std::size_t din = c.deterministic_inside, dout = c.deterministic_outside;
    VecmModel v;
    v.rank = r;
    v.lagged_differences = k;
    v.variables = K;
    v.observations = c.observations;
    v.constant = options.constant;
    v.trend = options.trend;
    v.alpha = matrix(c.alpha, K, r);
    v.beta = matrix(c.beta, K, r);
    v.beta_deterministic = matrix(c.beta_deterministic, din, r);
    v.gamma = matrix(c.gamma, K, K * k);
    v.deterministic = matrix(c.deterministic, K, dout);
    v.alpha_standard_errors = matrix(c.alpha_standard_errors, K, r);
    v.beta_standard_errors = matrix(c.beta_standard_errors, K, r);
    v.beta_deterministic_standard_errors = matrix(c.beta_deterministic_standard_errors, din, r);
    v.gamma_standard_errors = matrix(c.gamma_standard_errors, K, K * k);
    v.deterministic_standard_errors = matrix(c.deterministic_standard_errors, K, dout);
    v.sigma = matrix(c.sigma, K, K);
    v.residuals = matrix(c.residuals, c.observations, K);
    v.eigenvalues.assign(c.eigenvalues, c.eigenvalues + K);
    v.log_likelihood = c.log_likelihood;
    v.var_coefficients.reserve(p);
    for (std::size_t l = 0; l < p; ++l)
        v.var_coefficients.push_back(matrix(c.var_coefficients + l * K * K, K, K));
    v.history = matrix(c.history, p, K);
    return v;
}

linalg::DenseMatrix<double> forecast_vecm(const VecmModel& model, std::size_t horizon) {
    if (horizon == 0)
        throw std::invalid_argument("forecast_vecm: horizon must be positive");
    const std::size_t p = model.lagged_differences + 1;
    std::vector<datamunge_cmat_f64> views(p, datamunge_cmat_f64_of(nullptr, 0, 0));
    for (std::size_t l = 0; l < p && l < model.var_coefficients.size(); ++l)
        views[l] = cview(model.var_coefficients[l]);
    const datamunge_stats_VecmForecastModel m{model.variables,
                                              model.rank,
                                              model.lagged_differences,
                                              model.observations,
                                              c_term(model.constant),
                                              c_term(model.trend),
                                              cview(model.alpha),
                                              cview(model.beta_deterministic),
                                              cview(model.deterministic),
                                              cview(model.history),
                                              views.data()};
    Matrix out(horizon, model.variables);
    base::check(datamunge_stats_forecast_vecm(&m, horizon, datamunge_mat_f64_of(out.data().data(), out.rows(), out.cols())));
    return out;
}

} // namespace datamunge::stats
