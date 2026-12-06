/// @file var.cpp
/// @brief C++ value adapters for native VAR estimation and diagnostics.

#include <datamunge/stats/var.hpp>
#include <datamunge/stats/var.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>

namespace datamunge::stats {

/// @brief Conversions between C views and C++ matrix values.
namespace {

/// @brief Borrows contiguous storage from a C++ matrix.
/// @param matrix Matrix that owns the storage.
/// @return View valid while the matrix's storage remains alive.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& matrix) {
    return datamunge_cmat_f64_of(matrix.data().data(), matrix.rows(), matrix.cols());
}

/// @brief Converts deterministic terms using the legacy default for unspecified values.
/// @param trend C++ deterministic specification.
/// @return Native deterministic specification.
datamunge_stats_VarTrend native_trend(VarTrend trend) {
    if (trend == VarTrend::none) return DATAMUNGE_STATS_VAR_NONE;
    if (trend == VarTrend::constant) return DATAMUNGE_STATS_VAR_CONSTANT;
    return DATAMUNGE_STATS_VAR_LINEAR;
}

/// @brief Copies an owned native matrix into a C++ value.
/// @param values Contiguous row-major native values.
/// @return New matrix with the same shape and entries.
linalg::DenseMatrix<double> matrix(datamunge_cmat_f64 values) {
    linalg::DenseMatrix<double> out(values.rows, values.cols);
    if (values.rows && values.cols)
        std::copy_n(values.data, values.rows * values.cols, out.data().begin());
    return out;
}

/// @brief Copies an ordered array of borrowed matrix views.
/// @param values Contiguous native matrix views.
/// @param count Number of views.
/// @return Independently owned C++ matrices in input order.
std::vector<linalg::DenseMatrix<double>> matrices(const datamunge_cmat_f64* values, std::size_t count) {
    std::vector<linalg::DenseMatrix<double>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.push_back(matrix(values[i]));
    return out;
}

/// @brief Copies the packed horizon matrices returned by the native library.
/// @param values Native matrices in forecast or impulse order.
/// @return Independently owned C++ matrices in input order.
std::vector<linalg::DenseMatrix<double>> matrices(const datamunge_stats_VarMatrices& values) {
    std::vector<linalg::DenseMatrix<double>> out;
    out.reserve(values.count);
    for (std::size_t i = 0; i < values.count; ++i)
        out.push_back(matrix(datamunge_cmat_f64_of(values.data + i * values.order * values.order,
                                                   values.order, values.order)));
    return out;
}

/// @brief Keeps the array of lag views alive when adapting a caller-owned model.
struct BorrowedModel {
    std::vector<datamunge_cmat_f64> lags; ///< Per-lag views, in model order.
    datamunge_stats_VarModelView data;   ///< Model metadata and borrowed arrays.

    /// @brief Borrows model matrices without changing their values or lifetime.
    /// @param model C++ model that owns the borrowed observations and coefficients.
    explicit BorrowedModel(const VarModel& model) {
        lags.reserve(model.lag_coefficients.size());
        for (const auto& lag : model.lag_coefficients) lags.push_back(view(lag));
        data = {model.lags, model.variables, model.observations, native_trend(model.trend),
                view(model.parameters), view(model.design_inverse), view(model.sigma), view(model.history),
                lags.data(), lags.size()};
    }
};

} // namespace

VarModel fit_var(const linalg::DenseMatrix<double>& y, const VarOptions& options) {
    datamunge_stats_VarModel result{};
    base::Handle<datamunge_stats_VarModel, datamunge_stats_VarModel_clear> owned(&result);
    base::check(datamunge_stats_fit_var(view(y), {options.lags, native_trend(options.trend)}, &result));
    VarModel fit;
    fit.lags = result.view.lags;
    fit.variables = result.view.variables;
    fit.observations = result.view.observations;
    fit.trend = options.trend;
    fit.parameters = matrix(result.view.parameters);
    fit.standard_errors = matrix(result.standard_errors);
    fit.design_inverse = matrix(result.view.design_inverse);
    fit.lag_coefficients = matrices(result.view.lag_matrices, result.view.lag_count);
    fit.sigma = matrix(result.view.sigma);
    fit.sigma_mle = matrix(result.sigma_mle);
    fit.residuals = matrix(result.residuals);
    fit.log_likelihood = result.log_likelihood;
    fit.aic = result.aic;
    fit.bic = result.bic;
    fit.hqic = result.hqic;
    fit.fpe = result.fpe;
    if (result.companion_moduli.size)
        fit.companion_moduli.assign(result.companion_moduli.data, result.companion_moduli.data + result.companion_moduli.size);
    fit.stable = result.stable;
    fit.history = matrix(result.view.history);
    return fit;
}

VarOrderSelection select_var_order(const linalg::DenseMatrix<double>& y, std::size_t max_lags, VarTrend trend) {
    datamunge_stats_VarOrderSelection result{};
    base::Handle<datamunge_stats_VarOrderSelection, datamunge_stats_VarOrderSelection_clear> owned(&result);
    base::check(datamunge_stats_select_var_order(view(y), max_lags, native_trend(trend), &result));
    return {{result.aic, result.aic + result.count}, {result.bic, result.bic + result.count},
            {result.hqic, result.hqic + result.count}, {result.fpe, result.fpe + result.count},
            result.aic_order, result.bic_order, result.hqic_order, result.fpe_order};
}

GrangerTest granger_causality(const VarModel& model, const std::vector<std::size_t>& caused,
                              const std::vector<std::size_t>& causing, GrangerStatistic kind) {
    const BorrowedModel native(model);
    datamunge_stats_GrangerTest result{};
    base::check(datamunge_stats_granger_causality(&native.data, datamunge_cvec_sz_of(caused.data(), caused.size()),
        datamunge_cvec_sz_of(causing.data(), causing.size()),
        kind == GrangerStatistic::wald ? DATAMUNGE_STATS_GRANGER_WALD : DATAMUNGE_STATS_GRANGER_F, &result));
    return {result.statistic, result.p_value, result.restrictions, result.denominator_df};
}

VarForecast forecast_var(const VarModel& model, std::size_t horizon) {
    const BorrowedModel native(model);
    datamunge_stats_VarForecast result{};
    base::Handle<datamunge_stats_VarForecast, datamunge_stats_VarForecast_clear> owned(&result);
    base::check(datamunge_stats_forecast_var(&native.data, horizon, &result));
    return {matrix(result.mean), matrices(result.covariance)};
}

VarImpulseResponse var_impulse_response(const VarModel& model, std::size_t horizon, const VarIrfOptions& options) {
    const BorrowedModel native(model);
    datamunge_stats_VarImpulseResponse result{};
    base::Handle<datamunge_stats_VarImpulseResponse, datamunge_stats_VarImpulseResponse_clear> owned(&result);
    base::check(datamunge_stats_var_impulse_response(&native.data, horizon,
        {options.orthogonalized, options.draws, options.coverage, options.seed}, &result));
    return {matrices(result.responses), matrices(result.lower), matrices(result.upper), result.orthogonalized, result.coverage};
}

std::vector<linalg::DenseMatrix<double>> var_variance_decomposition(const VarModel& model, std::size_t horizon) {
    const BorrowedModel native(model);
    datamunge_stats_VarMatrices result{};
    base::Handle<datamunge_stats_VarMatrices, datamunge_stats_VarMatrices_clear> owned(&result);
    base::check(datamunge_stats_var_variance_decomposition(&native.data, horizon, &result));
    return matrices(result);
}

} // namespace datamunge::stats
