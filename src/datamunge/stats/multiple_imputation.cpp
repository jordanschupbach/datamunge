/// @file multiple_imputation.cpp
/// @brief Multiple imputation, Rubin's rules and tipping-point analysis (wrapper over multiple_imputation.h).

#include <datamunge/stats/multiple_imputation.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/multiple_imputation.h>

#include <algorithm>
#include <new>

namespace datamunge::stats {
/// @brief Conversions between the C and C++ types.
namespace {

using Matrix = linalg::DenseMatrix<double>; ///< Dense matrix of doubles.

/// @brief Read-only C view of a dense matrix.
datamunge_cmat_f64 cview(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Dense matrix copied from a row-major C array.
Matrix matrix(const double* data, std::size_t rows, std::size_t cols) {
    Matrix m(rows, cols);
    std::copy(data, data + rows * cols, m.data().begin());
    return m;
}

/// @brief Byte flags from a std::vector<bool>.
std::vector<unsigned char> flags(const std::vector<bool>& v) { return {v.begin(), v.end()}; }

/// @brief C options borrowing the arrays held in @p methods, @p rows and the options themselves.
datamunge_stats_MiceOptions c_options(const MiceOptions& o, const std::vector<datamunge_stats_ImputationMethod>& methods,
                                      const std::vector<unsigned char>& rows) {
    return {o.imputations, o.iterations, o.donors, methods.data(), methods.size(), o.shift.data(), o.shift.size(),
            rows.data(),   rows.size(),  o.ridge};
}

/// @brief C method codes.
std::vector<datamunge_stats_ImputationMethod> c_methods(const std::vector<ImputationMethod>& methods) {
    std::vector<datamunge_stats_ImputationMethod> out;
    out.reserve(methods.size());
    for (const auto m : methods)
        out.push_back(m == ImputationMethod::norm ? DATAMUNGE_STATS_IMPUTATION_NORM : DATAMUNGE_STATS_IMPUTATION_PMM);
    return out;
}

/// @brief C++ pooled estimate from its C counterpart.
PooledEstimate pooled(const datamunge_stats_PooledEstimate& e) {
    return {e.estimate, e.within, e.between, e.total,   e.standard_error, e.df,   e.riv,
            e.lambda,   e.fmi,    e.t_value, e.p_value, e.lower,          e.upper};
}

/// @brief Analysis trampoline: copies the callback output into datamunge_alloc() arrays.
datamunge_status analysis_trampoline(void* user, datamunge_cmat_f64 completed, double** estimates, std::size_t* count,
                                     double** covariance, std::size_t* rows, std::size_t* cols) {
    return base::guard([&] {
        Matrix data(completed.rows, completed.cols);
        for (std::size_t i = 0; i < completed.rows; ++i)
            for (std::size_t j = 0; j < completed.cols; ++j)
                data(i, j) = completed.data[static_cast<std::ptrdiff_t>(i) * completed.row_stride +
                                            static_cast<std::ptrdiff_t>(j) * completed.col_stride];
        auto [e, v] = (*static_cast<const ImputedAnalysis*>(user))(data);
        auto* ep = static_cast<double*>(datamunge_calloc(e.empty() ? 1 : e.size(), sizeof(double)));
        auto* vp = static_cast<double*>(datamunge_calloc(v.data().empty() ? 1 : v.data().size(), sizeof(double)));
        if (!ep || !vp) {
            datamunge_free(ep);
            datamunge_free(vp);
            throw std::bad_alloc();
        }
        std::copy(e.begin(), e.end(), ep);
        std::copy(v.data().begin(), v.data().end(), vp);
        *estimates = ep;
        *count = e.size();
        *covariance = vp;
        *rows = v.rows();
        *cols = v.cols();
    });
}

} // namespace

MiceResult mice_impute(const linalg::DenseMatrix<double>& data, random::RandomGenerator& rng, const MiceOptions& options) {
    const auto methods = c_methods(options.methods);
    const auto rows = flags(options.shift_rows);
    const datamunge_stats_MiceOptions o = c_options(options, methods, rows);
    datamunge_stats_MiceResult r{};
    datamunge_status status = DATAMUNGE_OK;
    {
        random::RandomSource source(rng);
        status = datamunge_stats_mice_impute(cview(data), source.get(), &o, &r);
    }
    base::check(status);
    struct Release {
        datamunge_stats_MiceResult* r;
        ~Release() { datamunge_stats_MiceResult_clear(r); }
    } release{&r};
    MiceResult result;
    const std::size_t n = r.rows, p = r.cols, it = r.iterations;
    for (std::size_t m = 0; m < r.imputations; ++m) {
        result.completed.push_back(matrix(r.completed + m * n * p, n, p));
        result.chain_means.push_back(matrix(r.chain_means + m * it * p, it, p));
    }
    result.incomplete_columns.assign(r.incomplete_columns, r.incomplete_columns + r.incomplete_count);
    return result;
}

RubinPooling pool_rubin(const std::vector<std::vector<double>>& estimates, const std::vector<linalg::DenseMatrix<double>>& covariances,
                        double complete_df, double confidence) {
    std::vector<const double*> ep;
    std::vector<std::size_t> sizes;
    for (const auto& e : estimates) {
        ep.push_back(e.data());
        sizes.push_back(e.size());
    }
    std::vector<datamunge_cmat_f64> views;
    for (const auto& c : covariances)
        views.push_back(cview(c));
    if (sizes.empty())
        sizes.push_back(0);
    datamunge_stats_RubinPooling c{};
    base::check(datamunge_stats_pool_rubin(ep.data(), sizes.data(), estimates.size(), views.data(), views.size(),
                                           complete_df, confidence, &c));
    struct Release {
        datamunge_stats_RubinPooling* r;
        ~Release() { datamunge_stats_RubinPooling_clear(r); }
    } release{&c};
    const std::size_t k = c.parameters_count;
    RubinPooling r;
    r.imputations = c.imputations;
    r.complete_df = c.complete_df;
    r.estimate.assign(c.estimate, c.estimate + k);
    r.within = matrix(c.within, k, k);
    r.between = matrix(c.between, k, k);
    for (std::size_t a = 0; a < k; ++a)
        r.parameters.push_back(pooled(c.parameters[a]));
    return r;
}

PooledWaldTest pooled_wald_test(const RubinPooling& pooling, const std::vector<std::size_t>& indices) {
    datamunge_stats_PooledWaldTest c{};
    base::check(datamunge_stats_pooled_wald_test(pooling.estimate.data(), pooling.within.data().data(),
                                                 pooling.between.data().data(), pooling.estimate.size(),
                                                 pooling.imputations, pooling.complete_df, indices.data(),
                                                 indices.size(), &c));
    return {c.statistic, c.df1, c.df2, c.riv, c.p_value};
}

TippingPointResult tipping_point_analysis(const linalg::DenseMatrix<double>& data, const ImputedAnalysis& analysis,
                                          const TippingPointOptions& options) {
    const auto methods = c_methods(options.mice.methods);
    const auto mice_rows = flags(options.mice.shift_rows);
    const auto shifted = flags(options.shifted_rows);
    const datamunge_stats_TippingPointOptions o{options.column,
                                                shifted.data(),
                                                shifted.size(),
                                                options.deltas.data(),
                                                options.deltas.size(),
                                                options.parameter,
                                                options.alpha,
                                                options.complete_df,
                                                c_options(options.mice, methods, mice_rows),
                                                options.seed};
    datamunge_stats_TippingPointResult c{};
    base::check(datamunge_stats_tipping_point_analysis(cview(data), analysis ? analysis_trampoline : nullptr,
                                                       const_cast<ImputedAnalysis*>(&analysis), &o, &c));
    struct Release {
        datamunge_stats_TippingPointResult* r;
        ~Release() { datamunge_stats_TippingPointResult_clear(r); }
    } release{&c};
    TippingPointResult out;
    for (std::size_t k = 0; k < c.count; ++k)
        out.rows.push_back({c.deltas[k], pooled(c.results[k])});
    if (c.has_tipping_delta)
        out.tipping_delta = c.tipping_delta;
    if (c.has_null_delta)
        out.null_delta = c.null_delta;
    return out;
}

} // namespace datamunge::stats
