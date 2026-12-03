/// @file arellano_bond.cpp
/// @brief C++ wrappers over the C difference GMM estimator (datamunge/stats/arellano_bond.h).

#include <datamunge/stats/arellano_bond.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/arellano_bond.h>

#include <algorithm>

namespace datamunge::stats {

ArellanoBondFit fit_arellano_bond(const linalg::DenseMatrix<double>& predictors, const std::vector<double>& response,
    const std::vector<std::int64_t>& unit, const std::vector<std::int64_t>& time, const ArellanoBondOptions& options) {
    std::vector<int> types;
    types.reserve(options.regressor_types.size());
    for (const auto type : options.regressor_types) types.push_back(static_cast<int>(type));
    const datamunge_stats_ArellanoBondOptions o{static_cast<int>(options.step), options.collapse ? 1 : 0,
        options.time_effects ? 1 : 0, options.minimum_outcome_lag, options.maximum_lag, options.max_serial_order,
        options.relative_tolerance, types.data(), types.size()};
    const datamunge_cmat_f64 x{predictors.data().data(), predictors.rows(), predictors.cols(),
                               static_cast<std::ptrdiff_t>(predictors.cols()), 1};
    struct Owned {
        datamunge_stats_ArellanoBondFit f{};
        ~Owned() { datamunge_stats_ArellanoBondFit_free(&f); }
    } c;
    base::check(datamunge_stats_fit_arellano_bond(x, response.data(), response.size(), unit.data(), unit.size(),
                                                  time.data(), time.size(), &o, &c.f));
    const auto& f = c.f;
    ArellanoBondFit result{};
    result.coefficients.assign(f.coefficients, f.coefficients + f.count);
    result.covariance = linalg::DenseMatrix<double>(f.count, f.count);
    std::copy(f.covariance, f.covariance + f.count * f.count, result.covariance.data().begin());
    result.time_levels.assign(f.time_levels, f.time_levels + f.time_level_count);
    result.equation_rows.assign(f.equation_rows, f.equation_rows + f.equation_count);
    result.fitted.assign(f.fitted, f.fitted + f.equation_count);
    result.residuals.assign(f.residuals, f.residuals + f.equation_count);
    result.units = f.units;
    result.instrument_columns = f.instrument_columns;
    result.instrument_rank = f.instrument_rank;
    for (std::size_t i = 0; i < f.serial_count; ++i) {
        const auto& t = f.serial_correlation[i];
        result.serial_correlation.push_back({t.lag, t.pairs, t.statistic, t.p_value});
    }
    if (f.has_hansen)
        result.hansen = ArellanoBondOveridentification{f.hansen_statistic, f.hansen_df, f.hansen_p_value};
    return result;
}

ArellanoBondFit fit_arellano_bond(const std::vector<double>& response, const std::vector<std::int64_t>& unit,
    const std::vector<std::int64_t>& time, const ArellanoBondOptions& options) {
    return fit_arellano_bond(linalg::DenseMatrix<double>(response.size(),0), response, unit, time, options);
}

} // namespace datamunge::stats
