#pragma once

/// @file balance_impl.hpp
/// @brief Private adapters for the C balance and contrast results.
#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/balance.h>
#include <datamunge/causal/matching.hpp>

namespace datamunge::causal::detail {

/// @brief Borrows a row-major C++ covariate matrix.
/// @param x Matrix that owns the data.
/// @return Read-only view valid for the lifetime of its data.
inline datamunge_cmat_f64 covariate_view(const linalg::DenseMatrix<double>& x) noexcept {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}

/// @brief Copies the owned C diagnostics into independent C++ vectors.
/// @param result Completed native diagnostics.
/// @return Value with independently owned arrays.
inline CovariateBalance balance_value(const datamunge_causal_CovariateBalance& result) {
    if (!result.size) return {};
    return {{result.treated_mean, result.treated_mean + result.size},
            {result.control_mean, result.control_mean + result.size},
            {result.standardized_difference, result.standardized_difference + result.size},
            {result.variance_ratio, result.variance_ratio + result.size},
            {result.ecdf_max, result.ecdf_max + result.size}};
}

/// @brief Copies the fields of a C treatment contrast.
/// @param result Completed native contrast.
/// @return C++ effect with the same estimate and inference.
inline MatchedEffect contrast_value(const datamunge_causal_MatchedEffect& result) noexcept {
    return {result.estimate, result.standard_error, result.df, result.p_value, result.lower, result.upper};
}

} // namespace datamunge::causal::detail
