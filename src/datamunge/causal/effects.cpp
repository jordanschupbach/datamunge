/// @file effects.cpp
/// @brief C++ adapters for native treatment effect point estimators.
#include <datamunge/causal/effects.hpp>
#include <datamunge/causal/effects.h>

#include "balance_impl.hpp"

namespace datamunge::causal {

/// @brief Conversions private to the effect adapters.
namespace {
/// @brief Copies a native estimate into the C++ value type.
/// @param fit Native binary treatment estimate.
/// @return Equivalent C++ estimate.
BinaryATE effect_value(const datamunge_causal_BinaryATE& fit) {
    return {fit.difference_in_means, fit.g_computation, fit.ipw, fit.aipw, fit.min_propensity, fit.max_propensity};
}
} // namespace

BinaryATE binary_ate(const std::vector<double>& y, const std::vector<int>& a, const std::vector<double>& e,
                     const std::vector<double>& m0, const std::vector<double>& m1) {
    datamunge_causal_BinaryATE fit{};
    base::check(datamunge_causal_binary_ate(base::cview(y), base::cview(a), base::cview(e),
                                           base::cview(m0), base::cview(m1), &fit));
    return effect_value(fit);
}

BinaryATE fit_binary_ate(const std::vector<double>& y, const std::vector<int>& a, const linalg::DenseMatrix<double>& x) {
    datamunge_causal_BinaryATE fit{};
    base::check(datamunge_causal_fit_binary_ate(base::cview(y), base::cview(a), detail::covariate_view(x), &fit));
    return effect_value(fit);
}

double difference_in_differences(const std::vector<double>& before, const std::vector<double>& after,
                                 const std::vector<int>& a) {
    double effect{};
    base::check(datamunge_causal_difference_in_differences(base::cview(before), base::cview(after), base::cview(a), &effect));
    return effect;
}

InstrumentalEffect two_stage_least_squares(const std::vector<double>& y, const std::vector<double>& x,
                                          const linalg::DenseMatrix<double>& instruments,
                                          const linalg::DenseMatrix<double>& controls) {
    datamunge_causal_InstrumentalEffect fit{};
    base::check(datamunge_causal_two_stage_least_squares(base::cview(y), base::cview(x),
        detail::covariate_view(instruments), detail::covariate_view(controls), &fit));
    return {fit.effect, fit.first_stage_f};
}

} // namespace datamunge::causal
