/// @file rosenbaum.cpp
/// @brief Signed-rank, sign and m-test sensitivity bounds, sensitivity values and amplification
///        (C++ wrappers over rosenbaum.h).
#include <datamunge/causal/rosenbaum.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/rosenbaum.h>

namespace datamunge::causal {
/// @brief Implementation helpers local to this translation unit.
namespace {
/// @brief Copies a C bound into the C++ struct.
/// @param c The C bound.
/// @return The C++ bound.
RosenbaumBound from_c(const datamunge_causal_RosenbaumBound& c) {
    RosenbaumBound b;
    b.gamma = c.gamma;
    b.statistic = c.statistic;
    b.expectation = c.expectation;
    b.variance = c.variance;
    b.deviate = c.deviate;
    b.p_upper = c.p_upper;
    b.p_lower = c.p_lower;
    return b;
}
} // namespace

RosenbaumBound rosenbaum_wilcoxon(const std::vector<double>& differences, double gamma) {
    datamunge_causal_RosenbaumBound c{};
    base::check(datamunge_causal_rosenbaum_wilcoxon(differences.data(), differences.size(), gamma, &c));
    return from_c(c);
}

RosenbaumBound rosenbaum_sign_test(std::size_t treated_events, std::size_t control_events, double gamma) {
    datamunge_causal_RosenbaumBound c{};
    base::check(datamunge_causal_rosenbaum_sign_test(treated_events, control_events, gamma, &c));
    return from_c(c);
}

RosenbaumBound rosenbaum_m_test(const linalg::DenseMatrix<double>& sets, double gamma, const MTestOptions& options) {
    const datamunge_causal_MTestOptions o{options.inner, options.trim, options.scale_quantile, options.shift};
    datamunge_causal_RosenbaumBound c{};
    base::check(datamunge_causal_rosenbaum_m_test(sets.data().data(), sets.rows(), sets.cols(), gamma, &o, &c));
    return from_c(c);
}

double rosenbaum_sensitivity_value(const std::function<double(double)>& upper_p_value, double alpha,
                                   double max_gamma) {
    const auto trampoline = [](double gamma, double* p, void* user) -> datamunge_status {
        return base::guard([&] { *p = (*static_cast<const std::function<double(double)>*>(user))(gamma); });
    };
    double out = 0;
    base::check(datamunge_causal_rosenbaum_sensitivity_value(
        trampoline, const_cast<std::function<double(double)>*>(&upper_p_value), alpha, max_gamma, &out));
    return out;
}

double rosenbaum_amplify(double gamma, double lambda) {
    double out = 0;
    base::check(datamunge_causal_rosenbaum_amplify(gamma, lambda, &out));
    return out;
}

} // namespace datamunge::causal
