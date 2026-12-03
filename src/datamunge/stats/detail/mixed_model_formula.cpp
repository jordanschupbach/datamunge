/// @file mixed_model_formula.cpp
/// @brief Random-effects grammar wrappers over the C implementation (mixed_model_formula.h).
#include <datamunge/stats/detail/mixed_model_formula.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/detail/mixed_model_formula.hpp>

namespace datamunge::stats::detail {

std::string mixed_model_trim(const std::string& s) {
    const datamunge_text t = datamunge_stats_detail_mixed_model_trim(base::text(s));
    return std::string(t.data, t.size);
}

std::optional<RandomTermSpan> find_random_effect_span(const std::string& text) {
    int found = 0;
    datamunge_stats_RandomTermSpan span{};
    base::check(datamunge_stats_detail_find_random_effect_span(base::text(text), &found, &span));
    if (!found) return std::nullopt;
    return RandomTermSpan{span.start, span.end, text.substr(span.start + 1, span.end - span.start - 1)};
}

RandomEffectSpec parse_random_effect_rhs(const std::string& rhs) {
    datamunge_stats_RandomEffectSpec c_spec{};
    base::check(datamunge_stats_detail_parse_random_effect_rhs(base::text(rhs), &c_spec));
    const base::CBuffer<datamunge_text> owned(c_spec.slope_vars);
    RandomEffectSpec spec;
    spec.intercept = c_spec.intercept != 0;
    spec.slope_vars.reserve(c_spec.count);
    for (std::size_t i = 0; i < c_spec.count; ++i)
        spec.slope_vars.emplace_back(c_spec.slope_vars[i].data, c_spec.slope_vars[i].size);
    return spec;
}

linalg::DenseMatrix<double> build_lambda(const std::vector<double>& theta, const std::size_t q) {
    linalg::DenseMatrix<double> lambda(q, q, 0.0);
    base::check(datamunge_stats_detail_build_lambda(theta.data(), theta.size(), q,
                                                    datamunge_mat_f64_of(lambda.data().data(), q, q)));
    return lambda;
}

} // namespace datamunge::stats::detail
