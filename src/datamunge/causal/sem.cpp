/// @file sem.cpp
/// @brief C++ wrapper for native linear Gaussian structural equations.

#include "sem_impl.hpp"

#include <datamunge/base/bridge.hpp>

#ifndef __GLIBCXX__
#include <random>
#endif

namespace datamunge::causal {

/// @brief Private conversions for structural equations.
namespace {

/// @brief Transcribes a sparse C++ intervention list in caller order.
std::vector<datamunge_causal_SEMIntervention> native_fixed(const Intervention& fixed) {
    std::vector<datamunge_causal_SEMIntervention> nodes;
    nodes.reserve(fixed.size());
    for (const auto& [node, value] : fixed) nodes.push_back({node, value});
    return nodes;
}

#ifndef __GLIBCXX__
/// @brief Preserves the seeded standard normal stream of the host C++ library.
struct LegacyNormal {
    std::mt19937_64 engine; ///< Raw engine.
    std::normal_distribution<double> distribution; ///< Host normal sampler.
};

/// @brief Adapts a host normal sampler to the native draw source.
datamunge_status legacy_next(void* data, double* out) {
    return base::guard([&] {
        auto& state = *static_cast<LegacyNormal*>(data);
        *out = state.distribution(state.engine);
    });
}
#endif

} // namespace

LinearSEM::LinearSEM(const DAG& graph)
    : graph_(graph), coefficients_(graph.size(), graph.size(), 0.0),
      intercepts_(graph.size()), variances_(graph.size()) {}

LinearSEM fit_linear_sem(const DAG& graph, const linalg::DenseMatrix<double>& data) {
    LinearSEM model(graph);
    const auto n = graph.size();
    base::check(datamunge_causal_fit_linear_sem(DAGAccess::get(graph),
        datamunge_cmat_f64_of(data.data().data(), data.rows(), data.cols()),
        datamunge_mat_f64_of(model.coefficients_.data().data(), n, n),
        datamunge_vec_f64_of(model.intercepts_.data(), n), datamunge_vec_f64_of(model.variances_.data(), n)));
    return model;
}

SEMMoments LinearSEM::moments(const Intervention& intervention) const {
    const auto nodes = native_fixed(intervention);
    const auto model = native_sem(*this);
    const auto n = graph_.size();
    SEMMoments result{std::vector<double>(n), linalg::DenseMatrix<double>(n, n)};
    base::check(datamunge_causal_LinearSEM_moments(&model, nodes.data(), nodes.size(),
        datamunge_vec_f64_of(result.mean.data(), n), datamunge_mat_f64_of(result.covariance.data().data(), n, n)));
    return result;
}

linalg::DenseMatrix<double> LinearSEM::sample(std::size_t n, std::uint64_t seed, const Intervention& intervention) const {
    const auto nodes = native_fixed(intervention);
    const auto model = native_sem(*this);
    linalg::DenseMatrix<double> draws(n, graph_.size());
    const auto view = datamunge_mat_f64_of(draws.data().data(), draws.rows(), draws.cols());
#ifdef __GLIBCXX__
    base::check(datamunge_causal_LinearSEM_sample(&model, seed, nodes.data(), nodes.size(), view));
#else
    LegacyNormal state{std::mt19937_64(seed), {}};
    base::check(datamunge_causal_LinearSEM_sample_from(&model, legacy_next, &state, nodes.data(), nodes.size(), view));
#endif
    return draws;
}

double LinearSEM::total_effect(std::size_t exposure, std::size_t outcome) const {
    const auto model = native_sem(*this);
    double result;
    base::check(datamunge_causal_LinearSEM_total_effect(&model, exposure, outcome, &result));
    return result;
}

std::vector<double> LinearSEM::counterfactual(const std::vector<double>& observed, const Intervention& intervention) const {
    const auto nodes = native_fixed(intervention);
    const auto model = native_sem(*this);
    std::vector<double> result(graph_.size());
    base::check(datamunge_causal_LinearSEM_counterfactual(&model,
        datamunge_cvec_f64_of(observed.data(), observed.size()), nodes.data(), nodes.size(),
        datamunge_vec_f64_of(result.data(), result.size())));
    return result;
}

} // namespace datamunge::causal
