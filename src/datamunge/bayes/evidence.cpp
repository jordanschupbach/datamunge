/// @file evidence.cpp
/// @brief Optimal bridge iteration and variance-corrected power-posterior quadrature
///        (wrappers over datamunge/bayes/evidence.h).

#include <datamunge/bayes/evidence.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/evidence.h>

namespace datamunge::bayes {

/// @brief Conversions to the C structs.
namespace {

std::vector<datamunge_bayes_BridgeLogDensities> densities(const std::vector<BridgeLogDensities>& sample) {
    std::vector<datamunge_bayes_BridgeLogDensities> out;
    out.reserve(sample.size());
    for (const auto& d : sample) out.push_back({d.log_joint, d.log_proposal});
    return out;
}

ThermodynamicIntegrationResult integration_result(const datamunge_bayes_ThermodynamicIntegrationResult& r) {
    return {r.log_evidence, r.trapezoidal, r.discretization_error};
}

} // namespace

BridgeSamplingResult bridge_sampling(const std::vector<BridgeLogDensities>& posterior,
                                     const std::vector<BridgeLogDensities>& proposal,
                                     double tolerance, std::size_t max_iterations) {
    const auto p = densities(posterior);
    const auto q = densities(proposal);
    datamunge_bayes_BridgeSamplingResult r{};
    base::check(datamunge_bayes_bridge_sampling(p.data(), p.size(), q.data(), q.size(), tolerance, max_iterations, &r));
    return {r.log_evidence, r.overlap, r.posterior_weight_ess, r.proposal_weight_ess, r.final_log_change,
            r.iterations, r.converged != 0};
}

ThermodynamicIntegrationResult thermodynamic_integration(const std::vector<PowerPosteriorRung>& ladder) {
    std::vector<datamunge_bayes_PowerPosteriorRung> rungs;
    rungs.reserve(ladder.size());
    for (const auto& r : ladder) rungs.push_back({r.inverse_temperature, r.mean_log_likelihood, r.variance_log_likelihood});
    datamunge_bayes_ThermodynamicIntegrationResult r{};
    base::check(datamunge_bayes_thermodynamic_integration(rungs.data(), rungs.size(), &r));
    return integration_result(r);
}

ThermodynamicIntegrationResult thermodynamic_integration(
    const std::vector<double>& inverse_temperatures, const std::vector<std::vector<double>>& log_likelihood_draws) {
    std::vector<const double*> rows;
    std::vector<std::size_t> sizes;
    rows.reserve(log_likelihood_draws.size());
    sizes.reserve(log_likelihood_draws.size());
    for (const auto& d : log_likelihood_draws) {
        rows.push_back(d.data());
        sizes.push_back(d.size());
    }
    datamunge_bayes_ThermodynamicIntegrationResult r{};
    base::check(datamunge_bayes_thermodynamic_integration_draws(inverse_temperatures.data(), inverse_temperatures.size(),
                                                                rows.data(), sizes.data(), rows.size(), &r));
    return integration_result(r);
}

} // namespace datamunge::bayes
