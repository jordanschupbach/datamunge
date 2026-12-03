/// @file hmc.cpp
/// @brief C++ wrappers over the C HMC sampler and Gaussian acceptance (hmc.h).
#include <datamunge/bayes/hmc.h>
#include <datamunge/bayes/hmc.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

HMC::HMC(HMCOptions options) : options_(options) {}

HMCResult HMC::sample(optim::DifferentiableFunction& log_posterior, const std::vector<double>& initial_params) const {
    const datamunge_bayes_HMCOptions o{options_.num_samples,       options_.num_warmup,
                                       options_.num_leapfrog_steps, options_.initial_step_size,
                                       options_.target_accept_rate, options_.seed};
    optim::detail::FunctionBridge bridge(&initial_params);
    const auto                    table = bridge.differentiable(log_posterior);
    datamunge_bayes_HMCResult     c{};
    base::check(datamunge_bayes_hmc_sample(&o, &table, initial_params.data(), initial_params.size(), &c));
    base::Handle<datamunge_bayes_HMCResult, datamunge_bayes_HMCResult_free> owned(&c);
    HMCResult result;
    result.samples.reserve(c.sample_count);
    for (std::size_t s = 0; s < c.sample_count; ++s)
        result.samples.emplace_back(c.samples + s * c.dim, c.samples + (s + 1) * c.dim);
    result.accept_rate     = c.accept_rate;
    result.final_step_size = c.final_step_size;
    return result;
}

double leapfrog_gaussian_acceptance(const double step_size, const std::size_t num_steps, const double sd,
                                   const std::size_t angles) {
    double out = 0.0;
    base::check(datamunge_bayes_leapfrog_gaussian_acceptance(step_size, num_steps, sd, angles, &out));
    return out;
}

} // namespace datamunge::bayes
