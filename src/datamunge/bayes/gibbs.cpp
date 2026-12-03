/// @file gibbs.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/gibbs.h).

#include <datamunge/bayes/gibbs.h>
#include <datamunge/bayes/gibbs.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

GibbsSampler::GibbsSampler(GibbsOptions options) : options_(options) {}

GibbsResult GibbsSampler::sample(optim::ArbitraryFunction& log_posterior, const std::vector<double>& initial_params) const {
    optim::detail::FunctionBridge bridge;
    const datamunge_bayes_GibbsOptions o{options_.num_samples, options_.num_warmup, options_.initial_step_sizes.data(),
                                         options_.initial_step_sizes.size(), options_.target_accept_rate, options_.seed};
    struct Owner {
        datamunge_bayes_GibbsResult c{};
        ~Owner() { datamunge_bayes_GibbsResult_free(&c); }
    } owner;
    base::check(datamunge_bayes_gibbs_sample(&o, bridge.arbitrary(log_posterior), initial_params.data(),
                                             initial_params.size(), &owner.c));
    const auto& c = owner.c;
    const auto d = c.dim;
    GibbsResult result;
    result.samples.reserve(c.sample_count);
    for (std::size_t i = 0; i < c.sample_count; ++i)
        result.samples.emplace_back(c.samples + i * d, c.samples + (i + 1) * d);
    result.accept_rates.assign(c.accept_rates, c.accept_rates + d);
    result.final_step_sizes.assign(c.final_step_sizes, c.final_step_sizes + d);
    return result;
}

} // namespace datamunge::bayes
