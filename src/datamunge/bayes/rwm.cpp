/// @file rwm.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/rwm.h).

#include <datamunge/bayes/rwm.h>
#include <datamunge/bayes/rwm.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

RandomWalkMetropolis::RandomWalkMetropolis(RWMOptions options) : options_(options) {}

RWMResult RandomWalkMetropolis::sample(optim::ArbitraryFunction& log_posterior, const std::vector<double>& initial_params) const {
    optim::detail::FunctionBridge bridge;
    const datamunge_bayes_RWMOptions o{options_.num_samples,        options_.num_warmup, options_.initial_step_size,
                                       options_.target_accept_rate, options_.seed,       options_.adapt_covariance};
    struct Owner {
        datamunge_bayes_RWMResult c{};
        ~Owner() { datamunge_bayes_RWMResult_free(&c); }
    } owner;
    base::check(datamunge_bayes_rwm_sample(&o, bridge.arbitrary(log_posterior), initial_params.data(),
                                           initial_params.size(), &owner.c));
    const auto& c = owner.c;
    const auto d = c.dim;
    RWMResult result;
    result.samples.reserve(c.sample_count);
    for (std::size_t i = 0; i < c.sample_count; ++i)
        result.samples.emplace_back(c.samples + i * d, c.samples + (i + 1) * d);
    result.accept_rate = c.accept_rate;
    result.final_step_size = c.final_step_size;
    if (c.proposal_covariance) {
        result.proposal_covariance.reserve(d);
        for (std::size_t i = 0; i < d; ++i)
            result.proposal_covariance.emplace_back(c.proposal_covariance + i * d, c.proposal_covariance + (i + 1) * d);
    }
    return result;
}

} // namespace datamunge::bayes
