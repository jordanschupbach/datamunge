/// @file importance_sampling.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/importance_sampling.h).
#include <datamunge/bayes/importance_sampling.h>
#include <datamunge/bayes/importance_sampling.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

ImportanceSampling::ImportanceSampling(ImportanceSamplingOptions options) : options_(options) {}

ImportanceSamplingResult ImportanceSampling::sample(optim::ArbitraryFunction& log_target, const std::vector<double>& proposal_mean,
                                                     const std::vector<std::vector<double>>& proposal_covariance) const {
    std::vector<const double*> rows;
    std::vector<std::size_t> sizes;
    rows.reserve(proposal_covariance.size());
    sizes.reserve(proposal_covariance.size());
    for (const auto& r : proposal_covariance) {
        rows.push_back(r.data());
        sizes.push_back(r.size());
    }
    optim::detail::FunctionBridge bridge;
    const datamunge_bayes_ImportanceSamplingOptions o{options_.num_samples, options_.seed};
    struct Owner {
        datamunge_bayes_ImportanceSamplingResult c{};
        ~Owner() { datamunge_bayes_ImportanceSamplingResult_free(&c); }
    } owner;
    base::check(datamunge_bayes_importance_sample(&o, bridge.arbitrary(log_target), proposal_mean.data(),
                                                  proposal_mean.size(), rows.data(), sizes.data(), rows.size(),
                                                  &owner.c));
    const auto& c = owner.c;
    const auto d = c.dim;
    ImportanceSamplingResult result;
    result.samples.reserve(c.sample_count);
    for (std::size_t i = 0; i < c.sample_count; ++i)
        result.samples.emplace_back(c.samples + i * d, c.samples + (i + 1) * d);
    result.normalized_weights.assign(c.normalized_weights, c.normalized_weights + c.sample_count);
    result.effective_sample_size = c.effective_sample_size;
    result.log_evidence = c.log_evidence;
    return result;
}

double gaussian_importance_efficiency(const double scale, const int dimension) {
    double out = 0;
    base::check(datamunge_bayes_gaussian_importance_efficiency(scale, dimension, &out));
    return out;
}

} // namespace datamunge::bayes
