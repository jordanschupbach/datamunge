/// @file profile_likelihood.cpp
/// @brief Profile likelihood intervals (wrapper over the C API in profile_likelihood.h).

#include <datamunge/stats/profile_likelihood.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/profile_likelihood.h>

namespace datamunge::stats {

namespace {

datamunge_status profile_trampoline(void* user, double x, double* out) {
    return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(user))(x); });
}

ProfileLikelihoodEndpoint from_c(const datamunge_stats_ProfileLikelihoodEndpoint& e) {
    return {e.value, static_cast<ProfileEndpointStatus>(e.status)};
}

} // namespace

ProfileLikelihoodInterval profile_likelihood_interval(double estimate, const std::function<double(double)>& profile,
                                                      const ProfileLikelihoodOptions& options) {
    const datamunge_stats_ProfileLikelihoodOptions o{options.confidence_level, options.lower_bound,
                                                     options.upper_bound,      options.initial_step,
                                                     options.tolerance,        options.max_expansions,
                                                     options.max_bisections};
    datamunge_stats_ProfileLikelihoodInterval c{};
    base::check(datamunge_stats_profile_likelihood_interval(estimate, profile ? profile_trampoline : nullptr,
                                                            const_cast<std::function<double(double)>*>(&profile),
                                                            &o, &c));
    return {from_c(c.lower), from_c(c.upper), c.likelihood_ratio_cutoff};
}

} // namespace datamunge::stats
