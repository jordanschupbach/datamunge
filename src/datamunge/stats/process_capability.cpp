/// @file process_capability.cpp
/// @brief Process capability indices (wrappers over the C API in process_capability.h).

#include <datamunge/stats/process_capability.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/process_capability.h>

namespace datamunge::stats {

namespace {

datamunge_stats_CapabilityOptions to_c(const CapabilityOptions& o) {
    return {o.lsl,
            o.usl,
            o.target,
            static_cast<datamunge_stats_WithinSigma>(o.within),
            o.moving_range_span,
            o.unbiased_overall ? 1 : 0,
            o.confidence};
}

CapabilityIndex from_c(const datamunge_stats_CapabilityIndex& i) { return {i.value, i.lower, i.upper}; }

ProcessCapability from_c(const datamunge_stats_ProcessCapability& c) {
    ProcessCapability r;
    r.n = c.n;
    r.subgroups = c.subgroups;
    r.mean = c.mean;
    r.sigma_within = c.sigma_within;
    r.sigma_overall = c.sigma_overall;
    r.cp = from_c(c.cp);
    r.cpl = from_c(c.cpl);
    r.cpu = from_c(c.cpu);
    r.cpk = from_c(c.cpk);
    r.pp = from_c(c.pp);
    r.ppl = from_c(c.ppl);
    r.ppu = from_c(c.ppu);
    r.ppk = from_c(c.ppk);
    r.cpm = from_c(c.cpm);
    r.expected_ppm_within = c.expected_ppm_within;
    r.expected_ppm_overall = c.expected_ppm_overall;
    r.observed_ppm = c.observed_ppm;
    return r;
}

} // namespace

double range_constant_d2(std::size_t n) {
    double out = 0;
    base::check(datamunge_stats_range_constant_d2(n, &out));
    return out;
}

double sd_constant_c4(std::size_t n) {
    double out = 0;
    base::check(datamunge_stats_sd_constant_c4(n, &out));
    return out;
}

ProcessCapability process_capability(const std::vector<std::vector<double>>& subgroups,
                                     const CapabilityOptions& options) {
    std::vector<double> values;
    std::vector<std::size_t> sizes;
    sizes.reserve(subgroups.size());
    for (const auto& g : subgroups) {
        values.insert(values.end(), g.begin(), g.end());
        sizes.push_back(g.size());
    }
    const auto o = to_c(options);
    datamunge_stats_ProcessCapability c{};
    base::check(datamunge_stats_process_capability(values.data(), sizes.data(), sizes.size(), &o, &c));
    return from_c(c);
}

ProcessCapability process_capability(const std::vector<double>& values, CapabilityOptions options) {
    const auto o = to_c(options);
    datamunge_stats_ProcessCapability c{};
    base::check(datamunge_stats_process_capability_individuals(values.data(), values.size(), &o, &c));
    return from_c(c);
}

} // namespace datamunge::stats
