/// @file hawkes.cpp
/// @brief C++ API over the C implementation (datamunge/stats/hawkes.h).
#include <datamunge/stats/hawkes.h>
#include <datamunge/stats/hawkes.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {

namespace {
/// @brief C view of the parameters.
/// @param p Parameters.
/// @return The C struct.
datamunge_stats_HawkesParameters cparams(const HawkesParameters& p) { return {p.mu, p.alpha, p.beta}; }
} // namespace

double hawkes_log_likelihood(const std::vector<double>& times, const HawkesParameters& params, double end_time) {
    const auto p = cparams(params);
    double out = 0;
    base::check(datamunge_stats_hawkes_log_likelihood(times.data(), times.size(), &p, end_time, &out));
    return out;
}

HawkesFit hawkes_fit(const std::vector<double>& times, const HawkesFitOptions& options) {
    const datamunge_stats_HawkesFitOptions o{options.end_time, options.max_iterations};
    datamunge_stats_HawkesFit c{};
    base::check(datamunge_stats_hawkes_fit(times.data(), times.size(), &o, &c));
    HawkesFit f;
    f.parameters = {c.parameters.mu, c.parameters.alpha, c.parameters.beta};
    f.standard_errors = {c.standard_errors[0], c.standard_errors[1], c.standard_errors[2]};
    f.log_likelihood = c.log_likelihood;
    f.branching_ratio = c.branching_ratio;
    f.aic = c.aic;
    f.iterations = c.iterations;
    f.converged = c.converged;
    return f;
}

std::vector<double> hawkes_simulate(const HawkesParameters& params, double end_time, std::uint64_t seed) {
    const auto p = cparams(params);
    double* raw = nullptr;
    std::size_t n = 0;
    base::check(datamunge_stats_hawkes_simulate(&p, end_time, seed, &raw, &n));
    struct Owner {
        double* p;
        ~Owner() { datamunge_free(p); }
    } owner{raw};
    return std::vector<double>(raw, raw + n);
}

std::vector<double> hawkes_residuals(const std::vector<double>& times, const HawkesParameters& params) {
    const auto p = cparams(params);
    std::vector<double> out(times.size());
    base::check(datamunge_stats_hawkes_residuals(times.data(), times.size(), &p, out.data()));
    return out;
}

} // namespace datamunge::stats
