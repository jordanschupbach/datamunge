/// @file nuts.cpp
/// @brief C++ wrappers over the C No-U-Turn Sampler (nuts.h).
#include <datamunge/bayes/nuts.h>
#include <datamunge/bayes/nuts.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::bayes {

namespace {

/// @brief The C settings for @p o.
datamunge_bayes_NUTSOptions c_options(const NUTSOptions& o) {
    return {o.num_samples,        o.num_warmup,      o.max_tree_depth, o.initial_step_size,
            o.target_accept_rate, o.max_delta_error, o.seed};
}

/// @brief Copies @p rows x @p dim row-major values into nested vectors.
std::vector<std::vector<double>> rows(const double* data, std::size_t count, std::size_t dim) {
    std::vector<std::vector<double>> out;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) out.emplace_back(data + i * dim, data + (i + 1) * dim);
    return out;
}

/// @brief Converts (without freeing) one C result.
NUTSResult convert(const datamunge_bayes_NUTSResult& c) {
    NUTSResult r;
    r.samples         = rows(c.samples, c.sample_count, c.dim);
    r.accept_rate     = c.accept_rate;
    r.final_step_size = c.final_step_size;
    r.num_divergences = c.num_divergences;
    r.divergent.assign(c.divergent, c.divergent + c.sample_count);
    r.tree_depth.assign(c.tree_depth, c.tree_depth + c.sample_count);
    r.n_leapfrog.assign(c.n_leapfrog, c.n_leapfrog + c.sample_count);
    r.energy.assign(c.energy, c.energy + c.sample_count);
    r.accept_stat.assign(c.accept_stat, c.accept_stat + c.sample_count);
    r.warmup_samples = rows(c.warmup_samples, c.warmup_count, c.dim);
    r.warmup_step_size.assign(c.warmup_step_size, c.warmup_step_size + c.warmup_count);
    r.warmup_accept_stat.assign(c.warmup_accept_stat, c.warmup_accept_stat + c.warmup_count);
    r.warmup_tree_depth.assign(c.warmup_tree_depth, c.warmup_tree_depth + c.warmup_count);
    return r;
}

} // namespace

NUTS::NUTS(NUTSOptions options) : options_(options) {}

NUTSResult NUTS::sample(optim::DifferentiableFunction& log_posterior, const std::vector<double>& initial_params) const {
    const auto                    o = c_options(options_);
    optim::detail::FunctionBridge bridge(&initial_params);
    const auto                    table = bridge.differentiable(log_posterior);
    datamunge_bayes_NUTSResult    c{};
    base::check(datamunge_bayes_nuts_sample(&o, &table, initial_params.data(), initial_params.size(), &c));
    base::Handle<datamunge_bayes_NUTSResult, datamunge_bayes_NUTSResult_free> owned(&c);
    return convert(c);
}

std::vector<NUTSResult> NUTS::sample_chains(optim::DifferentiableFunction& log_posterior,
                                            const std::vector<double>& initial_params,
                                            const std::size_t num_chains) const {
    const auto                    o = c_options(options_);
    optim::detail::FunctionBridge bridge(&initial_params);
    const auto                    table = bridge.differentiable(log_posterior);
    std::vector<datamunge_bayes_NUTSResult> c(num_chains);
    base::check(datamunge_bayes_nuts_sample_chains(&o, &table, initial_params.data(), initial_params.size(),
                                                   num_chains, c.data()));
    struct Release {
        std::vector<datamunge_bayes_NUTSResult>& v; ///< Results to free.
        ~Release() {
            for (auto& r : v) datamunge_bayes_NUTSResult_free(&r);
        }
    } release{c};
    std::vector<NUTSResult> chains;
    chains.reserve(num_chains);
    for (const auto& r : c) chains.push_back(convert(r));
    return chains;
}

} // namespace datamunge::bayes
