/// @file smc.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/smc.h).

#include <datamunge/bayes/smc.h>
#include <datamunge/bayes/smc.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::bayes {

/// @brief Implementation helpers local to this translation unit.
namespace {

/// @brief Calls a borrowed SmcLogDensity from C.
/// @param self The SmcLogDensity.
/// @param x Point of @p n values.
/// @param n Dimension.
/// @param value Receives the density.
/// @return The callback status.
datamunge_status density(void* self, const double* x, std::size_t n, double* value) {
    return base::guard([&] { *value = (*static_cast<const SmcLogDensity*>(self))(std::vector<double>(x, x + n)); });
}

/// @brief Prior-sampler context: the borrowed sampler, a C++ SplitMix64 mirrored from the C
///        engine around each call, and the last draw.
struct Prior {
    const SmcPriorSampler* sampler = nullptr; ///< Borrowed sampler.
    random::SplitMix64 rng{0};      ///< Mirror of the run's engine during a call.
    std::vector<double> draw;       ///< Storage published to C.
};

/// @brief Calls the prior sampler with a SplitMix64 holding the C engine's exact state
///        (raw words and normal spare), then copies the advanced state back.
/// @param source The run's source (engine is a datamunge_random_SplitMix64).
/// @param user The Prior context.
/// @param out Receives the draw.
/// @param size Receives its length.
/// @return The callback status.
datamunge_status prior(datamunge_random_Source* source, void* user, const double** out, std::size_t* size) {
    return base::guard([&] {
        auto& p = *static_cast<Prior*>(user);
        auto* engine = static_cast<datamunge_random_SplitMix64*>(source->engine);
        *p.rng.native() = *engine;
        {
            random::RandomSource lend(p.rng);
            lend.get()->has_spare = source->has_spare;
            lend.get()->spare = source->spare;
        }
        p.draw = (*p.sampler)(p.rng);
        *engine = *p.rng.native();
        {
            random::RandomSource lend(p.rng);
            source->has_spare = lend.get()->has_spare;
            source->spare = lend.get()->spare;
        }
        *out = p.draw.data();
        *size = p.draw.size();
    });
}

} // namespace

SmcResult sequential_monte_carlo(const SmcLogDensity& log_prior, const SmcLogDensity& log_likelihood,
                                 const SmcPriorSampler& prior_sampler, const SmcOptions& options) {
    Prior context;
    context.sampler = &prior_sampler;
    const datamunge_bayes_SmcOptions o{options.particles,
                                       options.target_cess,
                                       options.resample_threshold,
                                       options.mcmc_steps,
                                       options.initial_scale,
                                       options.target_acceptance,
                                       options.proposal == SmcProposal::diagonal ? DATAMUNGE_BAYES_SMC_PROPOSAL_DIAGONAL
                                                                                 : DATAMUNGE_BAYES_SMC_PROPOSAL_FULL_COVARIANCE,
                                       options.temperatures.data(),
                                       options.temperatures.size(),
                                       options.max_stages,
                                       options.seed};
    struct Owner {
        datamunge_bayes_SmcResult c{};
        ~Owner() { datamunge_bayes_SmcResult_free(&c); }
    } owner;
    base::check(datamunge_bayes_sequential_monte_carlo(
        {const_cast<SmcLogDensity*>(&log_prior), density}, {const_cast<SmcLogDensity*>(&log_likelihood), density},
        prior, &context, &o, &owner.c));
    const auto& c = owner.c;
    const auto n = c.particle_count, d = c.dim;
    SmcResult out;
    out.particles.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        out.particles.emplace_back(c.particles + i * d, c.particles + (i + 1) * d);
    out.log_weights.assign(c.log_weights, c.log_weights + n);
    out.log_likelihoods.assign(c.log_likelihoods, c.log_likelihoods + n);
    out.log_evidence = c.log_evidence;
    out.ess = c.ess;
    out.stages.reserve(c.stage_count);
    for (std::size_t s = 0; s < c.stage_count; ++s) {
        const auto& g = c.stages[s];
        SmcStage stage;
        stage.temperature = g.temperature;
        stage.log_increment = g.log_increment;
        stage.ess = g.ess;
        stage.resampled = g.resampled;
        stage.acceptance_rate = g.acceptance_rate;
        stage.scale = g.scale;
        stage.ancestors.assign(c.ancestors + g.ancestors_offset, c.ancestors + g.ancestors_offset + g.ancestor_count);
        out.stages.push_back(std::move(stage));
    }
    return out;
}

} // namespace datamunge::bayes
