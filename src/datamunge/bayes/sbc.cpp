/// @file sbc.cpp
/// @brief Rank computation, binned chi-squared and ECDF uniformity tests for simulation-based calibration
///        (C++ wrappers over sbc.h).
#include <datamunge/bayes/sbc.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/bayes/sbc.h>

#include <exception>

namespace datamunge::bayes {
/// @brief Implementation helpers local to this translation unit.
namespace {
/// @brief Callback context: the borrowed C++ callbacks, a C++ SplitMix64 mirrored from the C engine
///        around each call, and storage published to C.
struct Context {
    const SbcPriorDraw* prior = nullptr;      ///< Borrowed prior sampler.
    const SbcSimulator* simulate = nullptr;   ///< Borrowed simulator.
    const SbcFit* fit = nullptr;              ///< Borrowed fit.
    random::SplitMix64 rng{0};                ///< Mirror of the run's engine during a call.
    std::vector<double> theta;                ///< Last prior draw.
    std::vector<double> data;                 ///< Last dataset.
    std::vector<std::vector<double>> draws;   ///< Last posterior draws.
    std::vector<const double*> rows;          ///< Row pointers of draws.
    std::vector<std::size_t> sizes;           ///< Row lengths of draws.
};

/// @brief Copies the C engine and normal spare into the mirror.
/// @param c The context.
/// @param source The run's source.
void pull(Context& c, datamunge_random_Source* source) {
    *c.rng.native() = *static_cast<datamunge_random_SplitMix64*>(source->engine);
    random::RandomSource lend(c.rng);
    lend.get()->has_spare = source->has_spare;
    lend.get()->spare = source->spare;
}

/// @brief Copies the mirror's engine and normal spare back to the C source.
/// @param c The context.
/// @param source The run's source.
void push(Context& c, datamunge_random_Source* source) {
    *static_cast<datamunge_random_SplitMix64*>(source->engine) = *c.rng.native();
    random::RandomSource lend(c.rng);
    source->has_spare = lend.get()->has_spare;
    source->spare = lend.get()->spare;
}

datamunge_status prior_cb(datamunge_random_Source* source, void* user, const double** theta, std::size_t* dim) {
    return base::guard([&] {
        auto& c = *static_cast<Context*>(user);
        pull(c, source);
        c.theta = (*c.prior)(c.rng);
        push(c, source);
        *theta = c.theta.data();
        *dim = c.theta.size();
    });
}

datamunge_status simulate_cb(const double*, std::size_t, datamunge_random_Source* source, void* user,
                             const double** data, std::size_t* size) {
    return base::guard([&] {
        auto& c = *static_cast<Context*>(user);
        pull(c, source);
        c.data = (*c.simulate)(c.theta, c.rng);
        push(c, source);
        *data = c.data.data();
        *size = c.data.size();
    });
}

datamunge_status fit_cb(const double*, std::size_t, datamunge_random_Source* source, void* user,
                        const double* const** rows, const std::size_t** row_sizes, std::size_t* count, bool* failed) {
    return base::guard([&] {
        auto& c = *static_cast<Context*>(user);
        pull(c, source);
        try {
            c.draws = (*c.fit)(c.data, c.rng);
        } catch (const std::exception&) {
            push(c, source);
            *failed = true;
            return;
        }
        push(c, source);
        c.rows.resize(c.draws.size());
        c.sizes.resize(c.draws.size());
        for (std::size_t k = 0; k < c.draws.size(); ++k) {
            c.rows[k] = c.draws[k].data();
            c.sizes[k] = c.draws[k].size();
        }
        *rows = c.rows.data();
        *row_sizes = c.sizes.data();
        *count = c.draws.size();
    });
}

/// @brief Owns a C result.
struct ResultOwner {
    datamunge_bayes_SbcResult r{};
    ~ResultOwner() { datamunge_bayes_SbcResult_free(&r); }
};

/// @brief Owns a C band.
struct BandOwner {
    datamunge_bayes_EcdfBand b{};
    ~BandOwner() { datamunge_bayes_EcdfBand_free(&b); }
};
} // namespace

SbcResult simulation_based_calibration(const SbcPriorDraw& prior, const SbcSimulator& simulate, const SbcFit& fit,
                                       const SbcOptions& options) {
    Context ctx;
    ctx.prior = &prior;
    ctx.simulate = &simulate;
    ctx.fit = &fit;
    const datamunge_bayes_SbcOptions o{options.replications, options.bins, options.ecdf_simulations, options.seed};
    ResultOwner c;
    base::check(datamunge_bayes_simulation_based_calibration(prior_cb, simulate_cb, fit_cb, &ctx, &o, &c.r));
    SbcResult out;
    out.posterior_draws = c.r.posterior_draws;
    out.failures = c.r.failures;
    out.parameters.resize(c.r.parameter_count);
    for (std::size_t j = 0; j < c.r.parameter_count; ++j) {
        const auto& s = c.r.parameters[j];
        auto& p = out.parameters[j];
        p.ranks.assign(s.ranks, s.ranks + s.rank_count);
        p.histogram.assign(s.histogram, s.histogram + s.bins);
        p.chi_squared = s.chi_squared;
        p.chi_squared_p_value = s.chi_squared_p_value;
        p.ecdf_max_deviation = s.ecdf_max_deviation;
        p.ecdf_p_value = s.ecdf_p_value;
        p.mean_rank_fraction = s.mean_rank_fraction;
    }
    return out;
}

EcdfBand uniform_ecdf_band(std::size_t n, std::size_t points, double alpha, std::size_t simulations, std::uint64_t seed) {
    BandOwner c;
    base::check(datamunge_bayes_uniform_ecdf_band(n, points, alpha, simulations, seed, &c.b));
    EcdfBand band;
    band.z.assign(c.b.z, c.b.z + c.b.count);
    band.lower.assign(c.b.lower, c.b.lower + c.b.count);
    band.upper.assign(c.b.upper, c.b.upper + c.b.count);
    band.gamma = c.b.gamma;
    return band;
}

} // namespace datamunge::bayes
