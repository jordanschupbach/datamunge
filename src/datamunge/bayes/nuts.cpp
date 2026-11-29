/// @file nuts.cpp
/// @brief The No-U-Turn Sampler (Hoffman and Gelman 2014, Algorithm 3) with per-draw diagnostics.

#include <datamunge/bayes/nuts.hpp>

#include <datamunge/bayes/detail/dual_averaging.hpp>
#include <datamunge/bayes/detail/leapfrog.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

namespace datamunge::bayes {

/// @brief U-turn test and recursive trajectory doubling.
namespace {

using detail::hamiltonian;
using detail::leapfrog_step;
using detail::LeapfrogState;

/// @brief True while the trajectory ends still move apart: (q+ - q-).r- >= 0 and (q+ - q-).r+ >= 0.
bool no_u_turn(const std::vector<double>& theta_minus, const std::vector<double>& theta_plus,
               const std::vector<double>& r_minus, const std::vector<double>& r_plus) {
    double dot_minus = 0.0, dot_plus = 0.0;
    for (std::size_t i = 0; i < theta_minus.size(); ++i) {
        const double diff = theta_plus[i] - theta_minus[i];
        dot_minus += diff * r_minus[i];
        dot_plus += diff * r_plus[i];
    }
    return dot_minus >= 0.0 && dot_plus >= 0.0;
}

/// @brief Summary of one (sub)tree of the doubling procedure.
struct TreeResult {
    LeapfrogState minus;              ///< Leftmost state.
    LeapfrogState plus;               ///< Rightmost state.
    std::vector<double> proposal;     ///< Position sampled from the subtree.
    std::size_t n_valid{0};           ///< States inside the slice.
    bool valid{true};                 ///< False once the subtree diverged or made a U-turn.
    bool diverged{false};             ///< True if any leapfrog step diverged.
    double alpha_sum{0.0};            ///< Sum of acceptance statistics over leaves.
    std::size_t n_alpha{0};           ///< Number of leaves (leapfrog steps).
};

/// @brief Recursively doubles the trajectory in direction v from `state`, `j` levels deep (2^j
/// leapfrog steps), tracking the slice variable log_u and reporting whether the (sub)tree
/// stayed within the slice / hasn't diverged / hasn't made a U-turn.
TreeResult build_tree(optim::DifferentiableFunction& log_posterior, const LeapfrogState& state, const double log_u,
                      const int v, const std::size_t j, const double step_size, const double h0,
                      const double max_delta_error, std::mt19937_64& rng) {
    if (j == 0) {
        const LeapfrogState next = leapfrog_step(log_posterior, state, static_cast<double>(v) * step_size);
        const double h1 = hamiltonian(log_posterior, next.q, next.p);

        TreeResult result;
        result.minus = next;
        result.plus = next;
        result.proposal = next.q;
        result.n_valid = (log_u <= -h1) ? 1 : 0;
        result.valid = std::isfinite(h1) && (log_u < max_delta_error + (-h1));
        result.diverged = !result.valid;
        result.alpha_sum = std::isfinite(h1) ? std::min(1.0, std::exp(h0 - h1)) : 0.0;
        result.n_alpha = 1;
        return result;
    }

    TreeResult result = build_tree(log_posterior, state, log_u, v, j - 1, step_size, h0, max_delta_error, rng);

    if (result.valid) {
        TreeResult other;
        if (v == -1) {
            other = build_tree(log_posterior, result.minus, log_u, v, j - 1, step_size, h0, max_delta_error, rng);
            result.minus = other.minus;
        } else {
            other = build_tree(log_posterior, result.plus, log_u, v, j - 1, step_size, h0, max_delta_error, rng);
            result.plus = other.plus;
        }

        const std::size_t n_total = result.n_valid + other.n_valid;
        if (n_total > 0) {
            std::uniform_real_distribution<double> unif01(0.0, 1.0);
            const double accept_prob = static_cast<double>(other.n_valid) / static_cast<double>(n_total);
            if (unif01(rng) < accept_prob) result.proposal = other.proposal;
        }
        result.alpha_sum += other.alpha_sum;
        result.n_alpha += other.n_alpha;
        result.n_valid = n_total;
        result.valid = other.valid && no_u_turn(result.minus.q, result.plus.q, result.minus.p, result.plus.p);
        result.diverged = result.diverged || other.diverged;
    }

    return result;
}

} // namespace

NUTS::NUTS(NUTSOptions options) : options_(options) {}

NUTSResult NUTS::sample(optim::DifferentiableFunction& log_posterior, const std::vector<double>& initial_params) const {
    const std::size_t d = initial_params.size();
    std::mt19937_64 rng(options_.seed);
    std::normal_distribution<double> normal(0.0, 1.0);
    std::uniform_real_distribution<double> unif01(0.0, 1.0);

    std::vector<double> q = initial_params;
    detail::DualAveraging adaptation(options_.initial_step_size, options_.target_accept_rate);
    double step_size = options_.initial_step_size;

    NUTSResult result;
    result.samples.reserve(options_.num_samples);
    result.divergent.reserve(options_.num_samples);
    result.tree_depth.reserve(options_.num_samples);
    result.n_leapfrog.reserve(options_.num_samples);
    result.energy.reserve(options_.num_samples);
    double accept_stat_sum = 0.0;
    const std::size_t total_iters = options_.num_warmup + options_.num_samples;

    for (std::size_t iter = 0; iter < total_iters; ++iter) {
        std::vector<double> r0(d);
        for (double& v : r0) v = normal(rng);
        const double h0 = hamiltonian(log_posterior, q, r0);
        const double log_u = -h0 + std::log(unif01(rng));

        LeapfrogState minus{q, r0};
        LeapfrogState plus{q, r0};
        std::vector<double> proposal = q;
        std::size_t n = 1;
        bool s = true;
        std::size_t j = 0;
        double alpha_sum = 0.0;
        std::size_t n_alpha = 0;
        bool diverged = false;

        while (s && j < options_.max_tree_depth) {
            const int v = (unif01(rng) < 0.5) ? -1 : 1;
            TreeResult subtree;
            if (v == -1) {
                subtree = build_tree(log_posterior, minus, log_u, v, j, step_size, h0, options_.max_delta_error, rng);
                minus = subtree.minus;
            } else {
                subtree = build_tree(log_posterior, plus, log_u, v, j, step_size, h0, options_.max_delta_error, rng);
                plus = subtree.plus;
            }

            if (subtree.valid && subtree.n_valid > 0) {
                const double accept_prob = std::min(1.0, static_cast<double>(subtree.n_valid) / static_cast<double>(n));
                if (unif01(rng) < accept_prob) proposal = subtree.proposal;
            }
            n += subtree.n_valid;
            alpha_sum += subtree.alpha_sum;
            n_alpha += subtree.n_alpha;
            diverged = diverged || subtree.diverged;
            s = subtree.valid && no_u_turn(minus.q, plus.q, minus.p, plus.p);
            ++j;
        }

        q = proposal;
        if (diverged) ++result.num_divergences;
        const double iter_accept_stat = n_alpha > 0 ? alpha_sum / static_cast<double>(n_alpha) : 0.0;
        accept_stat_sum += iter_accept_stat;

        if (iter < options_.num_warmup) {
            result.warmup_samples.push_back(q);
            result.warmup_step_size.push_back(step_size);
            result.warmup_accept_stat.push_back(iter_accept_stat);
            result.warmup_tree_depth.push_back(static_cast<int>(j));
            adaptation.update(iter_accept_stat);
            step_size = adaptation.step_size();
            if (iter + 1 == options_.num_warmup) step_size = adaptation.finalized_step_size();
        } else {
            result.samples.push_back(q);
            result.divergent.push_back(diverged ? 1 : 0);
            result.tree_depth.push_back(static_cast<int>(j));
            result.n_leapfrog.push_back(static_cast<int>(n_alpha));
            result.energy.push_back(h0);
            result.accept_stat.push_back(iter_accept_stat);
        }
    }

    result.accept_rate = accept_stat_sum / static_cast<double>(total_iters);
    result.final_step_size = step_size;
    return result;
}

std::vector<NUTSResult> NUTS::sample_chains(optim::DifferentiableFunction& log_posterior,
                                            const std::vector<double>& initial_params,
                                            const std::size_t num_chains) const {
    if (num_chains == 0) throw std::invalid_argument("NUTS::sample_chains: num_chains must be at least 1");
    std::vector<NUTSResult> chains;
    chains.reserve(num_chains);
    for (std::size_t k = 0; k < num_chains; ++k) {
        NUTSOptions opts = options_;
        opts.seed = options_.seed + k;
        chains.push_back(NUTS(opts).sample(log_posterior, initial_params));
    }
    return chains;
}

} // namespace datamunge::bayes
