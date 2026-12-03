#pragma once

#include <datamunge/filter/detail/matrix_convert.hpp>
#include <datamunge/filter/detail/vector_function_c.hpp>
#include <datamunge/filter/particle_filter.h>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/filter/vector_function.hpp>
#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/linalg/lu.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace datamunge::filter {

/// @brief A bootstrap particle filter (Sequential Importance Resampling): the fully general,
///        non-Gaussian generalization of the Kalman family -- represents the state's entire
///        posterior distribution as a weighted swarm of sample points rather than assuming any
///        particular family of distribution (Gaussian, etc.), so it remains correct even for
///        strongly non-Gaussian or multimodal posteriors where every other filter in this
///        module (which all assume approximately-Gaussian beliefs) can fail. Costs scale with
///        particle count and can need many particles in high dimensions ("the curse of
///        dimensionality" for particle filters) -- EnsembleKalmanFilter is usually preferred
///        for high-dimensional problems where the Gaussian assumption is acceptable.
class ParticleFilter {
  public:
    ParticleFilter(VectorFunction& f, VectorFunction& h, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R,
                    std::vector<double> x0, std::vector<std::vector<double>> P0, int num_particles = 200, unsigned seed = 42)
    {
        const auto Qd = detail::to_dense(Q), Rd = detail::to_dense(R);
        if (num_particles < 2)  // reported before P0 is converted, as before
            base::check(datamunge_filter_ParticleFilter_init(detail::c_function(f), detail::c_function(h), nullptr, 0, 0,
                                                             nullptr, 0, 0, nullptr, 0, nullptr, 0, 0, num_particles,
                                                             seed, &c_));
        const auto P0d = detail::to_dense(P0);
        base::check(datamunge_filter_ParticleFilter_init(
            detail::c_function(f), detail::c_function(h), Qd.data().data(), Qd.rows(), Qd.cols(), Rd.data().data(),
            Rd.rows(), Rd.cols(), x0.data(), x0.size(), P0d.data().data(), P0d.rows(), P0d.cols(), num_particles, seed,
            &c_));
        sync();
    }
    ParticleFilter(const ParticleFilter& other)
        : weighted_particles_(other.weighted_particles_), weighted_weights_(other.weighted_weights_),
          particles_(other.particles_), weights_(other.weights_) {
        base::check(datamunge_filter_ParticleFilter_clone(&other.c_, &c_));
    }
    ParticleFilter(ParticleFilter&& other) noexcept
        : weighted_particles_(std::move(other.weighted_particles_)), weighted_weights_(std::move(other.weighted_weights_)),
          particles_(std::move(other.particles_)), weights_(std::move(other.weights_)), c_(other.c_) {
        other.c_ = {};
    }
    ParticleFilter& operator=(ParticleFilter other) noexcept {
        std::swap(c_, other.c_);
        weighted_particles_.swap(other.weighted_particles_);
        weighted_weights_.swap(other.weighted_weights_);
        particles_.swap(other.particles_);
        weights_.swap(other.weights_);
        return *this;
    }
    ~ParticleFilter() { datamunge_filter_ParticleFilter_free(&c_); }

    /// @brief Propagates every particle through the nonlinear f, each perturbed by an
    ///        independently-sampled draw from N(0, Q). Weights are untouched (the transition
    ///        density cancels out of the importance weight for this proposal, the standard
    ///        bootstrap-filter simplification).
    void predict() {
        const auto st = datamunge_filter_ParticleFilter_predict(&c_);
        sync();  // particles change one at a time, also on failure
        base::check(st);
    }

    /// @brief Reweights every particle by its Gaussian (N(h(x), R)) observation likelihood
    ///        given @p z, normalizes the weights, then resamples the whole swarm from the
    ///        resulting weighted distribution (multinomial resampling, done unconditionally
    ///        every step -- simpler than the adaptive "resample only when the effective sample
    ///        size drops" scheme real-time systems often use, at the cost of extra Monte Carlo
    ///        noise from resampling more often than strictly necessary).
    void update(const std::vector<double>& z) {
        base::check(datamunge_filter_ParticleFilter_update(&c_, z.data(), z.size()));
        sync();
    }

    /// @brief The current particles (after the last resampling, or the initial draw).
    /// @return One state vector per particle.
    /// @par Example
    /// @code
    /// struct Id : dm::filter::VectorFunction { std::vector<double> evaluate(const std::vector<double>& x) override { return x; } } f, h;
    /// dm::filter::ParticleFilter pf(f, h, {{1}}, {{1}}, {0}, {{1}}, 50);
    /// pf.predict(); pf.update({0.5});
    /// std::println("{} {}", pf.particles().size(), pf.effective_sample_size() <= 50); // 50 true
    /// @endcode
    /// @see weights(), weighted_particles()
    [[nodiscard]] const std::vector<std::vector<double>>& particles() const noexcept { return particles_; }

    /// @brief The current normalized weights (uniform after resampling).
    /// @return One weight per particle.
    /// @see particles()
    [[nodiscard]] const std::vector<double>& weights() const noexcept { return weights_; }

    /// @brief The particles of the last update() as they were weighted, before resampling. Empty
    ///        before the first update().
    /// @return One state vector per particle.
    /// @see weighted_weights(), effective_sample_size()
    [[nodiscard]] const std::vector<std::vector<double>>& weighted_particles() const noexcept { return weighted_particles_; }

    /// @brief The normalized weights of the last update() before resampling. Empty before the
    ///        first update().
    /// @return One weight per particle, summing to 1.
    /// @see weighted_particles(), effective_sample_size()
    [[nodiscard]] const std::vector<double>& weighted_weights() const noexcept { return weighted_weights_; }

    /// @brief Effective sample size 1 / Σ wᵢ² of the last update's weights (the particle count
    ///        before the first update).
    /// @return A value between 1 and the particle count.
    /// @par References
    /// - A. Kong, J. S. Liu and W. H. Wong (1994). Sequential imputations and Bayesian missing data problems. JASA 89, 278–288.
    /// @see weighted_weights()
    [[nodiscard]] double effective_sample_size() const {
        return datamunge_filter_ParticleFilter_effective_sample_size(&c_);
    }

    [[nodiscard]] std::vector<double> state() const {
        std::vector<double> mean(c_.particle_sizes[0]);
        base::check(datamunge_filter_ParticleFilter_state(&c_, mean.data()));
        return mean;
    }

    [[nodiscard]] std::vector<std::vector<double>> covariance() const {
        const std::size_t n = c_.particle_sizes[0];
        std::vector<double> P(n * n);
        base::check(datamunge_filter_ParticleFilter_covariance(&c_, P.data()));
        std::vector<std::vector<double>> out(n, std::vector<double>(n));
        for (std::size_t i = 0; i < n; ++i) std::copy(P.begin() + i * n, P.begin() + (i + 1) * n, out[i].begin());
        return out;
    }

    [[nodiscard]] std::vector<KalmanState> filter(const std::vector<std::vector<double>>& measurements) {
        std::vector<KalmanState> result;
        result.reserve(measurements.size());
        for (const auto& z : measurements) {
            predict();
            update(z);
            result.push_back(KalmanState{state(), covariance()});
        }
        return result;
    }

  private:
    std::vector<std::vector<double>> weighted_particles_;  ///< Particles of the last update before resampling.
    std::vector<double> weighted_weights_;                 ///< Their normalized weights.

    std::vector<std::vector<double>> particles_;           ///< Mirror of the C particles.
    std::vector<double> weights_;                          ///< Mirror of the C weights.
    datamunge_filter_ParticleFilter c_{};                  ///< The C filter (owner of the state).

    /// @brief Refreshes the C++ mirrors (returned by reference) from the C state.
    void sync() {
        auto set = [](double* const* p, const std::size_t* sizes, std::size_t count) {
            std::vector<std::vector<double>> out;
            if (!p) return out;
            out.reserve(count);
            for (std::size_t i = 0; i < count; ++i) out.emplace_back(p[i], p[i] + sizes[i]);
            return out;
        };
        auto particles = set(c_.particles, c_.particle_sizes, c_.count);
        auto weighted = set(c_.weighted_particles, c_.weighted_particle_sizes, c_.count);
        std::vector<double> weights(c_.weights, c_.weights + c_.count);
        std::vector<double> weighted_weights;
        if (c_.weighted_weights) weighted_weights.assign(c_.weighted_weights, c_.weighted_weights + c_.count);
        particles_.swap(particles);
        weighted_particles_.swap(weighted);
        weights_.swap(weights);
        weighted_weights_.swap(weighted_weights);
    }
};

} // namespace datamunge::filter
