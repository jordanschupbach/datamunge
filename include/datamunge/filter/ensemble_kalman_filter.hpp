#pragma once

#include <datamunge/filter/detail/matrix_convert.hpp>
#include <datamunge/filter/detail/vector_function_c.hpp>
#include <datamunge/filter/ensemble_kalman_filter.h>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/filter/vector_function.hpp>
#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/linalg/lu.hpp>

#include <random>
#include <stdexcept>
#include <vector>

namespace datamunge::filter {

/// @brief The (stochastic, "perturbed observations") Ensemble Kalman Filter: represents the
///        state distribution as a finite ensemble of sample state vectors rather than an
///        explicit mean/covariance, propagating each member through the true nonlinear f
///        (plus sampled process noise) and estimating the covariances the Kalman update needs
///        from the ensemble's own sample statistics. Like UnscentedKalmanFilter, needs no
///        Jacobian; unlike it, scales to very high-dimensional states (the classical use case
///        this filter was designed for -- e.g. geophysical data assimilation with millions of
///        state variables) since its cost scales with ensemble size, not state dimension
///        squared/cubed. Statistical, not exact: converges toward the optimal (linear-Gaussian
///        case: KalmanFilter's) estimate as @p ensemble_size grows, with Monte Carlo sampling
///        noise at any finite size.
class EnsembleKalmanFilter {
  public:
    EnsembleKalmanFilter(VectorFunction& f, VectorFunction& h, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R,
                          std::vector<double> x0, std::vector<std::vector<double>> P0, int ensemble_size = 100, unsigned seed = 42)
    {
        const auto Qd = detail::to_dense(Q), Rd = detail::to_dense(R);
        if (ensemble_size < 2)  // reported before P0 is converted, as before
            base::check(datamunge_filter_EnsembleKalmanFilter_init(detail::c_function(f), detail::c_function(h), nullptr,
                                                                   0, 0, nullptr, 0, 0, nullptr, 0, nullptr, 0, 0,
                                                                   ensemble_size, seed, &c_));
        const auto P0d = detail::to_dense(P0);
        base::check(datamunge_filter_EnsembleKalmanFilter_init(
            detail::c_function(f), detail::c_function(h), Qd.data().data(), Qd.rows(), Qd.cols(), Rd.data().data(),
            Rd.rows(), Rd.cols(), x0.data(), x0.size(), P0d.data().data(), P0d.rows(), P0d.cols(), ensemble_size, seed,
            &c_));
    }
    EnsembleKalmanFilter(const EnsembleKalmanFilter& other) {
        base::check(datamunge_filter_EnsembleKalmanFilter_clone(&other.c_, &c_));
    }
    EnsembleKalmanFilter(EnsembleKalmanFilter&& other) noexcept : c_(other.c_) { other.c_ = {}; }
    EnsembleKalmanFilter& operator=(EnsembleKalmanFilter other) noexcept {
        std::swap(c_, other.c_);
        return *this;
    }
    ~EnsembleKalmanFilter() { datamunge_filter_EnsembleKalmanFilter_free(&c_); }

    void predict() { base::check(datamunge_filter_EnsembleKalmanFilter_predict(&c_)); }

    void update(const std::vector<double>& z) {
        base::check(datamunge_filter_EnsembleKalmanFilter_update(&c_, z.data(), z.size()));
    }

    [[nodiscard]] std::vector<double> state() const {
        std::vector<double> mean(c_.member_sizes[0]);
        base::check(datamunge_filter_EnsembleKalmanFilter_state(&c_, mean.data()));
        return mean;
    }

    [[nodiscard]] std::vector<std::vector<double>> covariance() const {
        const std::size_t n = c_.member_sizes[0];
        std::vector<double> P(n * n);
        base::check(datamunge_filter_EnsembleKalmanFilter_covariance(&c_, P.data()));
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
    datamunge_filter_EnsembleKalmanFilter c_{};
};

} // namespace datamunge::filter
