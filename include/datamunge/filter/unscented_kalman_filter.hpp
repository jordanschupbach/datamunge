#pragma once

#include <datamunge/filter/detail/matrix_convert.hpp>
#include <datamunge/filter/detail/vector_function_c.hpp>
#include <datamunge/filter/unscented_kalman_filter.h>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/filter/vector_function.hpp>
#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/linalg/lu.hpp>

#include <stdexcept>
#include <vector>

namespace datamunge::filter {

/// @brief The Unscented Kalman Filter: propagates a small deterministic set of "sigma points"
///        through the true nonlinear f/h (rather than linearizing f/h itself, as
///        ExtendedKalmanFilter does), then reconstructs the predicted mean/covariance from the
///        propagated points' weighted statistics. Captures nonlinearity to (at least) second
///        order without ever needing a Jacobian -- generally more accurate than EKF for
///        strongly nonlinear models, at the cost of 2n+1 function evaluations per step instead
///        of one. Exactly reproduces KalmanFilter's result when @p f and @p h are linear.
class UnscentedKalmanFilter {
  public:
    UnscentedKalmanFilter(VectorFunction& f, VectorFunction& h, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R,
                           std::vector<double> x0, std::vector<std::vector<double>> P0, double alpha = 1e-3, double beta = 2.0,
                           double kappa = 0.0)
    {
        const auto Qd = detail::to_dense(Q), Rd = detail::to_dense(R), P0d = detail::to_dense(P0);
        base::check(datamunge_filter_UnscentedKalmanFilter_init(
            detail::c_function(f), detail::c_function(h), Qd.data().data(), Qd.rows(), Qd.cols(), Rd.data().data(),
            Rd.rows(), Rd.cols(), x0.data(), x0.size(), P0d.data().data(), P0d.rows(), P0d.cols(), alpha, beta, kappa,
            &c_));
    }
    UnscentedKalmanFilter(const UnscentedKalmanFilter& other) {
        base::check(datamunge_filter_UnscentedKalmanFilter_clone(&other.c_, &c_));
    }
    UnscentedKalmanFilter(UnscentedKalmanFilter&& other) noexcept : c_(other.c_) { other.c_ = {}; }
    UnscentedKalmanFilter& operator=(UnscentedKalmanFilter other) noexcept {
        std::swap(c_, other.c_);
        return *this;
    }
    ~UnscentedKalmanFilter() { datamunge_filter_UnscentedKalmanFilter_free(&c_); }

    void predict() { base::check(datamunge_filter_UnscentedKalmanFilter_predict(&c_)); }

    void update(const std::vector<double>& z) {
        base::check(datamunge_filter_UnscentedKalmanFilter_update(&c_, z.data(), z.size()));
    }

    [[nodiscard]] std::vector<double> state() const { return std::vector<double>(c_.x, c_.x + c_.x_size); }
    [[nodiscard]] std::vector<std::vector<double>> covariance() const {
        std::vector<std::vector<double>> P(c_.n, std::vector<double>(c_.n));
        for (std::size_t i = 0; i < c_.n; ++i) std::copy(c_.P + i * c_.n, c_.P + (i + 1) * c_.n, P[i].begin());
        return P;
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
    datamunge_filter_UnscentedKalmanFilter c_{};
};

} // namespace datamunge::filter
