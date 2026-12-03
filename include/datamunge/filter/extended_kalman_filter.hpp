#pragma once

#include <datamunge/filter/detail/matrix_convert.hpp>
#include <datamunge/filter/detail/vector_function_c.hpp>
#include <datamunge/filter/extended_kalman_filter.h>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/filter/vector_function.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/linalg/lu.hpp>

#include <stdexcept>
#include <vector>

namespace datamunge::filter {

namespace detail {
/// @brief The Jacobian of @p fn at @p x via central finite differences (step @p h per
///        coordinate) -- avoids requiring callers to hand-derive analytic derivatives for
///        every custom nonlinear model, matching this module's uniform "just supply f/h as a
///        VectorFunction" interface across EKF/UKF/EnKF/ParticleFilter (only EKF actually
///        needs a Jacobian; it's kept private to this file rather than a public utility since
///        nothing else in the module needs it).
inline linalg::DenseMatrix<double> numerical_jacobian(VectorFunction& fn, const std::vector<double>& x, double h) {
    const datamunge_filter_VectorFunction c = c_function(fn);
    double* J = nullptr;
    std::size_t m = 0;
    const auto st = datamunge_filter_numerical_jacobian(&c, x.data(), x.size(), h, &J, &m);
    base::CBuffer<double> owned(J);
    base::check(st);
    linalg::DenseMatrix<double> out(m, x.size());
    std::copy(J, J + m * x.size(), out.data().begin());
    return out;
}
} // namespace detail

/// @brief The Extended Kalman Filter: the standard first-order generalization of KalmanFilter
///        to a nonlinear model x_k = f(x_{k-1}) + w_k, z_k = h(x_k) + v_k -- linearizes f and h
///        (via numerical Jacobians, see detail::numerical_jacobian()) about the current state
///        estimate at every step and otherwise runs the exact same predict/update algebra as
///        the linear filter. Exactly reproduces KalmanFilter's result when @p f and @p h
///        happen to be linear (their Jacobian is then the same constant matrix everywhere).
class ExtendedKalmanFilter {
  public:
    ExtendedKalmanFilter(VectorFunction& f, VectorFunction& h, std::vector<std::vector<double>> Q, std::vector<std::vector<double>> R,
                          std::vector<double> x0, std::vector<std::vector<double>> P0, double jacobian_step = 1e-5)
    {
        const auto Qd = detail::to_dense(Q), Rd = detail::to_dense(R), P0d = detail::to_dense(P0);
        base::check(datamunge_filter_ExtendedKalmanFilter_init(
            detail::c_function(f), detail::c_function(h), Qd.data().data(), Qd.rows(), Qd.cols(), Rd.data().data(),
            Rd.rows(), Rd.cols(), x0.data(), x0.size(), P0d.data().data(), P0d.rows(), P0d.cols(), jacobian_step, &c_));
    }
    ExtendedKalmanFilter(const ExtendedKalmanFilter& other) {
        base::check(datamunge_filter_ExtendedKalmanFilter_clone(&other.c_, &c_));
    }
    ExtendedKalmanFilter(ExtendedKalmanFilter&& other) noexcept : c_(other.c_) { other.c_ = {}; }
    ExtendedKalmanFilter& operator=(ExtendedKalmanFilter other) noexcept {
        std::swap(c_, other.c_);
        return *this;
    }
    ~ExtendedKalmanFilter() { datamunge_filter_ExtendedKalmanFilter_free(&c_); }

    void predict() { base::check(datamunge_filter_ExtendedKalmanFilter_predict(&c_)); }

    void update(const std::vector<double>& z) {
        base::check(datamunge_filter_ExtendedKalmanFilter_update(&c_, z.data(), z.size()));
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
    datamunge_filter_ExtendedKalmanFilter c_{};
};

} // namespace datamunge::filter
