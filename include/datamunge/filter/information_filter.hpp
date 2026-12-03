#pragma once

#include <datamunge/filter/detail/matrix_convert.hpp>
#include <datamunge/filter/kalman_filter.hpp>
#include <datamunge/linalg/dense_matrix.hpp>
#include <datamunge/base/bridge.hpp>
#include <datamunge/filter/information_filter.h>

#include <algorithm>
#include <utility>

#include <stdexcept>
#include <vector>

namespace datamunge::filter {

/// @brief The Information Filter: the algebraic dual of KalmanFilter, tracking the information
///        matrix Y = P^-1 and information vector y = Y x instead of (x, P) directly. Its
///        measurement update is purely ADDITIVE (Y += H^T R^-1 H, y += H^T R^-1 z) -- the
///        classical advantage of this form is that fusing several independent sensors, or
///        distributing a filter across nodes that each see part of the measurement stream, is
///        just summing information contributions, with no matrix inversion per sensor. The
///        time-update (predict) step has no equally simple additive form for general F, so
///        this implementation converts to covariance form, applies the ordinary
///        KalmanFilter-style predict, and converts back -- mathematically exact, and produces
///        IDENTICAL results to KalmanFilter given the same model (the two are the same
///        estimator in a different parameterization, not an approximation of each other).
class InformationFilter {
  public:
    InformationFilter(std::vector<std::vector<double>> F, std::vector<std::vector<double>> H, std::vector<std::vector<double>> Q,
                       std::vector<std::vector<double>> R, std::vector<double> x0, std::vector<std::vector<double>> P0) {
        const auto Fd = detail::to_dense(F), Hd = detail::to_dense(H), Qd = detail::to_dense(Q), Rd = detail::to_dense(R);
        const auto P0d = detail::to_dense(P0);
        base::check(datamunge_filter_InformationFilter_init(
            Fd.data().data(), Fd.rows(), Fd.cols(), Hd.data().data(), Hd.rows(), Hd.cols(), Qd.data().data(), Qd.rows(),
            Qd.cols(), Rd.data().data(), Rd.rows(), Rd.cols(), x0.data(), x0.size(), P0d.data().data(), P0d.rows(),
            P0d.cols(), &c_));
    }
    InformationFilter(const InformationFilter& other) : c_(clone(other.c_)) {}
    InformationFilter(InformationFilter&& other) noexcept : c_(other.c_) { other.c_ = {}; }
    InformationFilter& operator=(InformationFilter other) noexcept {
        std::swap(c_, other.c_);
        return *this;
    }
    ~InformationFilter() { datamunge_filter_InformationFilter_free(&c_); }

    void predict() { base::check(datamunge_filter_InformationFilter_predict(&c_)); }

    /// @brief The additive information-form update: Y += H^T R^-1 H, y += H^T R^-1 z.
    void update(const std::vector<double>& z) {
        base::check(datamunge_filter_InformationFilter_update(&c_, z.data(), z.size()));
    }

    [[nodiscard]] std::vector<double> state() const {
        std::vector<double> x(c_.n);
        base::check(datamunge_filter_InformationFilter_state(&c_, x.data()));
        return x;
    }
    [[nodiscard]] std::vector<std::vector<double>> covariance() const {
        linalg::DenseMatrix<double> P(c_.n, c_.n);
        base::check(datamunge_filter_InformationFilter_covariance(&c_, P.data().data()));
        return detail::to_vector2d(P);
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
    /// @brief Deep copy of a C filter state.
    static datamunge_filter_InformationFilter clone(const datamunge_filter_InformationFilter& f) {
        const auto n = f.n;
        datamunge_filter_InformationFilter out{};
        base::check(datamunge_filter_InformationFilter_init(f.F, n, n, f.H, f.h_rows, n, f.Q, n, n, f.R, f.r_rows,
                                                            f.r_cols, std::vector<double>(n).data(), n,
                                                            identity(n).data(), n, n, &out));
        std::copy(f.Y, f.Y + n * n, out.Y);
        std::copy(f.y, f.y + n, out.y);
        return out;
    }
    /// @brief Row-major n x n identity.
    static std::vector<double> identity(std::size_t n) {
        std::vector<double> I(n * n, 0.0);
        for (std::size_t i = 0; i < n; ++i) I[i * n + i] = 1;
        return I;
    }
    datamunge_filter_InformationFilter c_{};
};

} // namespace datamunge::filter
