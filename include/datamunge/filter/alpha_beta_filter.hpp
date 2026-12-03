#pragma once

#include <datamunge/base/bridge.hpp>
#include <datamunge/filter/alpha_beta_filter.h>

#include <stdexcept>
#include <vector>

namespace datamunge::filter {

/// @brief The position/velocity estimate returned by AlphaBetaFilter at each step.
struct AlphaBetaState {
    double position{0.0};
    double velocity{0.0};
};

/// @brief The constant-gain alpha-beta ("g-h") filter: a constant-velocity tracker that uses
///        the SAME predict/correct structure as KalmanFilter, but with fixed gains alpha
///        (position correction) and beta (velocity correction) instead of a covariance-driven
///        Kalman gain -- it is exactly the steady-state behavior a 1D constant-velocity
///        KalmanFilter converges to once its covariance stops changing, with the covariance
///        bookkeeping stripped out entirely. Far cheaper per step (no matrices at all) at the
///        cost of not adapting its gain to changing noise conditions the way a real Kalman
///        filter does.
class AlphaBetaFilter {
  public:
    AlphaBetaFilter(double alpha, double beta, double dt, double x0 = 0.0, double v0 = 0.0) {
        base::check(datamunge_filter_AlphaBetaFilter_init(&s_, alpha, beta, dt, x0, v0));
    }

    /// @brief Predicts one step ahead, then corrects toward measurement @p z: x_pred = x +
    ///        v*dt; residual = z - x_pred; x = x_pred + alpha*residual; v += (beta/dt)*residual.
    void update(double z) { datamunge_filter_AlphaBetaFilter_update(&s_, z); }

    [[nodiscard]] double position() const { return s_.x; }
    [[nodiscard]] double velocity() const { return s_.v; }
    /// @brief The position-correction gain alpha.
    /// @return The value passed to the constructor.
    [[nodiscard]] double alpha() const noexcept { return s_.alpha; }
    /// @brief The velocity-correction gain beta.
    /// @return The value passed to the constructor.
    [[nodiscard]] double beta() const noexcept { return s_.beta; }
    /// @brief The time step between measurements.
    /// @return The value passed to the constructor.
    [[nodiscard]] double dt() const noexcept { return s_.dt; }

    [[nodiscard]] std::vector<AlphaBetaState> filter(const std::vector<double>& measurements) {
        std::vector<datamunge_filter_AlphaBetaState> states(measurements.size());
        datamunge_filter_AlphaBetaFilter_filter(&s_, measurements.data(), measurements.size(), states.data());
        std::vector<AlphaBetaState> result;
        result.reserve(states.size());
        for (const auto& st : states) result.push_back(AlphaBetaState{st.position, st.velocity});
        return result;
    }

  private:
    datamunge_filter_AlphaBetaFilter s_{};
};

/// @brief The position/velocity/acceleration estimate returned by AlphaBetaGammaFilter.
struct AlphaBetaGammaState {
    double position{0.0};
    double velocity{0.0};
    double acceleration{0.0};
};

/// @brief The constant-gain alpha-beta-gamma filter: AlphaBetaFilter's constant-ACCELERATION
///        generalization (a 3-state g-h-k filter), adding a third fixed gain gamma for the
///        acceleration correction. Same fixed-gain-vs-adaptive-Kalman-gain tradeoff as
///        AlphaBetaFilter, one derivative order higher.
class AlphaBetaGammaFilter {
  public:
    AlphaBetaGammaFilter(double alpha, double beta, double gamma, double dt, double x0 = 0.0, double v0 = 0.0, double a0 = 0.0) {
        base::check(datamunge_filter_AlphaBetaGammaFilter_init(&s_, alpha, beta, gamma, dt, x0, v0, a0));
    }

    void update(double z) { datamunge_filter_AlphaBetaGammaFilter_update(&s_, z); }

    [[nodiscard]] double position() const { return s_.x; }
    [[nodiscard]] double velocity() const { return s_.v; }
    [[nodiscard]] double acceleration() const { return s_.a; }
    /// @brief The position-correction gain alpha.
    /// @return The value passed to the constructor.
    [[nodiscard]] double alpha() const noexcept { return s_.alpha; }
    /// @brief The velocity-correction gain beta.
    /// @return The value passed to the constructor.
    [[nodiscard]] double beta() const noexcept { return s_.beta; }
    /// @brief The acceleration-correction gain gamma.
    /// @return The value passed to the constructor.
    [[nodiscard]] double gamma() const noexcept { return s_.gamma; }
    /// @brief The time step between measurements.
    /// @return The value passed to the constructor.
    [[nodiscard]] double dt() const noexcept { return s_.dt; }

    [[nodiscard]] std::vector<AlphaBetaGammaState> filter(const std::vector<double>& measurements) {
        std::vector<datamunge_filter_AlphaBetaGammaState> states(measurements.size());
        datamunge_filter_AlphaBetaGammaFilter_filter(&s_, measurements.data(), measurements.size(), states.data());
        std::vector<AlphaBetaGammaState> result;
        result.reserve(states.size());
        for (const auto& st : states) result.push_back(AlphaBetaGammaState{st.position, st.velocity, st.acceleration});
        return result;
    }

  private:
    datamunge_filter_AlphaBetaGammaFilter s_{};
};

} // namespace datamunge::filter
