/** @file study.h
 *  @brief Canonical ODE report studies: six-method decay accuracy, Euler/RK4 step convergence,
 *         RK4 harmonic oscillator energy and the RK4 Lorenz trajectory.
 *
 *  Every study runs the builtin systems of ode_solver.h with default execution limits.
 *  C++: datamunge/ode/study.hpp (ode_decay_comparison and friends) wraps this API.
 */
#ifndef DATAMUNGE_ODE_STUDY_H
#define DATAMUNGE_ODE_STUDY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/ode/ode_solver.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rows of datamunge_ode_decay_comparison(). */
#define DATAMUNGE_ODE_DECAY_COMPARISON_ROWS 6
/** @brief Rows of datamunge_ode_decay_step_study(). */
#define DATAMUNGE_ODE_DECAY_STEP_ROWS 6

/** @brief One method of the y' = -y, y(0) = 1, t in [0, 2] comparison (C++ ODEAccuracyRow). */
typedef struct datamunge_ode_ODEAccuracyRow {
  const char*               name;           /**< Static display name ("Euler", "Midpoint", ...). */
  datamunge_ode_ODEOptions  options;        /**< Numerical controls used. */
  datamunge_ode_ODESolution solution;       /**< Owned trajectory. */
  double                    exact;          /**< exp(-2). */
  double                    absolute_error; /**< |y(2) - exp(-2)|. */
} datamunge_ode_ODEAccuracyRow;

/** @brief Euler and RK4 final errors at one fixed step (C++ ODEOrderRow). */
typedef struct datamunge_ode_ODEOrderRow {
  double step;              /**< Fixed step. */
  double euler_error;       /**< Euler |y(2) - exp(-2)|. */
  double rk4_error;         /**< RK4 |y(2) - exp(-2)|. */
  size_t euler_steps;       /**< Accepted Euler steps. */
  size_t rk4_steps;         /**< Accepted RK4 steps. */
  size_t euler_evaluations; /**< Euler derivative calls. */
  size_t rk4_evaluations;   /**< RK4 derivative calls. */
} datamunge_ode_ODEOrderRow;

/** @brief RK4 (h = 0.01) unit harmonic oscillator from [1, 0] over [0, 20] (C++ ODEOscillatorStudy).
 *  The arrays hold solution.size library-allocated values each. */
typedef struct datamunge_ode_ODEOscillatorStudy {
  datamunge_ode_ODESolution solution;         /**< Owned trajectory. */
  double*                   position;         /**< x per sample. */
  double*                   velocity;         /**< v per sample. */
  double*                   exact_position;   /**< cos(t). */
  double*                   exact_velocity;   /**< -sin(t). */
  double*                   energy_drift;     /**< x*x + v*v - 1. */
  double                    final_energy;     /**< Final x*x + v*v. */
  double                    max_energy_drift; /**< Max |x*x + v*v - 1|. */
  double                    max_state_error;  /**< Max hypot(x - cos t, v + sin t). */
} datamunge_ode_ODEOscillatorStudy;

/** @brief RK4 (h = 0.005) Lorenz (10, 28, 8/3) from [1, 1, 1] over [0, 25] (C++ ODELorenzStudy).
 *  x and z hold solution.size library-allocated values each. */
typedef struct datamunge_ode_ODELorenzStudy {
  datamunge_ode_ODESolution solution; /**< Owned trajectory. */
  double*                   x;        /**< First component per sample. */
  double*                   z;        /**< Third component per sample. */
} datamunge_ode_ODELorenzStudy;

/** @brief Euler, Midpoint, RK4 (h = 0.01), RK45 (h0 = 0.1, tolerances 1e-8), AB4 and PECE4
 *         (h = 0.01) on exponential decay.
 *  @param rows Receives DATAMUNGE_ODE_DECAY_COMPARISON_ROWS rows; release with
 *         datamunge_ode_ODEAccuracyRows_free().
 *  @return DATAMUNGE_OK or a solver error (no rows are then held). */
DATAMUNGE_C_API datamunge_status datamunge_ode_decay_comparison(datamunge_ode_ODEAccuracyRow* rows);

/** @brief Releases the solutions of @p count rows (NULL is allowed). */
DATAMUNGE_C_API void datamunge_ode_ODEAccuracyRows_free(datamunge_ode_ODEAccuracyRow* rows, size_t count);

/** @brief Euler and RK4 at h = 0.1, 0.05, 0.02, 0.01, 0.005 and 0.002 on exponential decay.
 *  @param rows Receives DATAMUNGE_ODE_DECAY_STEP_ROWS rows.
 *  @return DATAMUNGE_OK or a solver error. */
DATAMUNGE_C_API datamunge_status datamunge_ode_decay_step_study(datamunge_ode_ODEOrderRow* rows);

/** @brief The harmonic oscillator study; release with datamunge_ode_ODEOscillatorStudy_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a solver error. */
DATAMUNGE_C_API datamunge_status datamunge_ode_harmonic_study(datamunge_ode_ODEOscillatorStudy* out);

/** @brief Releases an oscillator study's arrays and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_ode_ODEOscillatorStudy_free(datamunge_ode_ODEOscillatorStudy* study);

/** @brief The Lorenz study; release with datamunge_ode_ODELorenzStudy_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or a solver error. */
DATAMUNGE_C_API datamunge_status datamunge_ode_lorenz_study(datamunge_ode_ODELorenzStudy* out);

/** @brief Releases a Lorenz study's arrays and clears it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_ode_ODELorenzStudy_free(datamunge_ode_ODELorenzStudy* study);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ODE_STUDY_H */
