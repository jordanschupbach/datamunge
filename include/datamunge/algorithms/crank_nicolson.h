/** @file crank_nicolson.h
 *  @brief Checked Crank-Nicolson evolution of the homogeneous-Dirichlet heat equation with one
 *         Thomas factorization, complete state traces and sine-mode controls.
 *
 *  C++: datamunge/algorithms/crank_nicolson.hpp wraps this API (datamunge::algorithms::
 *  crank_nicolson_heat, crank_nicolson_heat_trace, heat_sine_mode, heat_profile_error).
 *
 *  Reference: Crank and Nicolson (1947), Proc. Cambridge Philos. Soc. 43, 50-67.
 */
#ifndef DATAMUNGE_ALGORITHMS_CRANK_NICOLSON_H
#define DATAMUNGE_ALGORITHMS_CRANK_NICOLSON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Initial-profile callback: writes u0(@p x) to @p out.
 *  A non-OK status stops the evolution and is returned unchanged. */
typedef datamunge_status (*datamunge_algorithms_heat_profile_fn)(void* user, double x, double* out);

/** @brief Validated uniform heat grid (r = D*dt/(2*dx*dx)). */
typedef struct datamunge_algorithms_HeatGrid {
  double length;       /**< Domain length L. */
  double diffusivity;  /**< Diffusivity D. */
  int interior_points; /**< Interior unknowns nx. */
  double dx;           /**< Spacing L/(nx+1). */
  double dt;           /**< Time step. */
  double r;            /**< Half diffusion ratio. */
  int steps;           /**< Requested steps. */
  double final_time;   /**< steps*dt. */
} datamunge_algorithms_HeatGrid;

/** @brief One time level of a trace (arrays point into the owning trace). */
typedef struct datamunge_algorithms_HeatStep {
  int index;              /**< Completed step number (0: initial sample). */
  double time;            /**< index*dt. */
  const double* profile;  /**< nx+2 values with zero endpoints. */
  const double* rhs;      /**< nx right-hand-side entries; NULL for the initial state. */
  double rms;             /**< RMS of the interior values. */
  double max_abs;         /**< Largest absolute interior value. */
  double scaled_residual; /**< Maximum rowwise normalized solve residual. */
} datamunge_algorithms_HeatStep;

/** @brief Complete states and Thomas factors. Release with datamunge_algorithms_CrankNicolsonHeatTrace_free(). */
typedef struct datamunge_algorithms_CrankNicolsonHeatTrace {
  datamunge_algorithms_HeatGrid grid;   /**< Validated grid. */
  double* coordinates;                  /**< nx+2 coordinates. */
  double* pivots;                       /**< nx pivots, NULL when steps == 0. */
  double* multipliers;                  /**< nx multipliers, NULL when steps == 0. */
  datamunge_algorithms_HeatStep* states; /**< steps+1 states. */
  size_t state_count;                   /**< steps+1. */
  double* profiles;                     /**< Storage behind the state profiles. */
  double* rhs;                          /**< Storage behind the state right-hand sides. */
  size_t factorizations;                /**< One if steps > 0. */
  size_t solves;                        /**< Completed solves. */
  size_t rhs_entries;                   /**< nx*steps. */
} datamunge_algorithms_CrankNicolsonHeatTrace;

/** @brief One sine eigenmode under continuous, semidiscrete and discrete evolution.
 *  Release with datamunge_algorithms_HeatSineMode_free(). */
typedef struct datamunge_algorithms_HeatSineMode {
  datamunge_algorithms_HeatGrid grid; /**< Validated grid. */
  int mode;                           /**< Sine-mode index in [1, nx]. */
  double eigenvalue;                  /**< Discrete heat-operator eigenvalue. */
  double amplification;               /**< One-step CN modal factor. */
  size_t size;                        /**< nx+2, the length of every array. */
  double* coordinates;                /**< Spatial positions. */
  double* initial;                    /**< Unit-amplitude sine at time zero. */
  double* continuous;                 /**< Exact PDE solution at final time. */
  double* semidiscrete;               /**< Method-of-lines solution at final time. */
  double* discrete;                   /**< CN solution at final time. */
} datamunge_algorithms_HeatSineMode;

/** @brief Final nx+2 profile of Crank-Nicolson heat evolution.
 *  @param u0 Initial profile, sampled once per interior point in ascending order (NULL is an error).
 *  @param user Callback data.
 *  @param L Domain length.
 *  @param D Diffusivity.
 *  @param nx Interior points.
 *  @param dt Time step.
 *  @param nsteps Steps.
 *  @param out Receives nx+2 values (library-allocated, release with datamunge_free()).
 *  @param count Receives nx+2.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("heat: empty initial-profile callback",
 *          "heat: invalid grid or time parameters", "heat: nonfinite initial profile");
 *          DATAMUNGE_OVERFLOW ("heat: nonfinite or unrepresentable arithmetic", "heat: rounded grid
 *          loses interior coordinates", "heat: positive ratio underflow", "heat: nonpositive Thomas
 *          pivot"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY; or a callback status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crank_nicolson_heat(datamunge_algorithms_heat_profile_fn u0,
                                                                          void* user, double L, double D, int nx,
                                                                          double dt, int nsteps, double** out,
                                                                          size_t* count);

/** @brief Complete trace of the same evolution.
 *  @param u0 Initial profile callback.
 *  @param user Callback data.
 *  @param L Domain length.
 *  @param D Diffusivity.
 *  @param nx Interior points.
 *  @param dt Time step.
 *  @param nsteps Steps.
 *  @param max_values Budget on (nx+2)(steps+1)+nx*steps stored values; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_crank_nicolson_heat(), plus DATAMUNGE_LENGTH_ERROR
 *          ("heat: complete history budget exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_crank_nicolson_heat_trace(
    datamunge_algorithms_heat_profile_fn u0, void* user, double L, double D, int nx, double dt, int nsteps,
    size_t max_values, datamunge_algorithms_CrankNicolsonHeatTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CrankNicolsonHeatTrace_free(datamunge_algorithms_CrankNicolsonHeatTrace* trace);

/** @brief Continuous, semidiscrete and discrete evolution of sine mode @p mode.
 *  @param L Domain length.
 *  @param D Diffusivity.
 *  @param nx Interior points.
 *  @param mode Mode index in [1, nx].
 *  @param dt Time step.
 *  @param nsteps Steps.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("heat: mode outside [1,nx]", grid errors);
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heat_sine_mode(double L, double D, int nx, int mode, double dt,
                                                                     int nsteps, datamunge_algorithms_HeatSineMode* out);

/** @brief Releases a sine-mode result and zeroes it (NULL is ignored).
 *  @param mode The result. */
DATAMUNGE_C_API void datamunge_algorithms_HeatSineMode_free(datamunge_algorithms_HeatSineMode* mode);

/** @brief Maximum absolute difference of two equal-length finite profiles.
 *  @param actual First profile.
 *  @param actual_size Its length.
 *  @param reference Second profile.
 *  @param reference_size Its length.
 *  @param out Receives the error.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("heat: profile size mismatch",
 *          "heat: nonfinite comparison value"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_heat_profile_error(const double* actual, size_t actual_size,
                                                                         const double* reference,
                                                                         size_t reference_size, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CRANK_NICOLSON_H */
