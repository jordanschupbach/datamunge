/** @file random_restart_hill_climbing.h
 *  @brief Bounded random-restart coordinate hill climbing (maximization) with counted work,
 *         optional proposal history, and a one-dimensional objective grid sampler.
 *
 *  Start points come from the historical xorshift stream (13, 7, 17; top 53 bits on [0, 1)).
 *  C++: datamunge/algorithms/random_restart_hill_climbing.hpp wraps this API
 *  (datamunge::algorithms::hill_climb_run, hill_climb_trace, random_restart_hill_climbing,
 *  hill_wave_objective, hill_objective_grid).
 */
#ifndef DATAMUNGE_ALGORITHMS_RANDOM_RESTART_HILL_CLIMBING_H
#define DATAMUNGE_ALGORITHMS_RANDOM_RESTART_HILL_CLIMBING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Objective: writes f(x) to @p out; a non-OK status aborts the search with that status.
 *  @param ctx Caller context.
 *  @param x Point (@p d coordinates).
 *  @param d Dimension.
 *  @param out Receives the objective value (must be finite). */
typedef datamunge_status (*datamunge_algorithms_HillObjective)(void* ctx, const double* x, size_t d, double* out);

/** @brief Search policies (C++ defaults: 50, 1, 0.1, 1e-9, 1000000, 1000000, 100000, 1024; zero
 *         disables a cap). */
typedef struct datamunge_algorithms_HillClimbOptions {
  size_t restarts;          /**< Random starts. */
  uint64_t seed;            /**< xorshift seed (zero maps to 0x9E3779B97F4A7C15). */
  double step_fraction;     /**< Positive fraction of the widest box side for the initial step. */
  double minimum_step;      /**< Positive stopping step. */
  size_t max_evaluations;   /**< Objective calls. */
  size_t max_trace_entries; /**< 3d + 1 per record. */
  size_t max_restarts;      /**< Restart policy. */
  size_t max_dimensions;    /**< Dimension policy. */
} datamunge_algorithms_HillClimbOptions;

/** @brief One initial evaluation or coordinate proposal. Its before/candidate/after points are
 *         result->step_points[values_offset + {0, d, 2d} ...]. */
typedef struct datamunge_algorithms_HillClimbStep {
  size_t restart;         /**< Restart id. */
  size_t coordinate;      /**< Proposal coordinate (d for an initial sample). */
  double step;            /**< Current step magnitude. */
  bool initial;           /**< Initial random-point record. */
  bool evaluated;         /**< Candidate was in bounds and evaluated. */
  bool accepted;          /**< Candidate adopted (true for initial records). */
  size_t values_offset;   /**< Start of the 3d point block in step_points. */
  double value_before;    /**< Objective before. */
  double candidate_value; /**< Objective at the candidate (0 when not evaluated). */
  double value_after;     /**< Objective after. */
} datamunge_algorithms_HillClimbStep;

/** @brief Best point and work. Release with datamunge_algorithms_HillClimbRun_free(). */
typedef struct datamunge_algorithms_HillClimbRun {
  double* best_x;                           /**< Best point (d entries; NULL when not found). */
  size_t dimension;                         /**< d. */
  double best_value;                        /**< Best value (0 when not found). */
  bool found;                               /**< At least one start evaluated. */
  size_t evaluations;                       /**< Objective calls. */
  size_t proposals;                         /**< Coordinate proposals, including bound skips. */
  size_t accepted;                          /**< Improving proposals accepted. */
  size_t shrinks;                           /**< Step halvings. */
  datamunge_algorithms_HillClimbStep* steps; /**< Records (trace only). */
  size_t step_count;                        /**< Number of records. */
  double* step_points;                      /**< Record point blocks. */
} datamunge_algorithms_HillClimbRun;

/** @brief Sampled one-dimensional objective. Release with datamunge_algorithms_HillGrid_free(). */
typedef struct datamunge_algorithms_HillGrid {
  double* x;            /**< Grid coordinates. */
  double* values;       /**< Objective values. */
  size_t count;         /**< Number of samples. */
  double maximum_x;     /**< First grid point with the largest value. */
  double maximum_value; /**< Largest value. */
} datamunge_algorithms_HillGrid;

/** @brief Maximizes @p objective over the box [lower, upper] by random-restart coordinate search.
 *  @param objective Objective (NULL is rejected).
 *  @param ctx Passed to @p objective.
 *  @param lower Finite lower bounds.
 *  @param upper Finite upper bounds (at least lower).
 *  @param d Dimension (positive).
 *  @param options Policies.
 *  @param capture Whether to record steps.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hill climb: invalid domain/callback/step",
 *          "hill climb: bounds"); DATAMUNGE_LENGTH_ERROR ("hill climb: input capacity", "hill climb:
 *          history policy", "hill climb: evaluation policy", "hill climb: proposal capacity");
 *          DATAMUNGE_OVERFLOW ("hill climb: initial step", "hill climb: nonfinite objective");
 *          DATAMUNGE_NO_MEMORY; or the objective's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hill_climb(datamunge_algorithms_HillObjective objective,
                                                                 void* ctx, const double* lower,
                                                                 const double* upper, size_t d,
                                                                 const datamunge_algorithms_HillClimbOptions* options,
                                                                 bool capture, datamunge_algorithms_HillClimbRun* out);

/** @brief sin(x) + sin(2.2 x) + 0.3 x for a single coordinate.
 *  @param x Coordinates.
 *  @param n Number of coordinates (must be 1).
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hill wave: one finite coordinate required");
 *          DATAMUNGE_OVERFLOW ("hill wave: nonfinite value"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hill_wave_objective(const double* x, size_t n, double* out);

/** @brief Samples @p objective at lower, lower + step, ... (repeated addition) while <= upper.
 *  @param objective Objective, called with one coordinate (NULL is rejected).
 *  @param ctx Passed to @p objective.
 *  @param lower Finite lower bound.
 *  @param upper Finite upper bound (at least lower).
 *  @param step Finite positive increment.
 *  @param max_points Cap (C++ default 1000000; zero disables).
 *  @param out Receives the grid (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hill grid: invalid inputs");
 *          DATAMUNGE_LENGTH_ERROR ("hill grid: allocation policy"); DATAMUNGE_OVERFLOW ("hill grid:
 *          nonfinite objective", "hill grid: nonadvancing step"); DATAMUNGE_NO_MEMORY; or the
 *          objective's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hill_objective_grid(datamunge_algorithms_HillObjective objective,
                                                                          void* ctx, double lower, double upper,
                                                                          double step, size_t max_points,
                                                                          datamunge_algorithms_HillGrid* out);

/** @brief Releases a run and zeroes it (NULL is ignored).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_HillClimbRun_free(datamunge_algorithms_HillClimbRun* run);

/** @brief Releases a grid and zeroes it (NULL is ignored).
 *  @param grid The grid. */
DATAMUNGE_C_API void datamunge_algorithms_HillGrid_free(datamunge_algorithms_HillGrid* grid);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RANDOM_RESTART_HILL_CLIMBING_H */
