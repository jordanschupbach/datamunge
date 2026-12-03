/** @file velocity_verlet.h
 *  @brief Checked velocity-Verlet integration of x'' = a(x) with optional drift/kick snapshots.
 *
 *  C++: datamunge/algorithms/velocity_verlet.hpp wraps this API.
 *
 *  Reference: Swope, Andersen, Berens and Wilson, J. Chem. Phys. 76 (1982), 637-649.
 */
#ifndef DATAMUNGE_ALGORITHMS_VELOCITY_VERLET_H
#define DATAMUNGE_ALGORITHMS_VELOCITY_VERLET_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Acceleration a(x).
 *  @param user Caller data.  @param x Position (@p dim values).  @param dim Dimension.
 *  @param out Receives @p dim accelerations.
 *  @return DATAMUNGE_OK, or a failure status that stops the integration and is returned. */
typedef datamunge_status (*datamunge_algorithms_verlet_accel)(void* user, const double* x, size_t dim, double* out);

/** @brief One drift and kick; each pointer addresses @c dim values inside the work's storage. */
typedef struct datamunge_algorithms_VerletStep {
  const double* before_x;         /**< Position before the drift. */
  const double* before_v;         /**< Velocity before the kick. */
  const double* old_acceleration; /**< Acceleration at the old position. */
  const double* new_acceleration; /**< Acceleration at the new position. */
  const double* after_x;          /**< Drifted position. */
  const double* after_v;          /**< Kicked velocity. */
} datamunge_algorithms_VerletStep;

/** @brief Trajectory, step size, call count and snapshots.
 *  Release with datamunge_algorithms_VerletWork_free(). */
typedef struct datamunge_algorithms_VerletWork {
  size_t dim;                             /**< Dimension. */
  size_t points;                          /**< Trajectory length, steps + 1. */
  double* t;                              /**< Time labels; the last equals t1. */
  double* x;                              /**< points * dim row-major positions. */
  double* v;                              /**< points * dim row-major velocities. */
  datamunge_algorithms_VerletStep* steps; /**< Snapshots of the first min(steps, max_records) steps. */
  size_t step_count;                      /**< Number of snapshots. */
  size_t acceleration_calls;              /**< Callback invocations (steps + 1, or 0 for t0 == t1). */
  double step_size;                       /**< h = (t1 - t0) / steps. */
  double* step_data;                      /**< Storage behind the snapshot pointers. */
} datamunge_algorithms_VerletWork;

/** @brief Integrates with a fixed step; equal endpoints copy the state without callback calls.
 *  @param accel Acceleration (non-NULL).  @param user Passed to @p accel.
 *  @param x0 Initial position.  @param v0 Initial velocity.  @param dim Dimension, positive.
 *  @param t0 Start time.  @param t1 End time.  @param steps Step count, 1..1000000.
 *  @param max_records Snapshot cap.
 *  @param out Receives the work; release with datamunge_algorithms_VerletWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Verlet inputs", "Verlet position",
 *          "Verlet velocity", "Verlet acceleration nonfinite"); DATAMUNGE_LENGTH_ERROR
 *          ("Verlet scalar budget"); DATAMUNGE_OVERFLOW ("Verlet step", "Verlet drift",
 *          "Verlet kick"); DATAMUNGE_NO_MEMORY; or the status the callback returned. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_velocity_verlet_work(
    datamunge_algorithms_verlet_accel accel, void* user, const double* x0, const double* v0, size_t dim, double t0,
    double t1, int steps, size_t max_records, datamunge_algorithms_VerletWork* out);

/** @brief Releases the arrays (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_VerletWork_free(datamunge_algorithms_VerletWork* work);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VELOCITY_VERLET_H */
