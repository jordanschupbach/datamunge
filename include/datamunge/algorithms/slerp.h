/** @file slerp.h
 *  @brief Scale-safe quaternion helpers and spherical linear interpolation (slerp).
 *
 *  Quaternions are double[4] in (w, x, y, z) order.
 *
 *  C++: datamunge/algorithms/slerp.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SLERP_H
#define DATAMUNGE_ALGORITHMS_SLERP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Endpoints, weights and branch of one interpolation. */
typedef struct datamunge_algorithms_SlerpRun {
  double start[4];        /**< Normalized starting representative. */
  double target[4];       /**< Normalized target after the optional sign flip. */
  double value[4];        /**< Normalized interpolated representative. */
  double dot;             /**< Clamped nonnegative dot of the chosen endpoints. */
  double omega;           /**< Half rotation angle in quaternion space (radians). */
  double first_weight;    /**< Coefficient of start before final normalization. */
  double second_weight;   /**< Coefficient of target before final normalization. */
  bool sign_flipped;      /**< The normalized target dot was negative. */
  bool normalized_linear; /**< dot > 0.9995 used normalized chord interpolation. */
} datamunge_algorithms_SlerpRun;

/** @brief Four-component dot product.
 *  @param a First quaternion.  @param b Second quaternion.  @param out Receives the dot.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quaternion: finite components"); DATAMUNGE_OVERFLOW ("quaternion: dot range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quat_dot(const double a[4], const double b[4], double* out);

/** @brief Overflow-safe Euclidean norm (nested hypot).
 *  @param q Quaternion.  @param out Receives the norm.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW ("quaternion: norm range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quat_norm(const double q[4], double* out);

/** @brief Unit quaternion (rescaled by the largest magnitude first).
 *  @param q Quaternion.  @param out Receives the unit quaternion (may alias q).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quaternion: finite components", "quaternion: zero rotation"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quat_normalize(const double q[4], double out[4]);

/** @brief Rotation angle between two orientations (radians, in [0, pi]).
 *  @param a First quaternion.  @param b Second quaternion.  @param out Receives the angle.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quat_angle_between(const double a[4], const double b[4], double* out);

/** @brief Rotation about the z axis.
 *  @param angle Finite angle (radians).  @param out Receives (cos(a/2), 0, 0, sin(a/2)).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("quaternion: finite angle"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quat_z_rotation(double angle, double out[4]);

/** @brief Spherical linear interpolation along the shorter arc.
 *  @param q0 Start.  @param q1 Target.  @param t Fraction in [0, 1].  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("slerp: fraction", quaternion errors); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_slerp_run(const double q0[4], const double q1[4], double t,
                                                                datamunge_algorithms_SlerpRun* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SLERP_H */
