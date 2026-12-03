/** @file vincenty.h
 *  @brief Vincenty's WGS84 inverse geodesic with lambda-update history, and a spherical
 *         haversine comparison distance.
 *
 *  C++: datamunge/algorithms/vincenty.hpp wraps this API.
 *
 *  Reference: Vincenty, Direct and Inverse Solutions of Geodesics on the Ellipsoid with
 *  Application of Nested Equations, Survey Review 23 (1975), 88-93.
 */
#ifndef DATAMUNGE_ALGORITHMS_VINCENTY_H
#define DATAMUNGE_ALGORITHMS_VINCENTY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Inverse outcome. */
typedef struct datamunge_algorithms_VincentyResult {
  double distance_m; /**< WGS84 geodesic metres when converged, NaN otherwise. */
  int iterations;    /**< Fixed-point updates (0 for detected coincident points). */
  int converged;     /**< Nonzero when the lambda update fell below the tolerance. */
} datamunge_algorithms_VincentyResult;

/** @brief One auxiliary-longitude update. */
typedef struct datamunge_algorithms_VincentyStep {
  double before; /**< Lambda input, radians. */
  double after;  /**< Lambda output, radians. */
  double delta;  /**< Absolute update, radians. */
} datamunge_algorithms_VincentyStep;

/** @brief Result with bounded history. Release with datamunge_algorithms_VincentyWork_free(). */
typedef struct datamunge_algorithms_VincentyWork {
  datamunge_algorithms_VincentyResult result; /**< Final status and distance. */
  datamunge_algorithms_VincentyStep* steps;   /**< First max_records updates, or NULL. */
  size_t step_count;                          /**< Number of recorded updates. */
} datamunge_algorithms_VincentyWork;

/** @brief Solves the WGS84 inverse problem (longitude difference reduced modulo 360).
 *  @param lat1_deg Latitude 1 in [-90, 90].  @param lon1_deg Longitude 1 in [-180, 180].
 *  @param lat2_deg Latitude 2.  @param lon2_deg Longitude 2.
 *  @param max_iter Iteration cap, 1..1000000.  @param tol Positive finite lambda tolerance.
 *  @param max_records History cap, at most 1000000.
 *  @param out Receives the work; release with datamunge_algorithms_VincentyWork_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Vincenty finite inputs", "Vincenty input range");
 *          DATAMUNGE_LENGTH_ERROR ("Vincenty history cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vincenty_work(double lat1_deg, double lon1_deg, double lat2_deg,
                                                                    double lon2_deg, int max_iter, double tol,
                                                                    size_t max_records,
                                                                    datamunge_algorithms_VincentyWork* out);

/** @brief Releases the history (NULL is accepted) and zeroes the record.
 *  @param work The work. */
DATAMUNGE_C_API void datamunge_algorithms_VincentyWork_free(datamunge_algorithms_VincentyWork* work);

/** @brief The inverse outcome without history.
 *  @param lat1_deg Latitude 1.  @param lon1_deg Longitude 1.  @param lat2_deg Latitude 2.
 *  @param lon2_deg Longitude 2.  @param max_iter Iteration cap.  @param tol Tolerance.
 *  @param out Receives the result.
 *  @return As datamunge_algorithms_vincenty_work(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_vincenty_inverse(double lat1_deg, double lon1_deg,
                                                                       double lat2_deg, double lon2_deg, int max_iter,
                                                                       double tol,
                                                                       datamunge_algorithms_VincentyResult* out);

/** @brief Spherical great-circle distance (haversine clamped to [0, 1]).
 *  @param lat1_deg Latitude 1.  @param lon1_deg Longitude 1.  @param lat2_deg Latitude 2.
 *  @param lon2_deg Longitude 2.  @param radius_m Positive finite radius.  @param out Receives metres.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("haversine finite input", "haversine range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_haversine_distance(double lat1_deg, double lon1_deg,
                                                                         double lat2_deg, double lon2_deg,
                                                                         double radius_m, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_VINCENTY_H */
