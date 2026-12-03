/** @file ramer_douglas_peucker.h
 *  @brief Ramer-Douglas-Peucker polyline simplification with finite-segment distances, an
 *         iterative split stack and optional decision history.
 *
 *  Points are interleaved (x0, y0, x1, y1, ...). C++: datamunge/algorithms/
 *  ramer_douglas_peucker.hpp wraps this API (datamunge::algorithms::rdp_segment_distance,
 *  ramer_douglas_peucker_run, ramer_douglas_peucker_trace, ramer_douglas_peucker, rdp_waveform).
 *
 *  References: Ramer (1972); Douglas and Peucker (1973).
 */
#ifndef DATAMUNGE_ALGORITHMS_RAMER_DOUGLAS_PEUCKER_H
#define DATAMUNGE_ALGORITHMS_RAMER_DOUGLAS_PEUCKER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 1000000, 10000000, 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_RDPOptions {
  size_t max_points;         /**< Largest admitted vertex count. */
  size_t max_distance_tests; /**< Interior-point distance tests. */
  size_t max_trace_entries;  /**< Retained range records. */
} datamunge_algorithms_RDPOptions;

/** @brief One nontrivial range decision. */
typedef struct datamunge_algorithms_RDPStep {
  size_t lo;       /**< First endpoint (inclusive). */
  size_t hi;       /**< Last endpoint (inclusive). */
  size_t farthest; /**< First farthest interior vertex (lo if all distances are zero). */
  double distance; /**< Largest distance on the range. */
  bool split;      /**< distance > epsilon. */
} datamunge_algorithms_RDPStep;

/** @brief Retained vertices and work. Release with datamunge_algorithms_RDPResult_free(). */
typedef struct datamunge_algorithms_RDPResult {
  double* points;                      /**< Retained vertices, interleaved (2 * count). */
  size_t* indices;                     /**< Original indices of the retained vertices. */
  size_t count;                        /**< Retained vertex count. */
  datamunge_algorithms_RDPStep* steps; /**< Decisions in pre-order (trace only). */
  size_t step_count;                   /**< Number of decisions. */
  size_t distance_tests;               /**< Distance evaluations. */
  double max_segment_error;            /**< Largest distance on an accepted chord. */
} datamunge_algorithms_RDPResult;

/** @brief Euclidean distance from (px, py) to the segment (ax, ay)-(bx, by), endpoints clamped,
 *         computed in long double.
 *  @param px Point x.
 *  @param py Point y.
 *  @param ax Endpoint x.
 *  @param ay Endpoint y.
 *  @param bx Endpoint x.
 *  @param by Endpoint y.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RDP: nonfinite coordinate");
 *          DATAMUNGE_OVERFLOW ("RDP: distance outside double range"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rdp_segment_distance(double px, double py, double ax, double ay,
                                                                           double bx, double by, double* out);

/** @brief Simplifies a polyline, splitting at the first farthest vertex while its distance exceeds
 *         @p epsilon.
 *  @param points Interleaved vertices (2 * n doubles).
 *  @param n Vertex count.
 *  @param epsilon Finite nonnegative tolerance.
 *  @param options Caps.
 *  @param capture Whether to record decisions.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RDP: invalid tolerance", "RDP: nonfinite
 *          coordinate"); DATAMUNGE_LENGTH_ERROR ("RDP: point policy", "RDP: history policy",
 *          "RDP: distance policy"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ramer_douglas_peucker_run(
    const double* points, size_t n, double epsilon, const datamunge_algorithms_RDPOptions* options, bool capture,
    datamunge_algorithms_RDPResult* out);

/** @brief Generates (x, sin(x) + 0.3 sin(3.1 x)) for x = i * step, i < count.
 *  @param count Vertex count (C++ default 201).
 *  @param step Positive finite increment (C++ default 0.05).
 *  @param max_points Cap (C++ default 1000000; zero disables).
 *  @param out Receives 2 * count interleaved doubles (NULL when count is 0); free with
 *         datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("rdp_waveform: invalid step");
 *          DATAMUNGE_LENGTH_ERROR ("rdp_waveform: allocation policy"); DATAMUNGE_OVERFLOW
 *          ("rdp_waveform: nonfinite argument"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rdp_waveform(size_t count, double step, size_t max_points,
                                                                   double** out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_RDPResult_free(datamunge_algorithms_RDPResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RAMER_DOUGLAS_PEUCKER_H */
