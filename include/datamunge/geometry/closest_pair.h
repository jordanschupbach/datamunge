/** @file closest_pair.h
 *  @brief Checked proximity search, incumbent traces and rectangle sampling.
 *  C++: closest_pair.hpp and closest_pair_search.hpp. */
#ifndef DATAMUNGE_GEOMETRY_CLOSEST_PAIR_H
#define DATAMUNGE_GEOMETRY_CLOSEST_PAIR_H

#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed records starting with a Point2D in its native byte layout.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_Point2D xy[] = {{0,0}, {3,4}};
 *  datamunge_geometry_ClosestPairPoints points = {xy, 2, sizeof xy[0]};
 *  @endcode */
typedef struct datamunge_geometry_ClosestPairPoints {
  const void* data; /**< Borrowed beginning of the first record. */
  size_t count; /**< Number of records, at least two. */
  size_t stride; /**< Record spacing in bytes, at least sizeof(datamunge_geometry_Point2D). */
} datamunge_geometry_ClosestPairPoints;

/** @brief Indexed result which owns copies of the two coordinates.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_ClosestPairSelection selected = {0};
 *  @endcode
 *  @see datamunge_geometry_closest_pair_indexed() */
typedef struct datamunge_geometry_ClosestPairSelection {
  size_t first; /**< Lower original input index. */
  size_t second; /**< Higher original input index. */
  datamunge_geometry_Point2D a; /**< Copy at first. */
  datamunge_geometry_Point2D b; /**< Copy at second. */
  long double distance; /**< Euclidean distance rounded in long double. */
} datamunge_geometry_ClosestPairSelection;

/** @brief Coordinate copies and checked double distance for the legacy search.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_ClosestPairResult result = {0};
 *  @endcode
 *  @see datamunge_geometry_closest_pair() */
typedef struct datamunge_geometry_ClosestPairResult {
  datamunge_geometry_Point2D a; /**< Copy at the lower selected index. */
  datamunge_geometry_Point2D b; /**< Copy at the higher selected index. */
  double distance; /**< Euclidean distance rounded to finite double. */
} datamunge_geometry_ClosestPairResult;

/** @brief Bounds on complete pair work and actual trace storage.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_ClosestPairOptions limits = {100, 10};
 *  @endcode
 *  @see datamunge_geometry_closest_pair_trace() */
typedef struct datamunge_geometry_ClosestPairOptions {
  size_t max_pair_visits; /**< Complete work cap, zero for unlimited. */
  size_t max_improvements; /**< Online trace record cap, zero for unlimited. */
} datamunge_geometry_ClosestPairOptions;

/** @brief Incumbent recorded on initialization or a strict improvement.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_ClosestPairImprovement first = trace.improvements[0];
 *  @endcode
 *  @see datamunge_geometry_closest_pair_trace() */
typedef struct datamunge_geometry_ClosestPairImprovement {
  size_t comparison; /**< One-based position in the complete candidate scan. */
  size_t first; /**< Lower original input index. */
  size_t second; /**< Higher original input index. */
  long double distance; /**< Distance of the new incumbent. */
} datamunge_geometry_ClosestPairImprovement;

/** @brief Observed search counts in original scan order.
 *  @par Example
 *  @code{.c}
 *  const size_t visited_pairs = trace.work.pair_visits;
 *  @endcode
 *  @see datamunge_geometry_closest_pair_trace() */
typedef struct datamunge_geometry_ClosestPairWork {
  size_t validated_points; /**< Inspected finite input records. */
  size_t pair_visits; /**< Distinct unordered pairs visited. */
  size_t distance_evaluations; /**< Widened hypot evaluations. */
  size_t improvements; /**< Number of records, including initialization. */
  size_t ties; /**< Candidates matching the incumbent after initialization. */
  size_t zero_pairs; /**< All zero-distance pairs in the input. */
} datamunge_geometry_ClosestPairWork;

/** @brief Own a final result, actual incumbent history and measured work.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_ClosestPairTrace trace = {0};
 *  @endcode
 *  @see datamunge_geometry_ClosestPairTrace_free() */
typedef struct datamunge_geometry_ClosestPairTrace {
  datamunge_geometry_ClosestPairSelection result; /**< Final indexed selection. */
  datamunge_geometry_ClosestPairImprovement* improvements; /**< Owned array of work.improvements records. */
  datamunge_geometry_ClosestPairWork work; /**< Actual search counters. */
} datamunge_geometry_ClosestPairTrace;

/** @brief Scan every original pair in ascending index order using widened hypot.
 *  All coordinates are validated first. Ties keep the earliest pair. O(n²) time
 *  and constant auxiliary space.
 *  @param points Borrowed input view with finite coordinates.
 *  @param options Optional complete pair cap. The trace record cap is ignored.
 *  @param out Receives the selected indices and coordinates on success.
 *  @return DATAMUNGE_OK or a point, extent, cap or arithmetic error. Output is unchanged on failure.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_Point2D xy[] = {{0,0}, {3,4}, {0,1}};
 *  datamunge_geometry_ClosestPairSelection result;
 *  datamunge_geometry_closest_pair_indexed((datamunge_geometry_ClosestPairPoints){xy, 3, sizeof xy[0]}, NULL, &result);
 *  @endcode
 *  @par References
 *  - Shamos and Hoey (1975), Closest-Point Problems, https://doi.org/10.1109/SFCS.1975.8, for geometric background.
 *  @see datamunge_geometry_closest_pair_trace() */
DATAMUNGE_C_API datamunge_status datamunge_geometry_closest_pair_indexed(
    datamunge_geometry_ClosestPairPoints points, const datamunge_geometry_ClosestPairOptions* options,
    datamunge_geometry_ClosestPairSelection* out);

/** @brief Return closest coordinates with a checked finite double distance.
 *  @param points Borrowed input view with finite coordinates.
 *  @param out Receives copies and the distance on success.
 *  @return DATAMUNGE_OK or a point, extent or arithmetic error. Output is unchanged on failure.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_Point2D xy[] = {{0,0}, {3,4}};
 *  datamunge_geometry_ClosestPairResult result;
 *  datamunge_geometry_closest_pair((datamunge_geometry_ClosestPairPoints){xy, 2, sizeof xy[0]}, &result);
 *  @endcode
 *  @see datamunge_geometry_closest_pair_indexed() */
DATAMUNGE_C_API datamunge_status datamunge_geometry_closest_pair(
    datamunge_geometry_ClosestPairPoints points, datamunge_geometry_ClosestPairResult* out);

/** @brief Record actual strict improvements during the checked scan.
 *  @param points Borrowed input view with finite coordinates.
 *  @param options Optional work and record caps.
 *  @param out Receives the owned trace on success. Release it before reuse.
 *  @return DATAMUNGE_OK or a point, extent, cap, arithmetic or allocation error. Output is unchanged on failure.
 *  @par Example
 *  @code{.c}
 *  const datamunge_geometry_Point2D xy[] = {{0,0}, {3,4}, {0,1}};
 *  datamunge_geometry_ClosestPairTrace trace = {0};
 *  if (datamunge_geometry_closest_pair_trace((datamunge_geometry_ClosestPairPoints){xy, 3, sizeof xy[0]}, NULL, &trace) == DATAMUNGE_OK)
 *    datamunge_geometry_ClosestPairTrace_free(&trace);
 *  @endcode
 *  @see datamunge_geometry_closest_pair_indexed() */
DATAMUNGE_C_API datamunge_status datamunge_geometry_closest_pair_trace(
    datamunge_geometry_ClosestPairPoints points, const datamunge_geometry_ClosestPairOptions* options,
    datamunge_geometry_ClosestPairTrace* out);

/** @brief Release improvement storage and reset the trace. NULL is accepted.
 *  @param out Owned or zero-initialized trace. */
DATAMUNGE_C_API void datamunge_geometry_ClosestPairTrace_free(datamunge_geometry_ClosestPairTrace* out);

/** @brief Generate the repository's reference MT19937 stream in a half-open rectangle.
 *  Two 32-bit words supply each double using the original libstdc++ mapping.
 *  @param count Number of points. Zero still validates the bounds.
 *  @param seed Initial MT19937 state seed.
 *  @param x_min Inclusive lower horizontal bound.
 *  @param x_max Exclusive upper horizontal bound.
 *  @param y_min Inclusive lower vertical bound.
 *  @param y_max Exclusive upper vertical bound.
 *  @param out Receives the allocated points, or NULL for zero count. Free with datamunge_free().
 *  @return DATAMUNGE_OK or an interval, extent, arithmetic or allocation error. Output is unchanged on failure.
 *  @par Example
 *  @code{.c}
 *  datamunge_geometry_Point2D* xy = NULL;
 *  if (datamunge_geometry_uniform_rectangle_points(60, 424242, 0, 10, 0, 10, &xy) == DATAMUNGE_OK)
 *    datamunge_free(xy);
 *  @endcode
 *  @see datamunge_random_MersenneTwister32_next() */
DATAMUNGE_C_API datamunge_status datamunge_geometry_uniform_rectangle_points(
    size_t count, uint32_t seed, double x_min, double x_max, double y_min, double y_max,
    datamunge_geometry_Point2D** out);

DATAMUNGE_C_END
#endif
