/** @file cone_algorithm.h
 *  @brief Cone (largest angular gap) surface detection for planar point sets, disk rejection
 *         sampling and radial flag summaries.
 *
 *  A point is on the surface when the largest circular gap between the directions to its
 *  noncoincident neighbours within the inclusive radius is at least the threshold; fewer than
 *  two directions give a full turn. Arithmetic is widened to long double.
 *
 *  C++: datamunge/geometry/cone_algorithm.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_CONE_ALGORITHM_H
#define DATAMUNGE_GEOMETRY_CONE_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Work caps; zero disables a cap. */
typedef struct datamunge_geometry_ConeSurfaceLimits {
  size_t max_pair_visits; /**< Ordered-pair cap (default 10000000). */
  size_t max_directions;  /**< Retained-direction cap, tracing only (default 1000000). */
} datamunge_geometry_ConeSurfaceLimits;

/** @brief Returns the default caps (10000000, 1000000). */
DATAMUNGE_C_API datamunge_geometry_ConeSurfaceLimits datamunge_geometry_ConeSurfaceLimits_default(void);

/** @brief One admitted neighbour direction. */
typedef struct datamunge_geometry_ConeDirection {
  size_t index;                     /**< Neighbour's original index. */
  datamunge_geometry_Point2D point; /**< Neighbour coordinates. */
  long double distance;             /**< Widened hypot distance. */
  long double angle;                /**< Widened atan2 direction. */
} datamunge_geometry_ConeDirection;

/** @brief Per-query summary. */
typedef struct datamunge_geometry_ConePointSummary {
  size_t index;                     /**< Query index. */
  datamunge_geometry_Point2D point; /**< Query coordinates. */
  size_t neighbors;                 /**< Admitted directions. */
  size_t coincident;                /**< Other points at the same location. */
  long double largest_gap;          /**< Largest circular gap (full turn below two directions). */
  long double gap_start;            /**< Starting direction of that gap. */
  size_t gap_from;                  /**< Neighbour at the starting ray, or n. */
  size_t gap_to;                    /**< Neighbour at the ending ray, or n. */
  bool insufficient;                /**< Fewer than two directions. */
  bool surface;                     /**< largest_gap >= threshold. */
} datamunge_geometry_ConePointSummary;

/** @brief Work counters. */
typedef struct datamunge_geometry_ConeSurfaceWork {
  size_t validated_points;     /**< Validated points. */
  size_t pair_visits;          /**< Ordered pairs visited. */
  size_t coincident_visits;    /**< Coincident pairs skipped. */
  size_t distance_evaluations; /**< hypot calls. */
  size_t angle_evaluations;    /**< atan2 calls. */
  size_t sort_calls;           /**< Direction sorts. */
  size_t gap_tests;            /**< Gap candidates. */
} datamunge_geometry_ConeSurfaceWork;

/** @brief Mask, summaries and work. Release with datamunge_geometry_ConeSurfaceAnalysis_free(). */
typedef struct datamunge_geometry_ConeSurfaceAnalysis {
  char* surface;                              /**< 0/1 mask (point_count entries). */
  datamunge_geometry_ConePointSummary* points; /**< Summaries (point_count entries). */
  size_t point_count;                         /**< Number of points. */
  datamunge_geometry_ConeSurfaceWork work;    /**< Counters. */
} datamunge_geometry_ConeSurfaceAnalysis;

/** @brief Analysis plus sorted directions. Release with datamunge_geometry_ConeSurfaceTrace_free(). */
typedef struct datamunge_geometry_ConeSurfaceTrace {
  datamunge_geometry_ConeSurfaceAnalysis analysis; /**< Same as the untraced analysis. */
  datamunge_geometry_ConeDirection* directions;    /**< All queries' sorted directions, query-major. */
  size_t* direction_offsets; /**< Query i owns directions[offsets[i], offsets[i+1]) (point_count+1 entries). */
} datamunge_geometry_ConeSurfaceTrace;

/** @brief Radial flag summary. */
typedef struct datamunge_geometry_RadialFlagSummary {
  size_t point_count;             /**< Points. */
  size_t flagged_points;          /**< Flags equal to one. */
  size_t inner_points;            /**< Radius < inner cutoff. */
  size_t inner_flagged;           /**< Flagged inner points. */
  size_t outer_points;            /**< Radius > outer cutoff. */
  size_t outer_flagged;           /**< Flagged outer points. */
  bool has_flagged;               /**< Whether the extrema are meaningful. */
  long double min_flagged_radius; /**< Minimum flagged radius. */
  long double max_flagged_radius; /**< Maximum flagged radius. */
} datamunge_geometry_RadialFlagSummary;

/** @brief Surface mask only (no caps).
 *  @param mask Receives n flags (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cone surface: coordinates must be finite",
 *          "cone surface: require positive finite radius and angle in (0,2pi]"); DATAMUNGE_LENGTH_ERROR
 *          ("cone surface: complete pair count overflow"); DATAMUNGE_OVERFLOW ("cone surface: widened
 *          arithmetic overflow", "cone surface: counter overflow"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_cone_surface_points(const datamunge_geometry_Point2D* pts,
                                                                        size_t n, double radius,
                                                                        double gap_threshold, char** mask);

/** @brief Mask, summaries and work.
 *  @param limits Caps (NULL for the defaults).
 *  @return As datamunge_geometry_cone_surface_points(), plus DATAMUNGE_LENGTH_ERROR ("cone surface:
 *          complete pair-work cap"); @p out is zeroed on failure. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_cone_surface_analyze(
    const datamunge_geometry_Point2D* pts, size_t n, double radius, long double gap_threshold,
    const datamunge_geometry_ConeSurfaceLimits* limits, datamunge_geometry_ConeSurfaceAnalysis* out);

/** @brief Analysis plus every query's sorted directions.
 *  @return As datamunge_geometry_cone_surface_analyze(), plus DATAMUNGE_LENGTH_ERROR ("cone surface:
 *          actual direction-record cap"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_cone_surface_trace(
    const datamunge_geometry_Point2D* pts, size_t n, double radius, long double gap_threshold,
    const datamunge_geometry_ConeSurfaceLimits* limits, datamunge_geometry_ConeSurfaceTrace* out);

/** @brief Releases the arrays of @p analysis (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_ConeSurfaceAnalysis_free(datamunge_geometry_ConeSurfaceAnalysis* analysis);

/** @brief Releases everything @p trace owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_ConeSurfaceTrace_free(datamunge_geometry_ConeSurfaceTrace* trace);

/** @brief Draws @p trials points uniformly in [-radius, radius)^2 (MT19937 seeded with @p seed,
 *         datamunge_random_uniform) and keeps those within the closed disk.
 *  @param out Receives the kept points (release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("disk candidates: invalid radius, interval width
 *          or trial cap"); DATAMUNGE_LENGTH_ERROR ("disk candidates: complete trial cap");
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_sample_disk_candidates(size_t trials, double radius,
                                                                           uint32_t seed, size_t max_trials,
                                                                           datamunge_geometry_Point2D** out,
                                                                           size_t* count);

/** @brief Counts flagged and unflagged points inside/outside two radii around @p center.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cone surface: coordinates must be finite",
 *          "radial flags: invalid centre, cutoffs or mask length", "radial flags: mask must contain
 *          only zero/one"); DATAMUNGE_OVERFLOW ("cone surface: widened arithmetic overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_radial_flag_summary(
    const datamunge_geometry_Point2D* pts, size_t n, const char* flags, size_t flag_count, double inner_radius,
    double outer_radius, datamunge_geometry_Point2D center, datamunge_geometry_RadialFlagSummary* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_CONE_ALGORITHM_H */
