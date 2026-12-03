/** @file canopy_clustering.h
 *  @brief Euclidean canopy clustering (loose membership radius, tight removal radius), with
 *         optional construction records and canopy coverage statistics.
 *
 *  C++: datamunge/algorithms/canopy_clustering.hpp wraps this API
 *  (datamunge::algorithms::canopy_clustering, canopy_clustering_trace, canopy_centers, canopy_coverage).
 *
 *  Points are rows: point i has sizes[i] coordinates at points[i]; all rows must have the same size.
 *  Distances accumulate with hypot. Seeds are taken in index order among points not yet removed.
 *
 *  Reference: A. McCallum, K. Nigam and L. H. Ungar (2000), Efficient clustering of high-dimensional
 *  data sets with application to reference matching, doi:10.1145/347090.347123.
 */
#ifndef DATAMUNGE_ALGORITHMS_CANOPY_CLUSTERING_H
#define DATAMUNGE_ALGORITHMS_CANOPY_CLUSTERING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One canopy: its seed and the points strictly inside the loose radius. */
typedef struct datamunge_algorithms_Canopy {
  size_t center;       /**< Seed point index. */
  size_t* members;     /**< Member point indices (library-allocated in results; never modified as input). */
  size_t member_count; /**< Number of members. */
} datamunge_algorithms_Canopy;

/** @brief One seed-to-point distance evaluation. */
typedef struct datamunge_algorithms_CanopyVisit {
  size_t canopy;       /**< Canopy index. */
  size_t point;        /**< Point index. */
  double distance;     /**< Euclidean distance. */
  bool already_removed; /**< Point was already ineligible as a seed. */
  bool member;         /**< distance < loose radius. */
  bool within_tight;   /**< distance < tight radius. */
  bool newly_removed;  /**< The point became ineligible here. */
} datamunge_algorithms_CanopyVisit;

/** @brief Seed-pool transition of one canopy. */
typedef struct datamunge_algorithms_CanopyStep {
  size_t remaining_before; /**< Eligible seeds before. */
  size_t remaining_after;  /**< Eligible seeds after. */
  size_t* newly_removed;   /**< Points removed here (seed first). */
  size_t newly_removed_count; /**< Number of removed points. */
  size_t visit_begin;      /**< First visit index. */
  size_t visit_count;      /**< Number of visits. */
} datamunge_algorithms_CanopyStep;

/** @brief Canopies plus construction records. Release with datamunge_algorithms_CanopyTrace_free(). */
typedef struct datamunge_algorithms_CanopyTrace {
  datamunge_algorithms_Canopy* canopies; /**< Canopies in seed order. */
  size_t canopy_count;                   /**< Number of canopies. */
  datamunge_algorithms_CanopyStep* steps; /**< One step per canopy (trace only). */
  size_t step_count;                     /**< Number of steps. */
  datamunge_algorithms_CanopyVisit* visits; /**< Visits in canopy/point order (trace only). */
  size_t visit_count;                    /**< Number of visits. */
  size_t point_count;                    /**< Number of points. */
  size_t dimension;                      /**< Coordinates per point. */
  double loose_radius;                   /**< t1. */
  double tight_radius;                   /**< t2. */
  size_t distance_evaluations;           /**< Distances computed. */
  size_t coordinate_differences;         /**< Coordinate differences computed. */
  size_t total_memberships;              /**< Sum of member counts. */
} datamunge_algorithms_CanopyTrace;

/** @brief Inverted memberships and shared pairs. Release with datamunge_algorithms_CanopyCoverage_free(). */
typedef struct datamunge_algorithms_CanopyCoverage {
  size_t* point_canopies;        /**< Canopy ids of each point, concatenated. */
  size_t* point_canopy_offsets;  /**< Point i's ids are point_canopies[offsets[i] .. offsets[i+1]). */
  size_t point_count;            /**< Number of points. */
  size_t* shared_pairs;          /**< Unique sorted pairs (a, b), a < b, flattened. */
  size_t shared_pair_count;      /**< Number of pairs. */
  size_t total_memberships;      /**< Sum of member counts. */
  size_t overlapping_points;     /**< Points in more than one canopy. */
  size_t uncovered_points;       /**< Points in no canopy. */
  size_t pair_visits;            /**< Within-canopy pairs considered. */
} datamunge_algorithms_CanopyCoverage;

/** @brief Builds the canopies (no construction records).
 *  @param points Row pointers.
 *  @param sizes Row lengths.
 *  @param n Number of points.
 *  @param t1 Loose radius, finite and positive.
 *  @param t2 Tight radius, finite, in [0, t1].
 *  @param out Receives canopies and counters (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("canopy: invalid radii", "canopy: ragged points",
 *          "canopy: nonfinite coordinate"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_canopy_clustering(const double* const* points, const size_t* sizes,
                                                                        size_t n, double t1, double t2,
                                                                        datamunge_algorithms_CanopyTrace* out);

/** @brief Builds the canopies, recording steps and visits.
 *  @param points Row pointers.
 *  @param sizes Row lengths.
 *  @param n Number of points.
 *  @param t1 Loose radius.
 *  @param t2 Tight radius.
 *  @param max_distance_evaluations Distance budget, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_canopy_clustering(), plus DATAMUNGE_LENGTH_ERROR ("canopy:
 *          distance budget exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_canopy_clustering_trace(const double* const* points,
                                                                              const size_t* sizes, size_t n, double t1,
                                                                              double t2, size_t max_distance_evaluations,
                                                                              datamunge_algorithms_CanopyTrace* out);

/** @brief Releases the members of a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CanopyTrace_free(datamunge_algorithms_CanopyTrace* trace);

/** @brief Checks that every canopy centre indexes a point and writes the centre indices.
 *  @param point_count Number of points.
 *  @param canopies Canopies.
 *  @param canopy_count Number of canopies.
 *  @param centers Receives canopy_count indices.
 *  @return DATAMUNGE_OK, or DATAMUNGE_OUT_OF_RANGE ("canopy_centers: invalid centre index"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_canopy_centers(size_t point_count,
                                                                     const datamunge_algorithms_Canopy* canopies,
                                                                     size_t canopy_count, size_t* centers);

/** @brief Inverts memberships and lists unique unordered pairs that share a canopy.
 *  @param point_count Number of points.
 *  @param canopies Canopies (not modified).
 *  @param canopy_count Number of canopies.
 *  @param max_pair_visits Pair budget, 0 for none.
 *  @param out Receives the coverage (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("canopy_coverage: invalid centre", "canopy_coverage:
 *          duplicate member", "canopy_coverage: invalid member"); DATAMUNGE_LENGTH_ERROR
 *          ("canopy_coverage: pair budget exceeded"); DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_canopy_coverage(size_t point_count,
                                                                      const datamunge_algorithms_Canopy* canopies,
                                                                      size_t canopy_count, size_t max_pair_visits,
                                                                      datamunge_algorithms_CanopyCoverage* out);

/** @brief Releases the members of a coverage and zeroes it (NULL is ignored).
 *  @param coverage The coverage. */
DATAMUNGE_C_API void datamunge_algorithms_CanopyCoverage_free(datamunge_algorithms_CanopyCoverage* coverage);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CANOPY_CLUSTERING_H */
