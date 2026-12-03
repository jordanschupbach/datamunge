/** @file shamos_hoey.h
 *  @brief Shamos-Hoey any-segments-intersect sweep with an AVL status of exact orientation
 *         searches, optional actual event/search/pair histories, and a horizontal-segments generator.
 *
 *  Segments are passed as 2n endpoints (segment i is endpoints[2i], endpoints[2i + 1]). Events
 *  are ordered by (x, Start < Vertical < End, vertical lower y, segment id) with a stable merge
 *  sort; the order is unique.
 *
 *  C++: datamunge/geometry/shamos_hoey.hpp wraps this API (shamos_hoey_run, shamos_hoey_trace,
 *  any_segments_intersect, shamos_horizontal_segments).
 *
 *  Reference: M. I. Shamos and D. Hoey (1976), Geometric intersection problems, Proc. 17th IEEE
 *  Symposium on Foundations of Computer Science, 208-215.
 */
#ifndef DATAMUNGE_GEOMETRY_SHAMOS_HOEY_H
#define DATAMUNGE_GEOMETRY_SHAMOS_HOEY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Event kind (values match C++ ShamosEventKind). */
typedef enum datamunge_geometry_ShamosEventKind {
  DATAMUNGE_GEOMETRY_SHAMOS_START = 0,    /**< Insert a nonvertical segment. */
  DATAMUNGE_GEOMETRY_SHAMOS_VERTICAL = 1, /**< Query a vertical segment. */
  DATAMUNGE_GEOMETRY_SHAMOS_END = 2       /**< Remove a nonvertical segment. */
} datamunge_geometry_ShamosEventKind;

/** @brief Caps (zero disables each). */
typedef struct datamunge_geometry_ShamosOptions {
  size_t max_segments;      /**< Input segments (default 1000000). */
  size_t max_pair_tests;    /**< Segment predicate calls (default 10000000). */
  size_t max_height_tests;  /**< Orientation calls in tree searches (default 10000000). */
  size_t max_trace_entries; /**< Retained history records (default 1000000). */
} datamunge_geometry_ShamosOptions;

/** @brief The C++ defaults. @return Default options. */
DATAMUNGE_C_API datamunge_geometry_ShamosOptions datamunge_geometry_ShamosOptions_default(void);

/** @brief One processed event. */
typedef struct datamunge_geometry_ShamosEvent {
  double x;                                /**< Sweep coordinate. */
  datamunge_geometry_ShamosEventKind kind; /**< Kind. */
  size_t segment;                          /**< Segment id. */
  size_t active_after;                     /**< Active nonvertical count afterwards. */
  int tree_height_after;                   /**< AVL root height (0 when empty). */
} datamunge_geometry_ShamosEvent;

/** @brief One orientation comparison in a tree search. */
typedef struct datamunge_geometry_ShamosHeightTest {
  size_t segment; /**< Query segment. */
  size_t other;   /**< Active segment tested. */
  int sign;       /**< Orientation of the active segment and the query endpoint. */
} datamunge_geometry_ShamosHeightTest;

/** @brief One segment-pair test. */
typedef struct datamunge_geometry_ShamosPairTest {
  size_t first;    /**< First id. */
  size_t second;   /**< Second id. */
  bool intersects; /**< Closed-segment contact. */
} datamunge_geometry_ShamosPairTest;

/** @brief Result, work and (trace mode) histories. Release with datamunge_geometry_ShamosRun_free(). */
typedef struct datamunge_geometry_ShamosRun {
  bool found;                                   /**< An intersection was found. */
  size_t first;                                 /**< First witness (SIZE_MAX when none). */
  size_t second;                                /**< Second witness (SIZE_MAX when none). */
  size_t events_processed;                      /**< Events visited. */
  size_t pair_tests;                            /**< Pair predicate calls. */
  size_t height_tests;                          /**< Search orientation calls. */
  size_t rotations;                             /**< Single AVL rotations. */
  datamunge_geometry_ShamosEvent* events;       /**< Events (trace mode). */
  size_t event_count;                           /**< Their number. */
  datamunge_geometry_ShamosHeightTest* heights; /**< Search comparisons (trace mode). */
  size_t height_count;                          /**< Their number. */
  datamunge_geometry_ShamosPairTest* pairs;     /**< Pair tests (trace mode). */
  size_t pair_count;                            /**< Their number. */
} datamunge_geometry_ShamosRun;

/** @brief Releases a run and zeroes it (NULL is ignored). @param run The run. */
DATAMUNGE_C_API void datamunge_geometry_ShamosRun_free(datamunge_geometry_ShamosRun* run);

/** @brief Runs the sweep.
 *  @param endpoints 2n endpoints.  @param n Segments.  @param options Caps (NULL for defaults).
 *  @param trace Whether to keep histories.  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_INVALID_ARGUMENT "Shamos-Hoey: finite coordinates required";
 *          DATAMUNGE_LENGTH_ERROR ("Shamos-Hoey: capacity/policy", "Shamos-Hoey: complete
 *          event/node geometry"); DATAMUNGE_LOGIC_ERROR "Shamos-Hoey: missing active identity";
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_shamos_hoey_run(const datamunge_geometry_Point2D* endpoints,
                                                                    size_t n,
                                                                    const datamunge_geometry_ShamosOptions* options,
                                                                    bool trace, datamunge_geometry_ShamosRun* out);

/** @brief @p count horizontal segments (0, i gap)-(length, i gap) as 2 count endpoints.
 *  @param count Segments (C++ default 16).  @param gap Positive spacing (default 1).
 *  @param length Positive length (default 10).  @param max_segments Cap (zero disables).
 *  @param out Receives the endpoints (datamunge_free; NULL when empty).
 *  @return DATAMUNGE_INVALID_ARGUMENT "horizontal segments: positive finite dimensions";
 *          DATAMUNGE_LENGTH_ERROR "horizontal segments: complete geometry"; DATAMUNGE_OVERFLOW
 *          ("horizontal segments: y range", "horizontal segments: distinct y range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_shamos_horizontal_segments(size_t count, double gap,
                                                                               double length, size_t max_segments,
                                                                               datamunge_geometry_Point2D** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_SHAMOS_HOEY_H */
