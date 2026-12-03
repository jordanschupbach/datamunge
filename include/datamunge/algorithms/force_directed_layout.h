/** @file force_directed_layout.h
 *  @brief Fruchterman-Reingold force-directed layout with fixed linear cooling, work counters,
 *         optional per-sweep frames and layout-quality metrics.
 *
 *  Seeded runs draw each initial coordinate with datamunge_random_uniform(-0.5, 0.5) over an
 *  MT19937-64 engine (x before y, vertex order). Every sweep applies k^2/d repulsion over all
 *  pairs and d^2/k attraction over the edge records (k = 1/sqrt(n), distances floored at 1e-9),
 *  then moves each vertex by at most 0.1 (1 - iteration / iterations). The result is centred and
 *  scaled to unit maximum radius. Arithmetic is checked for finiteness.
 *
 *  C++: datamunge/algorithms/force_directed_layout.hpp wraps this API.
 *
 *  Reference: Fruchterman and Reingold (1991), Graph drawing by force-directed placement,
 *  Softw. Pract. Exper. 21(11).
 */
#ifndef DATAMUNGE_ALGORITHMS_FORCE_DIRECTED_LAYOUT_H
#define DATAMUNGE_ALGORITHMS_FORCE_DIRECTED_LAYOUT_H

#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Undirected edge record (loops and duplicates allowed). */
typedef struct datamunge_algorithms_ForceDirectedEdge {
  size_t u; /**< First endpoint. */
  size_t v; /**< Second endpoint. */
} datamunge_algorithms_ForceDirectedEdge;

/** @brief Work counters and normalization metadata. */
typedef struct datamunge_algorithms_ForceDirectedWork {
  size_t vertices;             /**< Vertex count. */
  size_t edge_records;         /**< Input records. */
  size_t nonloop_edges;        /**< Records with distinct endpoints. */
  size_t iterations_requested; /**< Requested sweeps. */
  size_t completed_iterations; /**< Completed sweeps (zero when n < 2). */
  size_t pair_visits;          /**< Repulsion pair visits. */
  size_t edge_visits;          /**< Edge loop visits. */
  size_t attraction_visits;    /**< Nonloop attraction updates. */
  size_t vertex_moves;         /**< Vertex updates. */
  size_t uniform_values;       /**< Uniform draws (2n seeded, 0 supplied). */
  bool seeded;                 /**< Initialization used the engine. */
  uint64_t seed;               /**< Engine seed (0 for supplied positions). */
  double k;                    /**< 1/sqrt(n) for n >= 2, else 0. */
  bool normalized;             /**< Final centring/scaling ran. */
  datamunge_algorithms_Point2D mean; /**< Mean subtracted. */
  double scale;                /**< Maximum centred radius before division. */
} datamunge_algorithms_ForceDirectedWork;

/** @brief One sweep (each array has vertex_count points). */
typedef struct datamunge_algorithms_ForceDirectedFrame {
  size_t iteration;                           /**< Zero-based sweep. */
  double temperature;                         /**< Step cap. */
  datamunge_algorithms_Point2D* positions;    /**< Raw positions after the sweep. */
  datamunge_algorithms_Point2D* repulsion;    /**< Displacement after repulsion. */
  datamunge_algorithms_Point2D* displacement; /**< Net displacement before moves. */
} datamunge_algorithms_ForceDirectedFrame;

/** @brief Layout result. Release with datamunge_algorithms_ForceDirectedTrace_free(). */
typedef struct datamunge_algorithms_ForceDirectedTrace {
  datamunge_algorithms_ForceDirectedEdge* edges;   /**< Input copy (traces only). */
  size_t edge_count;                               /**< Number of copied edges. */
  datamunge_algorithms_Point2D* initial;           /**< Initial positions (traces only). */
  datamunge_algorithms_Point2D* raw_final;         /**< Positions before normalization (traces only). */
  datamunge_algorithms_Point2D* positions;         /**< Output positions. */
  size_t vertex_count;                             /**< Points per array. */
  datamunge_algorithms_ForceDirectedFrame* frames; /**< Sweeps (traces only). */
  size_t frame_count;                              /**< Number of frames. */
  datamunge_algorithms_ForceDirectedWork work;     /**< Counters and metadata. */
} datamunge_algorithms_ForceDirectedTrace;

/** @brief Layout-quality measurements. */
typedef struct datamunge_algorithms_ForceDirectedMetrics {
  size_t vertices;                  /**< Points. */
  size_t edge_records;              /**< Edge records. */
  size_t active_edges;              /**< Nonloop records. */
  size_t pair_visits;               /**< Unordered pairs. */
  size_t clamped_pairs;             /**< Pairs closer than 1e-9. */
  long double centroid_x;           /**< Mean x. */
  long double centroid_y;           /**< Mean y. */
  long double max_radius;           /**< Maximum distance from the centroid. */
  long double min_pair_distance;    /**< Minimum pair distance (0 with fewer than two points). */
  long double mean_edge_length;     /**< Mean nonloop record length. */
  long double repulsion_potential;  /**< Regularized repulsion integral. */
  long double attraction_potential; /**< Regularized attraction integral. */
  long double potential;            /**< Sum of both. */
} datamunge_algorithms_ForceDirectedMetrics;

/** @brief Releases everything @p t owns and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ForceDirectedTrace_free(datamunge_algorithms_ForceDirectedTrace* t);

/** @brief Runs the layout.
 *  @param vertex_count Vertex count (ignored when @p initial is given: it then has this many points).
 *  @param initial Finite starting positions, or NULL to draw them from @p seed (any non-NULL pointer
 *         with vertex_count 0 is a supplied empty layout).
 *  @param edges Edge records; may be NULL when edge_count is 0.
 *  @param edge_count Number of records.
 *  @param iterations Sweeps (C++ default 500).
 *  @param seed Engine seed for seeded runs (C++ default 42).
 *  @param capture Nonzero to record the input, initial/raw positions and frames.
 *  @param max_entries Whole-trace entry cap when capturing (see trace_entries); zero disables it.
 *  @param out Receives the result; release with datamunge_algorithms_ForceDirectedTrace_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an endpoint or coordinate;
 *          DATAMUNGE_LENGTH_ERROR for counts/capacity or the cap; DATAMUNGE_OVERFLOW for nonfinite
 *          arithmetic; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_force_directed_layout_run(
    size_t vertex_count, const datamunge_algorithms_Point2D* initial,
    const datamunge_algorithms_ForceDirectedEdge* edges, size_t edge_count, size_t iterations, uint64_t seed,
    int capture, size_t max_entries, datamunge_algorithms_ForceDirectedTrace* out);

/** @brief Entries a trace would hold: e + 3n + t'(1 + 3n), t' = t when n >= 2 else 0.
 *  @param vertex_count n.
 *  @param edge_count e.
 *  @param iterations t.
 *  @param out Receives the count.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_force_directed_layout_trace_entries(size_t vertex_count,
                                                                                         size_t edge_count,
                                                                                         size_t iterations,
                                                                                         size_t* out);

/** @brief Measures a layout.
 *  @param points Finite points; may be NULL when point_count is 0.
 *  @param point_count Number of points.
 *  @param edges Edge records.
 *  @param edge_count Number of records.
 *  @param out Receives the metrics.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_force_directed_layout_metrics(
    const datamunge_algorithms_Point2D* points, size_t point_count,
    const datamunge_algorithms_ForceDirectedEdge* edges, size_t edge_count,
    datamunge_algorithms_ForceDirectedMetrics* out);

/** @brief The path 0-1-2-3 used by the examples.
 *  @param out Receives 3 library-allocated edges; release with datamunge_free().
 *  @param count Receives 3.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_force_directed_layout_example_edges(
    datamunge_algorithms_ForceDirectedEdge** out, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FORCE_DIRECTED_LAYOUT_H */
