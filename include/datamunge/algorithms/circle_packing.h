/** @file circle_packing.h
 *  @brief Fixed-sweep dense pair-relaxation circle layout with raw snapshots and disk-contact
 *         diagnostics.
 *
 *  Vertices start evenly on a radius-3 circle. Each simultaneous (Jacobi) sweep pulls adjacent
 *  unit disks toward centre distance 2 and pushes non-adjacent disks apart below 2.15; the result
 *  is centred, scaled to unit extent and given radius 0.45. Working arithmetic is long double and
 *  checked for finiteness.
 *
 *  C++: datamunge/algorithms/circle_packing.hpp wraps this API.
 *
 *  Reference: Fruchterman and Reingold (1991), Graph drawing by force-directed placement,
 *  Softw. Pract. Exper. 21(11) (force-relaxation layout family).
 */
#ifndef DATAMUNGE_ALGORITHMS_CIRCLE_PACKING_H
#define DATAMUNGE_ALGORITHMS_CIRCLE_PACKING_H

#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Unordered input edge. */
typedef struct datamunge_algorithms_CirclePackingEdge {
  size_t u; /**< First endpoint. */
  size_t v; /**< Second endpoint. */
} datamunge_algorithms_CirclePackingEdge;

/** @brief Controls (C++ defaults: 1000, 0.08, 0, 100, 0). */
typedef struct datamunge_algorithms_CirclePackingOptions {
  size_t iterations;      /**< Sweeps; zero returns normalized initial positions. */
  double step_size;       /**< Finite nonnegative displacement factor. */
  size_t max_pair_visits; /**< Relaxation pair-inspection cap; zero unlimited. */
  size_t snapshot_stride; /**< Positive recording interval (traces). */
  size_t max_snapshots;   /**< Frame-count cap for traces; zero unlimited. */
} datamunge_algorithms_CirclePackingOptions;

/** @brief Disk-contact diagnostics. */
typedef struct datamunge_algorithms_CirclePackingMetrics {
  size_t circle_count;         /**< Disks. */
  size_t unique_edges;         /**< Distinct unordered nonloop edges. */
  size_t pair_visits;          /**< Pair measurements. */
  size_t overlapping_pairs;    /**< Pairs with gap below -tolerance. */
  size_t edge_contacts;        /**< Edges with |gap| <= tolerance. */
  size_t nonedge_contacts;     /**< Nonedges with |gap| <= tolerance. */
  size_t zero_radii;           /**< Disks with radius exactly zero. */
  long double min_gap;         /**< Minimum signed gap (0 with fewer than two disks). */
  long double max_edge_error;  /**< Maximum |gap| on edges. */
  long double edge_stress;     /**< Sum of squared edge gaps. */
  long double overlap_penalty; /**< Sum of squared negative gaps. */
} datamunge_algorithms_CirclePackingMetrics;

/** @brief One raw state. */
typedef struct datamunge_algorithms_CirclePackingFrame {
  size_t iteration;                      /**< Completed sweeps. */
  datamunge_algorithms_Circle2D* circles; /**< Raw centres with unit radii. */
  size_t circle_count;                   /**< Number of circles. */
  long double edge_stress;               /**< Sum of (distance - 2)^2 on edges. */
  long double nonedge_penalty;           /**< Sum of max(0, 2.15 - distance)^2 on nonedges. */
  long double energy;                    /**< Half the sum of both penalties. */
  long double max_displacement;          /**< Largest movement in the last sweep. */
} datamunge_algorithms_CirclePackingFrame;

/** @brief Work counters. */
typedef struct datamunge_algorithms_CirclePackingWork {
  size_t validated_edges;      /**< Endpoint validations. */
  size_t unique_edges;         /**< Distinct nonloop adjacencies. */
  size_t ignored_self_loops;   /**< Loop inputs. */
  size_t collapsed_duplicates; /**< Repeated/reversed inputs. */
  size_t completed_iterations; /**< Completed sweeps. */
  size_t pair_visits;          /**< Relaxation pair inspections. */
  size_t position_updates;     /**< Per-vertex updates. */
  size_t frame_pair_visits;    /**< Snapshot-energy pair measurements. */
  size_t output_pair_visits;   /**< Final diagnostic pair measurements (traces). */
} datamunge_algorithms_CirclePackingWork;

/** @brief Layout, frames and diagnostics. Release with datamunge_algorithms_CirclePackingTrace_free(). */
typedef struct datamunge_algorithms_CirclePackingTrace {
  datamunge_algorithms_CirclePackingOptions options;  /**< Requested controls. */
  datamunge_algorithms_Circle2D* circles;             /**< Normalized output (radius 0.45). */
  size_t circle_count;                                /**< Number of circles. */
  datamunge_algorithms_CirclePackingFrame* frames;    /**< Raw snapshots (traces only). */
  size_t frame_count;                                 /**< Number of frames. */
  datamunge_algorithms_Point2D normalization_center;  /**< Mean subtracted before scaling. */
  long double normalization_scale;                    /**< Maximum centred radius, or 1. */
  datamunge_algorithms_CirclePackingMetrics output_metrics; /**< Output diagnostics at 1e-9 (traces only). */
  datamunge_algorithms_CirclePackingWork work;        /**< Counters. */
} datamunge_algorithms_CirclePackingTrace;

/** @brief Releases everything @p t owns and zeroes it (NULL is allowed).
 *  @param t The trace. */
DATAMUNGE_C_API void datamunge_algorithms_CirclePackingTrace_free(datamunge_algorithms_CirclePackingTrace* t);

/** @brief Measures disk gaps against a graph.
 *  @param circles Finite disks with nonnegative radii; may be NULL when circle_count is 0.
 *  @param circle_count Number of disks.
 *  @param edges Edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param tolerance Finite nonnegative contact tolerance (C++ default 1e-9).
 *  @param out Receives the metrics.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a bad tolerance, disk or endpoint;
 *          DATAMUNGE_LENGTH_ERROR / DATAMUNGE_OVERFLOW on size or arithmetic limits; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_circle_packing_metrics(
    const datamunge_algorithms_Circle2D* circles, size_t circle_count,
    const datamunge_algorithms_CirclePackingEdge* edges, size_t edge_count, double tolerance,
    datamunge_algorithms_CirclePackingMetrics* out);

/** @brief Runs the layout.
 *  @param vertex_count Vertex count.
 *  @param edges Edges; may be NULL when edge_count is 0.
 *  @param edge_count Number of edges.
 *  @param options Controls (snapshot fields validated but otherwise unused).
 *  @param out Receives vertex_count library-allocated circles (NULL when 0); release with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for an endpoint, step or zero stride;
 *          DATAMUNGE_LENGTH_ERROR for caps or size limits; DATAMUNGE_OVERFLOW for nonfinite arithmetic;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_circle_packing_layout(
    size_t vertex_count, const datamunge_algorithms_CirclePackingEdge* edges, size_t edge_count,
    datamunge_algorithms_CirclePackingOptions options, datamunge_algorithms_Circle2D** out);

/** @brief As datamunge_algorithms_circle_packing_layout(), with frames and output diagnostics.
 *  @param vertex_count Vertex count.
 *  @param edges Edges.
 *  @param edge_count Number of edges.
 *  @param options Controls.
 *  @param out Receives the trace; release with datamunge_algorithms_CirclePackingTrace_free().
 *  @return As the layout call; DATAMUNGE_LENGTH_ERROR for the snapshot cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_circle_packing_trace(
    size_t vertex_count, const datamunge_algorithms_CirclePackingEdge* edges, size_t edge_count,
    datamunge_algorithms_CirclePackingOptions options, datamunge_algorithms_CirclePackingTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CIRCLE_PACKING_H */
