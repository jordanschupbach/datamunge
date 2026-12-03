/** @file laplacian_smoothing.h
 *  @brief Jacobi Laplacian smoothing of a planar graph and its Dirichlet energy.
 *
 *  Each sweep moves every free vertex with neighbours toward the mean of its neighbours (read
 *  from the previous state) by the factor lambda; nonfinite double sums fall back to long double.
 *  The adjacency must be reciprocal with equal multiplicities.
 *
 *  C++: datamunge/geometry/laplacian_smoothing.hpp wraps this API. Neighbour lists are passed as
 *  row pointers with their lengths; @c fixed may be shorter than the vertex count (missing flags
 *  are free).
 */
#ifndef DATAMUNGE_GEOMETRY_LAPLACIAN_SMOOTHING_H
#define DATAMUNGE_GEOMETRY_LAPLACIAN_SMOOTHING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Work counters. */
typedef struct datamunge_geometry_LaplacianWork {
  size_t sweeps;           /**< Completed passes. */
  size_t updated_vertices; /**< Free nonisolated updates. */
  size_t pinned_skips;     /**< Skips of fixed vertices. */
  size_t isolated_skips;   /**< Skips of free isolated vertices. */
  size_t neighbor_reads;   /**< Neighbour points read. */
  size_t energy_edges;     /**< Trace-only energy edge evaluations. */
} datamunge_geometry_LaplacianWork;

/** @brief Final state and work. Release with datamunge_geometry_LaplacianAnalysis_free(). */
typedef struct datamunge_geometry_LaplacianAnalysis {
  datamunge_geometry_Point2D* vertices; /**< Final points (vertex_count entries). */
  size_t vertex_count;                  /**< Number of vertices. */
  datamunge_geometry_LaplacianWork work; /**< Counters. */
} datamunge_geometry_LaplacianAnalysis;

/** @brief One vertex update (trace only). */
typedef struct datamunge_geometry_LaplacianUpdate {
  size_t iteration;                    /**< Sweep index. */
  size_t vertex;                       /**< Updated vertex. */
  size_t neighbor_count;               /**< Neighbourhood multiplicity. */
  datamunge_geometry_Point2D before;   /**< Old point. */
  datamunge_geometry_Point2D centroid; /**< Neighbour mean used. */
  datamunge_geometry_Point2D after;    /**< New point. */
  bool widened_centroid;               /**< Whether a long double mean was used. */
  bool widened_update;                 /**< Whether a long double blend was used. */
} datamunge_geometry_LaplacianUpdate;

/** @brief States, energies and updates. Release with datamunge_geometry_LaplacianTrace_free(). */
typedef struct datamunge_geometry_LaplacianTrace {
  datamunge_geometry_Point2D* states;          /**< state_count * vertex_count points, state-major. */
  size_t state_count;                          /**< Initial state plus one per sweep. */
  long double* energies;                       /**< Energy of every state (state_count entries). */
  datamunge_geometry_LaplacianUpdate* updates; /**< Updates, sweep then vertex order. */
  size_t update_count;                         /**< Number of updates. */
  datamunge_geometry_Point2D* result;          /**< Final points (vertex_count entries). */
  size_t vertex_count;                         /**< Number of vertices. */
  datamunge_geometry_LaplacianWork work;       /**< Counters. */
  size_t captured_entries;                     /**< Declared logical capture count. */
} datamunge_geometry_LaplacianTrace;

/** @brief Smooths @p vertices with @p iterations Jacobi sweeps.
 *  @param vertices Points.  @param n Their number.  @param neighbors Neighbour rows (n entries).
 *  @param neighbor_sizes Row lengths.  @param neighbor_rows Number of rows (must equal n).
 *  @param fixed Pin flags (nonzero = fixed), at most n.  @param fixed_count Their number.
 *  @param lambda Relaxation in [0, 1].  @param iterations Sweeps (>= 0).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Laplacian vertex ids", "Laplacian count overflow");
 *          DATAMUNGE_INVALID_ARGUMENT ("Laplacian shape/parameters", "Laplacian finite vertices",
 *          "Laplacian neighbor id", "Laplacian reciprocal multiplicity"); DATAMUNGE_OVERFLOW
 *          ("Laplacian finite double range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_laplacian_smooth_analyze(
    const datamunge_geometry_Point2D* vertices, size_t n, const int* const* neighbors, const size_t* neighbor_sizes,
    size_t neighbor_rows, const char* fixed, size_t fixed_count, double lambda, int iterations,
    datamunge_geometry_LaplacianAnalysis* out);

/** @brief Releases the vertices of @p analysis (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_geometry_LaplacianAnalysis_free(datamunge_geometry_LaplacianAnalysis* analysis);

/** @brief Sum over undirected edges (each i < j entry) of squared lengths, in long double, rounded.
 *  @return DATAMUNGE_OK; validation errors as above; DATAMUNGE_OVERFLOW ("Laplacian energy range",
 *          "Laplacian finite double range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_dirichlet_energy(const datamunge_geometry_Point2D* vertices,
                                                                     size_t n, const int* const* neighbors,
                                                                     const size_t* neighbor_sizes,
                                                                     size_t neighbor_rows, double* out);

/** @brief Smooths and records every state, energy and update.
 *  @param max_entries Logical capture quota (2n + E + 1 + iterations * (n + 1 + R)); zero disables.
 *  @return As datamunge_geometry_laplacian_smooth_analyze(), plus DATAMUNGE_LENGTH_ERROR ("Laplacian
 *          complete trajectory geometry", "Laplacian trace quota") and DATAMUNGE_OVERFLOW
 *          ("Laplacian energy range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_laplacian_smooth_trace(
    const datamunge_geometry_Point2D* vertices, size_t n, const int* const* neighbors, const size_t* neighbor_sizes,
    size_t neighbor_rows, const char* fixed, size_t fixed_count, double lambda, int iterations, size_t max_entries,
    datamunge_geometry_LaplacianTrace* out);

/** @brief Releases everything @p trace owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_LaplacianTrace_free(datamunge_geometry_LaplacianTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_LAPLACIAN_SMOOTHING_H */
