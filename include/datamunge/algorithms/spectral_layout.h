/** @file spectral_layout.h
 *  @brief Spectral graph layout from cyclic-by-largest Jacobi rotations of the graph Laplacian.
 *
 *  Builds the dense combinatorial Laplacian (loops ignored, duplicate edges add), diagonalizes it
 *  with classical Jacobi rotations on the largest off-diagonal entry, sorts eigenvalues ascending
 *  (stable), and places vertices at the second/third eigenvector entries, centred and scaled to
 *  unit maximum radius.
 *
 *  C++: datamunge/algorithms/spectral_layout.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_SPECTRAL_LAYOUT_H
#define DATAMUNGE_ALGORITHMS_SPECTRAL_LAYOUT_H

#include <datamunge/algorithms/layout_geometry.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An undirected edge (C++ std::pair<size_t, size_t>). */
typedef struct datamunge_algorithms_SpectralEdge {
  size_t first;  /**< First endpoint. */
  size_t second; /**< Second endpoint. */
} datamunge_algorithms_SpectralEdge;

/** @brief Policies (C++ defaults 1e-12, 256, 0, 200000000, 1000000). */
typedef struct datamunge_algorithms_SpectralLayoutOptions {
  double tolerance;          /**< Finite positive off-diagonal stopping threshold. */
  size_t max_vertices;       /**< Matrix order cap; zero disables. */
  size_t max_rotations;      /**< Rotation cap; zero chooses 50*n*n. */
  size_t max_scan_visits;    /**< Pivot-search entry cap; zero disables. */
  size_t max_history_values; /**< Records plus copied diagonal entries cap; zero disables. */
} datamunge_algorithms_SpectralLayoutOptions;

/** @brief One rotation (trace only). */
typedef struct datamunge_algorithms_SpectralRotation {
  size_t first;     /**< Pivot row. */
  size_t second;    /**< Pivot column. */
  double largest;   /**< Largest absolute off-diagonal entry before the rotation. */
  double angle;     /**< Rotation angle in radians. */
  double* diagonal; /**< Diagonal after the rotation (n entries, owned). */
} datamunge_algorithms_SpectralRotation;

/** @brief Layout and eigensystem. Release with datamunge_algorithms_SpectralLayoutRun_free(). */
typedef struct datamunge_algorithms_SpectralLayoutRun {
  size_t vertex_count;                     /**< n. */
  datamunge_algorithms_Point2D* positions; /**< n centred, scaled positions. */
  double* laplacian;                       /**< n*n row-major Laplacian. */
  double* eigenvalues;                     /**< n ascending eigenvalues. */
  double* eigenvectors;                    /**< n*n row-major, columns in eigenvalue order. */
  bool converged;                          /**< Largest off-diagonal below tolerance. */
  double remaining_off_diagonal;           /**< Final largest absolute off-diagonal entry. */
  size_t rotations;                        /**< Rotations executed. */
  size_t scan_visits;                      /**< Pivot-search entries read. */
  datamunge_algorithms_SpectralRotation* history; /**< Rotations (trace only). */
  size_t history_count;                           /**< Number of history records. */
} datamunge_algorithms_SpectralLayoutRun;

/** @brief Returns the default policies. */
DATAMUNGE_C_API datamunge_algorithms_SpectralLayoutOptions datamunge_algorithms_SpectralLayoutOptions_default(void);

/** @brief Computes the spectral layout of a graph with @p n vertices.
 *  @param n Vertex count.  @param edges Undirected edges.  @param edge_count Their number.
 *  @param options Policies (NULL for the defaults).  @param capture Nonzero to record rotations.
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("spectral: tolerance", "spectral: endpoint");
 *          DATAMUNGE_LENGTH_ERROR ("spectral: vertices/cells", "spectral: rotation capacity",
 *          "spectral: scans", "spectral: history capacity", "spectral: history");
 *          DATAMUNGE_OVERFLOW ("spectral: arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_spectral_layout_run(
    size_t n, const datamunge_algorithms_SpectralEdge* edges, size_t edge_count,
    const datamunge_algorithms_SpectralLayoutOptions* options, int capture,
    datamunge_algorithms_SpectralLayoutRun* out);

/** @brief Releases everything @p run owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_SpectralLayoutRun_free(datamunge_algorithms_SpectralLayoutRun* run);

/** @brief Spectral layout positions with the default policies.
 *  @param n Vertex count.  @param edges Edges.  @param edge_count Their number.
 *  @param out Receives n positions (release with datamunge_free(); NULL when n is 0).
 *  @return As datamunge_algorithms_spectral_layout_run(), plus DATAMUNGE_RUNTIME_ERROR ("spectral:
 *          unresolved eigenmodes") when the rotations did not converge. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_spectral_layout(size_t n,
                                                                      const datamunge_algorithms_SpectralEdge* edges,
                                                                      size_t edge_count,
                                                                      datamunge_algorithms_Point2D** out);

/** @brief The path 0-1-...-(n-1) as n-1 edges.
 *  @param n Vertex count, at most 1000000.
 *  @param out Receives the edges (release with datamunge_free(); NULL when there are none).
 *  @param count Receives the edge count.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("spectral: path fixture"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_spectral_path_edges(size_t n,
                                                                          datamunge_algorithms_SpectralEdge** out,
                                                                          size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SPECTRAL_LAYOUT_H */
