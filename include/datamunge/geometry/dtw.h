/** @file dtw.h
 *  @brief Absolute-loss dynamic time warping with work counters, cell traces, witness costs
 *         and alignment plots.
 *
 *  C++: datamunge/geometry/dtw.hpp wraps this API (dtw_trace_entries, dynamic_time_warping_work,
 *  dynamic_time_warping, dynamic_time_warping_trace, dtw_path_cost, plot_dtw_alignment).
 *
 *  Reference: H. Sakoe and S. Chiba (1978), Dynamic programming algorithm optimization for
 *  spoken word recognition, IEEE Trans. ASSP 26(1).
 */
#ifndef DATAMUNGE_GEOMETRY_DTW_H
#define DATAMUNGE_GEOMETRY_DTW_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Selected predecessor of a cell (C++ DTWPredecessor). */
typedef enum datamunge_geometry_DTWPredecessor {
  DATAMUNGE_GEOMETRY_DTW_ORIGIN = 0,         /**< Cell (0,0). */
  DATAMUNGE_GEOMETRY_DTW_DIAGONAL = 1,       /**< (i-1, j-1). */
  DATAMUNGE_GEOMETRY_DTW_ADVANCE_A = 2,      /**< (i-1, j). */
  DATAMUNGE_GEOMETRY_DTW_ADVANCE_B = 3,      /**< (i, j-1). */
  DATAMUNGE_GEOMETRY_DTW_UNREPRESENTABLE = 4 /**< Accumulated cost not finite. */
} datamunge_geometry_DTWPredecessor;

/** @brief Work counters (C++ DTWWork). */
typedef struct datamunge_geometry_DTWWork {
  uint64_t cells;             /**< n * m recurrence evaluations. */
  uint64_t predecessor_reads; /**< Three per cell. */
  uint64_t traceback_steps;   /**< Output index pairs, including the origin. */
} datamunge_geometry_DTWWork;

/** @brief Optimal path and loss (C++ DTWResult). Release with datamunge_geometry_DTWResult_free(). */
typedef struct datamunge_geometry_DTWResult {
  double distance; /**< Summed absolute loss. */
  int* path_a;     /**< Zero-based a indices from 0 to n-1 (library-allocated). */
  int* path_b;     /**< Parallel b indices. */
  size_t length;   /**< Number of index pairs. */
} datamunge_geometry_DTWResult;

/** @brief Result plus work (C++ DTWComputation). Release with datamunge_geometry_DTWComputation_free(). */
typedef struct datamunge_geometry_DTWComputation {
  datamunge_geometry_DTWResult result; /**< Path and loss. */
  datamunge_geometry_DTWWork work;     /**< Counters. */
} datamunge_geometry_DTWComputation;

/** @brief Per-cell capture (C++ DTWTrace without the input copies). Release with
 *         datamunge_geometry_DTWTrace_free(). */
typedef struct datamunge_geometry_DTWTrace {
  double* cumulative;                  /**< n * m row-major prefix costs. */
  uint8_t* predecessors;               /**< n * m datamunge_geometry_DTWPredecessor values. */
  size_t cells;                        /**< n * m. */
  datamunge_geometry_DTWResult result; /**< Path and loss. */
  datamunge_geometry_DTWWork work;     /**< Counters. */
  size_t captured_entries;             /**< n + m + 2 n m. */
} datamunge_geometry_DTWTrace;

/** @brief Logical capture size n + m + 2 n m.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DTW inputs must be nonempty");
 *          DATAMUNGE_LENGTH_ERROR ("DTW index or product bounds exceeded", "DTW capture geometry
 *          overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_dtw_trace_entries(size_t n, size_t m, size_t* out);

/** @brief Optimal alignment of two finite series.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; the geometry errors; DATAMUNGE_INVALID_ARGUMENT ("DTW inputs must be
 *          finite"); DATAMUNGE_OVERFLOW ("DTW optimal cost exceeds finite double range");
 *          DATAMUNGE_LOGIC_ERROR ("DTW finite traceback invariant failed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_dynamic_time_warping_work(
    const double* a, size_t n, const double* b, size_t m, datamunge_geometry_DTWComputation* out);

/** @brief Releases a computation and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DTWComputation_free(datamunge_geometry_DTWComputation* c);

/** @brief Releases a result's paths and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DTWResult_free(datamunge_geometry_DTWResult* r);

/** @brief Alignment with every cell's prefix cost and predecessor.
 *  @param max_entries Cap on n + m + 2 n m; zero disables it.
 *  @return As datamunge_geometry_dynamic_time_warping_work(), plus DATAMUNGE_LENGTH_ERROR ("DTW
 *          complete capture cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_dynamic_time_warping_trace(const double* a, size_t n,
                                                                               const double* b, size_t m,
                                                                               size_t max_entries,
                                                                               datamunge_geometry_DTWTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_geometry_DTWTrace_free(datamunge_geometry_DTWTrace* t);

/** @brief Summed absolute loss of a monotone witness path.
 *  @return DATAMUNGE_OK; the input errors; DATAMUNGE_INVALID_ARGUMENT ("DTW witness paths must be
 *          nonempty and parallel", "DTW witness index outside input", "DTW witness step must advance
 *          one or both axes by one", "DTW witness endpoints must cover both complete inputs");
 *          DATAMUNGE_OVERFLOW ("DTW witness cost exceeds finite double range"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_dtw_path_cost(const double* a, size_t n, const double* b, size_t m,
                                                                  const int* path_a, size_t na, const int* path_b,
                                                                  size_t nb, double* out);

/** @brief Draws both series (b shifted down, a up by @p offset) and the alignment segments.
 *  @param distance The result's distance (must equal the witness cost).
 *  @param max_pairs Pair cap; zero disables it.
 *  @return DATAMUNGE_OK; datamunge_geometry_dtw_path_cost() errors; DATAMUNGE_INVALID_ARGUMENT
 *          ("DTW drawing requires exact witness cost and finite nonnegative offset");
 *          DATAMUNGE_OVERFLOW ("DTW first display offset overflows", "DTW second display offset
 *          overflows"); DATAMUNGE_LENGTH_ERROR ("DTW complete drawing pair cap exceeded");
 *          DATAMUNGE_NO_MEMORY; or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_plot_dtw_alignment(datamunge_plot_PlotBuilder* p, const double* a,
                                                                       size_t n, const double* b, size_t m,
                                                                       double distance, const int* path_a,
                                                                       size_t na, const int* path_b, size_t nb,
                                                                       double offset, size_t max_pairs);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_DTW_H */
