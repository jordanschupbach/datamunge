/** @file upgma.h
 *  @brief Size-weighted average-linkage (UPGMA) clustering with work counters, and a dendrogram
 *         written into a plot builder.
 *
 *  C++: datamunge/algorithms/upgma.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_UPGMA_H
#define DATAMUNGE_ALGORITHMS_UPGMA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Largest accepted number of leaves. */
#define DATAMUNGE_ALGORITHMS_UPGMA_MAX_LEAVES 500

/** @brief One cluster merge. */
typedef struct datamunge_algorithms_UPGMAMerge {
  int left;       /**< First child ID (leaf IDs are below n). */
  int right;      /**< Second child ID. */
  double height;  /**< Half the merged distance. */
  int id;         /**< New cluster ID, n + merge index. */
  int left_size;  /**< Leaves in the left cluster. */
  int right_size; /**< Leaves in the right cluster. */
} datamunge_algorithms_UPGMAMerge;

/** @brief Merge sequence and work counters. Release with datamunge_algorithms_UPGMAResult_free(). */
typedef struct datamunge_algorithms_UPGMAResult {
  datamunge_algorithms_UPGMAMerge* merges; /**< n - 1 merges, root last (library-allocated, may be NULL). */
  size_t merge_count;                      /**< Number of merges. */
  size_t pair_checks;                      /**< Active-pair distance inspections. */
  size_t distance_updates;                 /**< Weighted averages computed. */
} datamunge_algorithms_UPGMAResult;

/** @brief Releases the merges of @p r and empties it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_UPGMAResult_free(datamunge_algorithms_UPGMAResult* r);

/** @brief UPGMA over a symmetric distance matrix: repeatedly merges the first closest active
 *         pair (row-major scan, strict <) and gives the new cluster the leaf-count-weighted
 *         average distance (long double) to the others.
 *  @param rows @p n row pointers.  @param row_sizes Their lengths.  @param n Number of rows.
 *  @param out Receives the result (zeroed on error).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("UPGMA vertex cap") for n > 500;
 *          DATAMUNGE_INVALID_ARGUMENT ("UPGMA square matrix", "UPGMA distances" for a
 *          nonfinite, negative or nonzero diagonal entry, "UPGMA symmetry");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_upgma(const double* const* rows, const size_t* row_sizes,
                                                            size_t n, datamunge_algorithms_UPGMAResult* out);

/** @brief Draws a dendrogram of @p merges over @p n leaves: one blue line per merge and a text
 *         label per leaf (its index when @p labels is empty). Writes nothing when @p n is 0.
 *  @param p Builder (normally an empty plot).
 *  @param merges The merges.  @param merge_count Their number (n - 1 when n > 1).
 *  @param n Number of leaves.
 *  @param labels Leaf labels.  @param nlabels 0 or @p n.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("UPGMA plot shape", also for merge IDs that
 *          do not form a tree over the 2n - 1 nodes); DATAMUNGE_NO_MEMORY; or a plot verb
 *          error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_upgma_plot(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_algorithms_UPGMAMerge* merges,
                                                                 size_t merge_count, size_t n,
                                                                 const datamunge_text* labels, size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UPGMA_H */
