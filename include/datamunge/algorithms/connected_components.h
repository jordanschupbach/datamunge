/** @file connected_components.h
 *  @brief Two-pass connected-component labelling of a binary image (4- or 8-connectivity) with a
 *         union-find forest (union by rank, path halving), optional records, and per-component stats.
 *
 *  C++: datamunge/algorithms/connected_components.hpp wraps this API (datamunge::algorithms::connected_components,
 *  connected_components_analyze, connected_components_trace, connected_component_stats,
 *  component_blobs_example, component_checkerboard).
 *
 *  Images are passed as row pointers with per-row lengths (all rows must have the same length); nonzero
 *  cells are foreground. Label images are returned row-major (rows * cols ints).
 *
 *  Reference: A. Rosenfeld and J. L. Pfaltz (1966), Sequential operations in digital picture processing,
 *  Journal of the ACM 13(4), 471-494, doi:10.1145/321356.321357.
 */
#ifndef DATAMUNGE_ALGORITHMS_CONNECTED_COMPONENTS_H
#define DATAMUNGE_ALGORITHMS_CONNECTED_COMPONENTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Side length of datamunge_algorithms_component_blobs_example(). */
#define DATAMUNGE_ALGORITHMS_COMPONENT_BLOBS_SIZE 12

/** @brief Dense labels 1..count (0 background). Release with datamunge_algorithms_ConnectedComponents_free(). */
typedef struct datamunge_algorithms_ConnectedComponents {
  int* labels; /**< rows * cols labels, row-major. */
  size_t rows; /**< Rows. */
  size_t cols; /**< Columns. */
  int count;   /**< Number of components. */
} datamunge_algorithms_ConnectedComponents;

/** @brief Limits (0 means unlimited). */
typedef struct datamunge_algorithms_ComponentLabelOptions {
  size_t max_cells;  /**< Limit on rows * cols. */
  size_t max_events; /**< Limit on cell and union records (trace only). */
} datamunge_algorithms_ComponentLabelOptions;

/** @brief Work counts. */
typedef struct datamunge_algorithms_ComponentLabelWork {
  size_t validated_cells;   /**< rows * cols. */
  size_t first_pass_cells;  /**< Cells scanned in the first pass. */
  size_t second_pass_cells; /**< Cells scanned in the second pass. */
  size_t foreground;        /**< Nonzero cells. */
  size_t neighbor_probes;   /**< Earlier neighbours inspected. */
  size_t neighbor_labels;   /**< Labelled earlier neighbours. */
  size_t labels_created;    /**< Provisional labels created. */
  size_t union_calls;       /**< Union attempts. */
  size_t successful_unions; /**< Unions of distinct roots. */
  size_t find_calls;        /**< Find calls. */
  size_t find_steps;        /**< Path-halving steps. */
  size_t parent_writes;     /**< Parent assignments. */
  size_t remapped_cells;    /**< Foreground cells given dense labels. */
} datamunge_algorithms_ComponentLabelWork;

/** @brief First-pass record of one foreground cell. */
typedef struct datamunge_algorithms_ComponentLabelCell {
  size_t row;            /**< Row. */
  size_t col;            /**< Column. */
  int earlier_labels[4]; /**< Labels of earlier neighbours (unused entries 0). */
  size_t earlier_count;  /**< Number of labelled earlier neighbours. */
  int assigned;          /**< Provisional label written. */
  bool created;          /**< Whether a new label was created. */
  size_t union_begin;    /**< First union record. */
  size_t union_end;      /**< One past the last union record. */
} datamunge_algorithms_ComponentLabelCell;

/** @brief One union attempt. */
typedef struct datamunge_algorithms_ComponentLabelUnion {
  int a;       /**< First label. */
  int b;       /**< Second label. */
  int root_a;  /**< Root of a. */
  int root_b;  /**< Root of b. */
  int winner;  /**< Resulting root. */
  int loser;   /**< Attached root, or 0. */
  bool merged; /**< Whether distinct roots were joined. */
} datamunge_algorithms_ComponentLabelUnion;

/** @brief Labels and work. Release with datamunge_algorithms_ComponentLabelAnalysis_free(). */
typedef struct datamunge_algorithms_ComponentLabelAnalysis {
  datamunge_algorithms_ConnectedComponents result; /**< Labels. */
  datamunge_algorithms_ComponentLabelWork work;    /**< Work counts. */
} datamunge_algorithms_ComponentLabelAnalysis;

/** @brief Labels, work and records. Release with datamunge_algorithms_ComponentLabelTrace_free(). */
typedef struct datamunge_algorithms_ComponentLabelTrace {
  datamunge_algorithms_ComponentLabelAnalysis analysis; /**< Labels and work. */
  int* provisional;                                    /**< First-pass labels (rows * cols). */
  datamunge_algorithms_ComponentLabelCell* cells;      /**< One record per foreground cell. */
  size_t cell_count;                                   /**< Number of cell records. */
  datamunge_algorithms_ComponentLabelUnion* unions;    /**< Union attempts. */
  size_t union_count;                                  /**< Number of union records. */
  int* parents;                                        /**< Final parent forest (index 0 is background). */
  size_t parent_count;                                 /**< Forest size. */
  int* root_to_dense;                                  /**< Dense label of each root (parent_count entries). */
} datamunge_algorithms_ComponentLabelTrace;

/** @brief Statistics of one component. */
typedef struct datamunge_algorithms_ConnectedComponentStats {
  int label;           /**< Label. */
  size_t area;         /**< Cells. */
  size_t min_row;      /**< Minimum row. */
  size_t min_col;      /**< Minimum column. */
  size_t max_row;      /**< Maximum row. */
  size_t max_col;      /**< Maximum column. */
  double centroid_row; /**< Mean row. */
  double centroid_col; /**< Mean column. */
  size_t perimeter4;   /**< Exposed 4-neighbour edges. */
} datamunge_algorithms_ConnectedComponentStats;

/** @brief Labels connected foreground regions (no limits).
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param eight_connected Use 8-connectivity instead of 4.
 *  @param out Receives the labels (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("components: ragged image"); DATAMUNGE_LENGTH_ERROR
 *          (shape or counter overflow, label exhaustion); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_connected_components(const int* const* rows, const size_t* row_sizes,
                                                                           size_t row_count, bool eight_connected,
                                                                           datamunge_algorithms_ConnectedComponents* out);

/** @brief Labels with work counts and a cell limit.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param eight_connected Use 8-connectivity.
 *  @param options Limits (max_events is ignored).
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As datamunge_algorithms_connected_components(), plus DATAMUNGE_LENGTH_ERROR ("components:
 *          complete cell cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_connected_components_analyze(
    const int* const* rows, const size_t* row_sizes, size_t row_count, bool eight_connected,
    datamunge_algorithms_ComponentLabelOptions options, datamunge_algorithms_ComponentLabelAnalysis* out);

/** @brief Labels with work counts and first-pass records.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param eight_connected Use 8-connectivity.
 *  @param options Limits.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_connected_components_analyze(), plus DATAMUNGE_LENGTH_ERROR
 *          ("components: actual event cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_connected_components_trace(
    const int* const* rows, const size_t* row_sizes, size_t row_count, bool eight_connected,
    datamunge_algorithms_ComponentLabelOptions options, datamunge_algorithms_ComponentLabelTrace* out);

/** @brief Area, bounding box, centroid and 4-perimeter of each dense label 1..count.
 *  @param rows Label row pointers.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param count Number of labels.
 *  @param out Receives count records (library-allocated, release with datamunge_free()).
 *  @param out_count Receives count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("components: ragged image", "components: negative
 *          count", "components: label outside 0..count", "components: more IDs than foreground",
 *          "components: missing dense ID"); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_connected_component_stats(
    const int* const* rows, const size_t* row_sizes, size_t row_count, int count,
    datamunge_algorithms_ConnectedComponentStats** out, size_t* out_count);

/** @brief A 12 x 12 image with four rectangular blobs.
 *  @param out Receives 144 values, row-major. */
DATAMUNGE_C_API void datamunge_algorithms_component_blobs_example(int* out);

/** @brief Checkerboard image with ones where row and column parity agree.
 *  @param rows Positive row count.
 *  @param cols Positive column count.
 *  @param max_cells Limit on rows * cols, 0 for none.
 *  @param out Receives rows * cols values (library-allocated, release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("checkerboard: dimensions must be positive");
 *          DATAMUNGE_LENGTH_ERROR ("checkerboard: shape overflow", "checkerboard: complete cell cap");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_component_checkerboard(size_t rows, size_t cols, size_t max_cells,
                                                                             int** out);

/** @brief Releases labels and zeroes them (NULL is ignored).
 *  @param components The labels. */
DATAMUNGE_C_API void datamunge_algorithms_ConnectedComponents_free(datamunge_algorithms_ConnectedComponents* components);

/** @brief Releases an analysis and zeroes it (NULL is ignored).
 *  @param analysis The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_ComponentLabelAnalysis_free(datamunge_algorithms_ComponentLabelAnalysis* analysis);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ComponentLabelTrace_free(datamunge_algorithms_ComponentLabelTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CONNECTED_COMPONENTS_H */
