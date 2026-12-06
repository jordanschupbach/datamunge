/** @file exact_cover.h
 *  @brief Deterministic Algorithm X, live mesh observations, and domino encodings. */
#ifndef DATAMUNGE_ALGORITHMS_EXACT_COVER_H
#define DATAMUNGE_ALGORITHMS_EXACT_COVER_H

#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed integer memberships of one input row, in caller order. */
typedef struct datamunge_algorithms_ExactCoverRow {
  const int* data;  /**< Original problem column IDs. */
  size_t     count; /**< Number of memberships. */
} datamunge_algorithms_ExactCoverRow;

/** @brief One actual mesh record with stable original IDs and index links. */
typedef struct datamunge_algorithms_ExactCoverNode {
  int left;   /**< Left neighbour ID. */
  int right;  /**< Right neighbour ID. */
  int up;     /**< Upward neighbour ID. */
  int down;   /**< Downward neighbour ID. */
  int column; /**< Header node ID, or -1 for root. */
  int row;    /**< Original row index, or -1 for headers/root. */
  int size;   /**< Current column size for headers, zero otherwise. */
} datamunge_algorithms_ExactCoverNode;

/** @brief Event kind and actual search/restoration boundary. */
typedef enum datamunge_algorithms_ExactCoverEvent {
  DATAMUNGE_EXACT_COVER_CHOOSE_COLUMN, /**< Selected the earliest minimum-size active column. */
  DATAMUNGE_EXACT_COVER_SELECT_ROW,    /**< Actual row selected, after covering its columns. */
  DATAMUNGE_EXACT_COVER_UNSELECT_ROW,  /**< Actual row restored, before uncovering its pivot. */
  DATAMUNGE_EXACT_COVER_DEAD_END,      /**< Chosen column had no compatible rows. */
  DATAMUNGE_EXACT_COVER_SOLUTION,      /**< No required columns remain. */
  DATAMUNGE_EXACT_COVER_FINISHED       /**< The actual mesh has been fully restored. */
} datamunge_algorithms_ExactCoverEvent;

/** @brief Actual search event with borrowed snapshot arrays valid during observation. */
typedef struct datamunge_algorithms_ExactCoverStep {
  datamunge_algorithms_ExactCoverEvent kind;   /**< Actual event kind. */
  size_t                               depth;  /**< Size of the current partial cover. */
  int                                  column; /**< Problem column ID, or -1. */
  int                                  row;    /**< Original row ID, or -1. */
  const int* column_sizes;                     /**< Active sizes; -1 when a column is covered. */
  size_t     columns;                          /**< Length of column_sizes. */
  const int* partial_rows;                     /**< Selected row IDs in order, depth entries. */
} datamunge_algorithms_ExactCoverStep;

/** @brief Actual checked search and restoration counters. */
typedef struct datamunge_algorithms_ExactCoverWork {
  size_t search_entries;      /**< Entered levels, including successful and dead-end entries. */
  size_t column_scans;        /**< Visits to active headers during pivot selection. */
  size_t row_attempts;        /**< Actual candidate selections. */
  size_t row_restorations;    /**< Actual restorations, including cleanup after success. */
  size_t dead_ends;           /**< Entries with a zero-size required column. */
  size_t covers;              /**< Cover calls. */
  size_t uncovers;            /**< Inverse uncover calls. */
  size_t header_link_writes;  /**< Actual horizontal header link writes. */
  size_t data_link_writes;    /**< Actual vertical data link writes. */
  size_t column_size_updates; /**< Actual active-size decrements and increments. */
  size_t maximum_depth;       /**< Largest actual partial cover. */
} datamunge_algorithms_ExactCoverWork;

/** @brief Owned first verdict and actual work from one search. */
typedef struct datamunge_algorithms_ExactCoverOutcome {
  bool                                solved; /**< All required columns were covered. */
  int*                                rows;   /**< Owned selected original rows in search order. */
  size_t                              row_count; /**< Number of selected rows. */
  datamunge_algorithms_ExactCoverWork work;      /**< Search and restoration counts. */
  size_t captured_entries; /**< Actual admitted trace entries when observing. */
} datamunge_algorithms_ExactCoverOutcome;

/** @brief Optional live callbacks and logical history quota. */
typedef struct datamunge_algorithms_ExactCoverObserver {
  void* user; /**< Passed to the callbacks. */
  datamunge_status (*mesh)(
      void*                                      user,
      const datamunge_algorithms_ExactCoverNode* nodes,
      size_t                                     count,
      bool                                       final);
  /**< Observe the built or fully restored mesh with a temporary view. */
  datamunge_status (*step)(void* user, const datamunge_algorithms_ExactCoverStep* step);
  /**< Observe an actual search event with a temporary view. */
  size_t max_entries; /**< Logical history limit, or zero for no limit. */
} datamunge_algorithms_ExactCoverObserver;

/** @brief Check sizes and count root, headers, and data nodes.
 *  @param num_columns Nonnegative number of required columns.
 *  @param row_count Number of original row records.
 *  @param nonzeros Total memberships across all rows.
 *  @param out Receives representable node count.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exact_cover_node_count(
    int     num_columns,
    size_t  row_count,
    size_t  nonzeros,
    size_t* out);

/** @brief Find the first deterministic cover and restore all active mesh links.
 *  @param columns Nonnegative required-column count.
 *  @param rows Borrowed memberships; each in-range column may appear once per row.
 *  @param count Number of original rows, including empty rows.
 *  @param observer Optional live observation and quota. Both meshes and original incidences are
 *                  admitted before the first callback; events are admitted as they occur.
 *  @param out Receives the owned result on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_exact_cover(
    int                                            columns,
    const datamunge_algorithms_ExactCoverRow*      rows,
    size_t                                         count,
    const datamunge_algorithms_ExactCoverObserver* observer,
    datamunge_algorithms_ExactCoverOutcome*        out);

/** @brief Release and clear the owned result.
 *  @param outcome Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_ExactCoverOutcome_free(
    datamunge_algorithms_ExactCoverOutcome* outcome);

/** @brief Owned rectangular board incidence problem with two entries per placement. */
typedef struct datamunge_algorithms_DominoCoverProblem {
  int                                 num_columns; /**< Board cell count. */
  size_t                              count;       /**< Number of candidate placements. */
  datamunge_algorithms_ExactCoverRow* placements;  /**< Ordered borrowed rows over cells. */
  int*                                cells;       /**< Owned storage for all membership entries. */
} datamunge_algorithms_DominoCoverProblem;

/** @brief Encode all horizontal and vertical adjacent placements in row-major order.
 *  @param height Nonnegative board height.
 *  @param width Nonnegative board width.
 *  @param out Receives the owned placement problem.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_domino_exact_cover(
    int                                      height,
    int                                      width,
    datamunge_algorithms_DominoCoverProblem* out);

/** @brief Release and clear the owned domino problem.
 *  @param problem Owned problem or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_DominoCoverProblem_free(
    datamunge_algorithms_DominoCoverProblem* problem);

/** @brief Validate and draw a reported solution using actual placement rows.
 *  @param height Nonnegative board height.
 *  @param width Nonnegative board width.
 *  @param num_columns Expected board cell count.
 *  @param placements Borrowed two-cell incidence rows.
 *  @param count Number of placements.
 *  @param solved Whether the selected rows claim to cover the board.
 *  @param selected Borrowed selected original placement IDs.
 *  @param selected_count Number of selected placements.
 *  @param unit_pixels Base pixel scale of the diagram.
 *  @param max_width Maximum diagram width.
 *  @param max_cells Optional board cell cap; zero disables it.
 *  @param out Receives an owned C diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_domino_tiling_diagram(
    int                                       height,
    int                                       width,
    int                                       num_columns,
    const datamunge_algorithms_ExactCoverRow* placements,
    size_t                                    count,
    bool                                      solved,
    const int*                                selected,
    size_t                                    selected_count,
    double                                    unit_pixels,
    double                                    max_width,
    size_t                                    max_cells,
    datamunge_plot_Diagram**                  out);

DATAMUNGE_C_END
#endif
