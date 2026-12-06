/** @file warnsdorff.h
 *  @brief Deterministic knight-tour attempts and grid diagnostics (C++: warnsdorff.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_WARNSDORFF_H
#define DATAMUNGE_ALGORITHMS_WARNSDORFF_H

#include <datamunge/dstruct/dataframe.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief A zero-based row and column on a knight board. */
typedef struct datamunge_algorithms_KnightCell {
  int row;    /**< Row coordinate. */
  int column; /**< Column coordinate. */
} datamunge_algorithms_KnightCell;

/** @brief Borrowed path and its board geometry. */
typedef struct datamunge_algorithms_KnightPath {
  int                                    rows;    /**< Positive board height. */
  int                                    columns; /**< Positive board width. */
  const datamunge_algorithms_KnightCell* cells;   /**< Coordinates in visit order. */
  size_t                                 count;   /**< Number of supplied coordinates. */
} datamunge_algorithms_KnightPath;

/** @brief Actual choice made after inspecting one path vertex. */
typedef struct datamunge_algorithms_WarnsdorffStep {
  size_t                          step;        /**< Zero-based index of the current path vertex. */
  datamunge_algorithms_KnightCell current;     /**< Current marked cell. */
  datamunge_algorithms_KnightCell selected;    /**< Chosen cell, or (-1,-1) at a dead end. */
  int                             legal_moves; /**< Number of unvisited legal candidates. */
  int                             minimum_degree; /**< Lowest onward degree, or -1 at a dead end. */
  int                             ties;           /**< Number of candidates with that minimum. */
} datamunge_algorithms_WarnsdorffStep;

/** @brief Actual work and completion metadata for one start. */
typedef struct datamunge_algorithms_WarnsdorffStats {
  datamunge_algorithms_KnightCell start;  /**< Initial coordinate. */
  bool                            colour; /**< Start checkerboard colour, true for odd parity. */
  size_t visited_cells;                   /**< Number of visited cells, including the start. */
  size_t candidate_probes;                /**< Eight probes per decision. */
  size_t degree_probes;                   /**< Eight probes per unvisited legal candidate. */
  bool   completed;                       /**< Every cell was visited. */
  bool   closed;                          /**< Completed path has a legal last-to-first move. */
} datamunge_algorithms_WarnsdorffStats;

/** @brief Owned legal path and actual work, including a partial path after a dead end. */
typedef struct datamunge_algorithms_WarnsdorffAttempt {
  datamunge_algorithms_KnightCell*     path;  /**< Owned coordinate array in visit order. */
  datamunge_algorithms_WarnsdorffStats stats; /**< Work and path length. */
} datamunge_algorithms_WarnsdorffAttempt;

/** @brief Receive an actual move or terminal dead end.
 *  @param user Caller context.
 *  @param step Actual decision, borrowed during this call.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_WarnsdorffObserver)(
    void*                                      user,
    const datamunge_algorithms_WarnsdorffStep* step);

/** @brief Run the minimum-degree heuristic with row/column tie breaking and no backtracking.
 *  @param rows Positive board height.
 *  @param columns Positive board width.
 *  @param start Zero-based starting coordinate.
 *  @param max_cells Positive board cell limit, checked before allocation.
 *  @param observe Optional decision callback.
 *  @param user Observer context.
 *  @param out Receives the owned path on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_warnsdorff_attempt(
    int                                     rows,
    int                                     columns,
    datamunge_algorithms_KnightCell         start,
    size_t                                  max_cells,
    datamunge_algorithms_WarnsdorffObserver observe,
    void*                                   user,
    datamunge_algorithms_WarnsdorffAttempt* out);

/** @brief Release the owned path and clear the record.
 *  @param attempt Owned result or NULL. */
DATAMUNGE_C_API void datamunge_algorithms_WarnsdorffAttempt_free(
    datamunge_algorithms_WarnsdorffAttempt* attempt);

/** @brief Observe one start's result in start-row-major order.
 *  @param user Caller context.
 *  @param stats Borrowed start result.
 *  @return DATAMUNGE_OK or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_WarnsdorffProfile)(
    void*                                       user,
    const datamunge_algorithms_WarnsdorffStats* stats);

/** @brief Run the same heuristic from all board cells, reusing its working storage.
 *  @param rows Positive board height.
 *  @param columns Positive board width.
 *  @param max_starts Positive limit on board cells.
 *  @param observe Callback receiving every result in row-major start order.
 *  @param user Observer context.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_warnsdorff_start_profile(
    int                                    rows,
    int                                    columns,
    size_t                                 max_starts,
    datamunge_algorithms_WarnsdorffProfile observe,
    void*                                  user);

/** @brief Return the row-major index of an in-bounds board cell.
 *  @param columns Board width.
 *  @param cell Valid coordinate on a board whose size fits in size_t.
 *  @return Zero-based index. */
DATAMUNGE_C_API size_t
datamunge_algorithms_knight_cell_index(int columns, datamunge_algorithms_KnightCell cell);

/** @brief Draw a checked complete or partial tour on a chequered board.
 *  @param path Borrowed legal path.
 *  @param annotate Whether to mark zero-based visit numbers.
 *  @param max_cells Positive board cell limit.
 *  @param plot Scene builder receiving the board, tour, and labels. A builder error may leave
 *              layers added before the failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR,
 *          DATAMUNGE_NO_MEMORY or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_knight_tour(
    datamunge_algorithms_KnightPath path,
    bool                            annotate,
    size_t                          max_cells,
    datamunge_plot_PlotBuilder*     plot);

/** @brief Validate a complete legal path and unique row-major schema.
 *  @param path Borrowed path covering the declared board.
 *  @param names Borrowed predictor names in row-major order.
 *  @param count Number of predictors.
 *  @param order Receives the owned permutation of count indices on success; free with
 * datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knight_grid_permutation(
    datamunge_algorithms_KnightPath path,
    const datamunge_text*           names,
    size_t                          count,
    size_t**                        order);

/** @brief Copy one finite non-null grid record in row-major order.
 *  @param columns Borrowed numeric grid columns.
 *  @param count Number of grid columns.
 *  @param image_row Requested row index.
 *  @param rows Total number of rows in the grid data.
 *  @param out Caller buffer of count values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knight_grid_read_row(
    const datamunge_dstruct_ColumnView* columns,
    size_t                              count,
    size_t                              image_row,
    size_t                              rows,
    double*                             out);

/** @brief Permute a grid into tour order.
 *  @param values Row-major values of length count.
 *  @param order Valid permutation of length count produced by knight_grid_permutation.
 *  @param count Grid size.
 *  @param out Disjoint caller buffer of count values. */
DATAMUNGE_C_API void datamunge_algorithms_knight_grid_tour_values(
    const double* values,
    const size_t* order,
    size_t        count,
    double*       out);

/** @brief Sums and adjacent-value variation in row-major and tour order. */
typedef struct datamunge_algorithms_KnightGridSummary {
  double sum;            /**< Row-major sum. */
  double tour_sum;       /**< Tour-order sum. */
  double difference;     /**< Tour sum minus row-major sum. */
  double variation;      /**< Row-major total variation. */
  double tour_variation; /**< Tour-order total variation. */
} datamunge_algorithms_KnightGridSummary;

/** @brief Compute actual sums and adjacent-value variations for both traversals without a closing
 * edge.
 *  @param values Borrowed finite row-major values.
 *  @param order Valid permutation of length count produced by knight_grid_permutation.
 *  @param count Grid size.
 *  @param out Receives finite diagnostics on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_knight_grid_summary(
    const double*                           values,
    const size_t*                           order,
    size_t                                  count,
    datamunge_algorithms_KnightGridSummary* out);

DATAMUNGE_C_END
#endif
