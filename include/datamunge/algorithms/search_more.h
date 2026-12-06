/** @file search_more.h
 *  @brief Four-neighbor corridor-jump A* (C++: datamunge/algorithms/jump_point_search.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_SEARCH_MORE_H
#define DATAMUNGE_ALGORITHMS_SEARCH_MORE_H

#include <datamunge/algorithms/d_star.h>

DATAMUNGE_C_BEGIN

/** @brief Validate the nonempty occupancy grid size before reading cells or allocating storage.
 *  @param rows Number of grid rows.
 *  @param cols Number of grid columns.
 *  @param count Receives the cell count on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty grid, or DATAMUNGE_LENGTH_ERROR
 *          if the dimensions or cell count exceed INT_MAX. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_jump_point_dimensions(size_t rows, size_t cols, size_t* count);

/** @brief Find an optimal unit-cost four-neighbor route by jumping along straight corridors.
 *
 *  Each ray stops at the goal, a perpendicular turn, or its last open cell.
 *  A* breaks ties by row-major cell id and keeps the earlier parent at equal cost.
 *  The route expands jumps to every unit step. All working data are local.
 *  @param blocked Borrowed contiguous row-major occupancy, rows*cols bytes (nonzero means blocked).
 *  @param rows Number of grid rows.
 *  @param cols Number of grid columns.
 *  @param start_row Starting row.
 *  @param start_col Starting column.
 *  @param goal_row Goal row.
 *  @param goal_col Goal column.
 *  @param out Receives an owned route on success, released with
 * datamunge_algorithms_DStarRoute_free(). Unreachable, blocked, or out-of-bounds terminals give an
 * empty successful result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty or missing grid,
 *          DATAMUNGE_LENGTH_ERROR for an unrepresentable size, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jump_point_search(
    const uint8_t*                   blocked,
    size_t                           rows,
    size_t                           cols,
    int                              start_row,
    int                              start_col,
    int                              goal_row,
    int                              goal_col,
    datamunge_algorithms_DStarRoute* out);

DATAMUNGE_C_END
#endif
