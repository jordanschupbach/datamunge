/** @file sudoku.h
 *  @brief Sudoku domains, peer arcs, AC-3, exact solving, and board scenes. */
#ifndef DATAMUNGE_ALGORITHMS_SUDOKU_H
#define DATAMUNGE_ALGORITHMS_SUDOKU_H

#include <datamunge/algorithms/arc_consistency.h>
#include <datamunge/algorithms/exact_cover.h>

DATAMUNGE_C_BEGIN

/** @brief Form sorted domains for an 81-character puzzle.
 *  @param puzzle Row-major digits, with '.' or '0' for blank cells.
 *  @param values Caller buffer for up to 729 concatenated candidates.
 *  @param offsets Caller buffer for 82 offsets into values, including the end offset.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_sudoku_domains(datamunge_text puzzle, int values[729], size_t offsets[82]);

/** @brief Find the 20 peers of one cell in ascending cell order.
 *  @param cell Cell index in [0, 81).
 *  @param out Caller buffer of 20 peer indices.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sudoku_peers(int cell, int out[20]);

/** @brief Write every directed peer arc in increasing source, then target order.
 *  @param out Caller buffer of 1620 arcs. */
DATAMUNGE_C_API void datamunge_algorithms_sudoku_arcs(datamunge_algorithms_Ac3Arc out[1620]);

/** @brief Check whether two candidate digits satisfy the Sudoku peer constraint.
 *  @param a Candidate of the first cell.
 *  @param b Candidate of the second cell.
 *  @return True when the values differ. */
DATAMUNGE_C_API bool datamunge_algorithms_sudoku_compatible(int a, int b);

/** @brief Run the AC-3 kernel on all Sudoku peer arcs.
 *  @param puzzle Row-major givens and blanks.
 *  @param out Receives an owned AC-3 result, released with datamunge_algorithms_Ac3Result_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_sudoku_propagate(datamunge_text puzzle, datamunge_algorithms_Ac3Result* out);

/** @brief Render singleton domains as characters and other cells as dots.
 *  @param domains Borrowed domain rows.
 *  @param count Must be 81.
 *  @param out Caller buffer of 82 characters including the final NUL.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sudoku_to_string(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    char                                      out[82]);

/** @brief Count candidates and singleton domains without inspecting candidate values.
 *  @param domains Borrowed domain rows.
 *  @param count Number of rows.
 *  @param candidates Optional destination for the total candidate count.
 *  @param solved Optional destination for the singleton count.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sudoku_domain_counts(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    long long*                                candidates,
    int*                                      solved);

/** @brief Check a candidate grid against every given, row, column, and box.
 *  @param puzzle Row-major givens and blanks.
 *  @param grid Candidate solution, which must consist of 81 digits.
 *  @param out Receives whether the grid is a solution.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for a malformed puzzle. */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_sudoku_is_solution(datamunge_text puzzle, datamunge_text grid, bool* out);

/** @brief Find a first solution through the native exact-cover kernel.
 *  @param puzzle Row-major givens and blanks.
 *  @param solved Receives whether a solution exists.
 *  @param out Caller buffer of 82 bytes; written only for a solution and NUL-terminated.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status
datamunge_algorithms_sudoku_solve(datamunge_text puzzle, bool* solved, char out[82]);

/** @brief Write the board, highlighting, and pencil marks to a scene.
 *  @param domains Borrowed domain rows.
 *  @param count Must be 81.
 *  @param puzzle Givens, or empty to treat every value as editable.
 *  @param highlight Borrowed cell indices to tint, first most strongly.
 *  @param highlight_count Number of highlights.
 *  @param pixels Requested width in pixels.
 *  @param plot Empty scene builder. Builder failure may leave layers already added.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sudoku_board(
    const datamunge_algorithms_ExactCoverRow* domains,
    size_t                                    count,
    datamunge_text                            puzzle,
    const int*                                highlight,
    size_t                                    highlight_count,
    int                                       pixels,
    datamunge_plot_PlotBuilder*               plot);

DATAMUNGE_C_END
#endif
