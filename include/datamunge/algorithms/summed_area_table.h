/** @file summed_area_table.h
 *  @brief Summed-area tables (integral images): a zero-bordered prefix-sum table built by
 *         S[r+1][c+1] = x[r][c] + S[r][c+1] + S[r+1][c] - S[r][c], with O(1) inclusive rectangle
 *         sums by inclusion-exclusion and an optional per-cell build record.
 *
 *  Grids are dense row-major arrays; the prefix table is (rows + 1) x (cols + 1), row-major.
 *
 *  C++: datamunge/algorithms/summed_area_table.hpp wraps this API (datamunge::algorithms::SummedAreaTable,
 *  summed_area_example_grid).
 *
 *  Reference: F. C. Crow (1984), Summed-Area Tables for Texture Mapping, SIGGRAPH '84.
 */
#ifndef DATAMUNGE_ALGORITHMS_SUMMED_AREA_TABLE_H
#define DATAMUNGE_ALGORITHMS_SUMMED_AREA_TABLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Build limits (zero disables a limit). */
typedef struct datamunge_algorithms_SummedAreaOptions {
  size_t max_cells;   /**< (rows + 1) * (cols + 1) (default 1000000). */
  size_t max_records; /**< Captured cells (default 1000000). */
  bool capture;       /**< Record every cell (default false). */
} datamunge_algorithms_SummedAreaOptions;

/** @brief One prefix cell computation. */
typedef struct datamunge_algorithms_SummedAreaStep {
  size_t row;      /**< Input row. */
  size_t col;      /**< Input column. */
  double input;    /**< Input value. */
  double above;    /**< Prefix above. */
  double left;     /**< Prefix to the left. */
  double diagonal; /**< Prefix above-left. */
  double value;    /**< ((input + above) + left) - diagonal. */
} datamunge_algorithms_SummedAreaStep;

/** @brief One rectangle query. */
typedef struct datamunge_algorithms_SummedAreaQuery {
  double bottom_right; /**< prefix(r1+1, c1+1). */
  double above;        /**< prefix(r0, c1+1). */
  double left;         /**< prefix(r1+1, c0). */
  double diagonal;     /**< prefix(r0, c0). */
  double value;        /**< ((bottom_right - above) - left) + diagonal. */
  size_t lookups;      /**< Always 4. */
} datamunge_algorithms_SummedAreaQuery;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SummedAreaOptions datamunge_algorithms_SummedAreaOptions_default(void);

/** @brief Builds the prefix table of a finite rows x cols grid.
 *  @param grid Row-major values (may be NULL when empty).
 *  @param rows Rows.
 *  @param cols Columns.
 *  @param options Limits (NULL means the defaults).
 *  @param prefix Receives (rows+1)*(cols+1) values (release with datamunge_free()).
 *  @param steps Receives the records when options->capture, else NULL (release with datamunge_free()).
 *  @param step_count Receives the number of records.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("summed-area finite grid"); DATAMUNGE_LENGTH_ERROR
 *          ("summed-area geometry", "summed-area cells", "summed-area history"); DATAMUNGE_OVERFLOW
 *          ("summed-area arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_summed_area_build(
    const double* grid, size_t rows, size_t cols, const datamunge_algorithms_SummedAreaOptions* options,
    double** prefix, datamunge_algorithms_SummedAreaStep** steps, size_t* step_count);

/** @brief Inclusive rectangle [r0, r1] x [c0, c1] from a prefix table of a rows x cols grid.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("summed-area inclusive rectangle");
 *          DATAMUNGE_OVERFLOW ("summed-area arithmetic"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_summed_area_query(const double* prefix, size_t rows, size_t cols,
                                                                        size_t r0, size_t c0, size_t r1, size_t c1,
                                                                        datamunge_algorithms_SummedAreaQuery* out);

/** @brief Rectangle mean: the query value divided by the cell count.
 *  @return As datamunge_algorithms_summed_area_query(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_summed_area_rect_mean(const double* prefix, size_t rows,
                                                                            size_t cols, size_t r0, size_t c0,
                                                                            size_t r1, size_t c1, double* out);

/** @brief The 6 x 6 grid with values 1..36 in row-major order.
 *  @param out Receives 36 values (caller buffer). */
DATAMUNGE_C_API void datamunge_algorithms_summed_area_example_grid(double out[36]);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUMMED_AREA_TABLE_H */
