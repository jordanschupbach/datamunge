/** @file flood_fill.h
 *  @brief Exact-value iterative (LIFO) grid flood fill with traversal evidence.
 *
 *  A grid is given as row pointers with per-row widths (all widths must match). The seed cell's
 *  value is the target; every 4- or 8-connected cell holding the target is painted with the
 *  replacement. Directions: 4-connected up, down, left, right; 8-connected row-major around
 *  the center.
 *
 *  C++: datamunge/algorithms/flood_fill.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_FLOOD_FILL_H
#define DATAMUNGE_ALGORITHMS_FLOOD_FILL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rows of datamunge_algorithms_flood_fill_example(). */
#define DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_ROWS 6
/** @brief Columns of datamunge_algorithms_flood_fill_example(). */
#define DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_COLS 8

/** @brief Why a fill did or did not traverse. */
typedef enum datamunge_algorithms_FloodFillStop {
  DATAMUNGE_ALGORITHMS_FLOOD_FILL_FILLED = 0,       /**< A valid seed with a distinct replacement. */
  DATAMUNGE_ALGORITHMS_FLOOD_FILL_EMPTY_GRID = 1,   /**< There are no cells. */
  DATAMUNGE_ALGORITHMS_FLOOD_FILL_SEED_OUTSIDE = 2, /**< The seed is outside the grid. */
  DATAMUNGE_ALGORITHMS_FLOOD_FILL_SAME_VALUE = 3    /**< The replacement equals the seed value. */
} datamunge_algorithms_FloodFillStop;

/** @brief One ordered neighbor slot (zero row and column when outside). */
typedef struct datamunge_algorithms_FloodFillNeighbor {
  size_t direction; /**< Slot in the direction order. */
  bool in_bounds;   /**< Whether row and col are a real cell. */
  size_t row;       /**< Neighbor row. */
  size_t col;       /**< Neighbor column. */
} datamunge_algorithms_FloodFillNeighbor;

/** @brief Ordered neighborhood (count is 4, 8, or 0 for an invalid center). */
typedef struct datamunge_algorithms_FloodFillNeighborhood {
  datamunge_algorithms_FloodFillNeighbor candidates[8]; /**< Slots; only count are meaningful. */
  size_t count;                                          /**< Number of slots. */
} datamunge_algorithms_FloodFillNeighborhood;

/** @brief Scalar measurements of one fill. */
typedef struct datamunge_algorithms_FloodFillWork {
  size_t rows;                             /**< Row count. */
  size_t cols;                             /**< Common width. */
  size_t cells;                            /**< rows * cols. */
  size_t seed_row;                         /**< Requested seed row. */
  size_t seed_col;                         /**< Requested seed column. */
  int target;                              /**< Seed value (zero without a valid seed). */
  bool has_target;                         /**< Whether target was read. */
  int new_value;                           /**< Replacement. */
  datamunge_algorithms_FloodFillStop stop; /**< Outcome. */
  size_t filled;                           /**< Popped and painted cells. */
  size_t discovered;                       /**< Seed plus accepted pushes. */
  size_t neighbor_slots;                   /**< Direction slots attempted. */
  size_t in_bounds_neighbors;              /**< In-bounds comparisons. */
  size_t accepted_neighbors;               /**< Accepted neighbors (excluding the seed). */
  size_t peak_stack;                       /**< Largest pending stack. */
} datamunge_algorithms_FloodFillWork;

/** @brief One pop and its range of probes. */
typedef struct datamunge_algorithms_FloodFillVisit {
  size_t row;              /**< Popped row. */
  size_t col;              /**< Popped column. */
  size_t stack_after_pop;  /**< Pending cells after the pop. */
  size_t stack_after_scan; /**< Pending cells after the scan. */
  size_t probe_begin;      /**< First probe index. */
  size_t probe_end;        /**< One past the last probe index. */
} datamunge_algorithms_FloodFillVisit;

/** @brief One direction attempt. */
typedef struct datamunge_algorithms_FloodFillProbe {
  datamunge_algorithms_FloodFillNeighbor location; /**< Slot and coordinates. */
  int value_before;                                /**< Cell value, zero outside. */
  bool accepted;                                   /**< Whether it was painted and pushed. */
} datamunge_algorithms_FloodFillProbe;

/** @brief Input, output and evidence of one fill. Release with datamunge_algorithms_FloodFillTrace_free(). */
typedef struct datamunge_algorithms_FloodFillTrace {
  int* input;                                 /**< Original grid, rows x cols row-major. */
  int* output;                                /**< Painted grid, rows x cols row-major. */
  datamunge_algorithms_FloodFillWork work;    /**< Measurements (rows and cols give the grid shape). */
  datamunge_algorithms_FloodFillVisit* visits; /**< Pops in order. */
  size_t visit_count;                         /**< Number of visits. */
  datamunge_algorithms_FloodFillProbe* probes; /**< Probes in visit order. */
  size_t probe_count;                         /**< Number of probes. */
} datamunge_algorithms_FloodFillTrace;

/** @brief Releases the arrays of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_FloodFillTrace_free(datamunge_algorithms_FloodFillTrace* trace);

/** @brief The ordered neighbor slots of (row, col) in a rows x cols grid. */
DATAMUNGE_C_API datamunge_algorithms_FloodFillNeighborhood datamunge_algorithms_flood_fill_neighborhood(
    size_t rows, size_t cols, size_t row, size_t col, bool eight_connected);

/** @brief Paints the seed component in place.
 *  @return DATAMUNGE_INVALID_ARGUMENT on ragged rows (before any change); DATAMUNGE_LENGTH_ERROR on cell
 *          overflow; DATAMUNGE_OVERFLOW on counter overflow; DATAMUNGE_NO_MEMORY (earlier paint remains). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flood_fill_work(int* const* grid, const size_t* widths,
                                                                      size_t rows, size_t seed_row, size_t seed_col,
                                                                      int new_value, bool eight_connected,
                                                                      datamunge_algorithms_FloodFillWork* out);

/** @brief Paints a copy and records every pop and probe (max_entries 0 disables the 2R + 7C or 11C bound).
 *  @return As datamunge_algorithms_flood_fill_work(), or DATAMUNGE_LENGTH_ERROR over the cap. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_flood_fill_trace(const int* const* grid, const size_t* widths,
                                                                       size_t rows, size_t seed_row, size_t seed_col,
                                                                       int new_value, bool eight_connected,
                                                                       size_t max_entries,
                                                                       datamunge_algorithms_FloodFillTrace* out);

/** @brief Writes the 6 x 8 binary report fixture into @p out (48 values, row-major). */
DATAMUNGE_C_API void datamunge_algorithms_flood_fill_example(int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_FLOOD_FILL_H */
