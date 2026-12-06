/** @file bead_sort.h
 *  @brief Bead sort, conjugate partitions, and tick-by-tick gravity (C++: sorting_hybrid.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_BEAD_SORT_H
#define DATAMUNGE_ALGORITHMS_BEAD_SORT_H

#include <stddef.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Transpose a partition whose nonnegative parts may be in any order.
 *  @param parts Input array of @p count values.
 *  @param count Number of input parts.
 *  @param columns Receives the allocated column heights, or NULL for an empty result.
 *                 Release with datamunge_free().
 *  @param width Receives the number of columns, equal to the largest input part or zero.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for an unrepresentable histogram,
 *          or DATAMUNGE_NO_MEMORY. Outputs receive the result on success. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_conjugate_partition(const unsigned* parts, size_t count,
                                                                        unsigned** columns, size_t* width);

/** @brief Sort an array of nonnegative integers in ascending order by transposing its partition twice.
 *  @param values Array to sort in place.
 *  @param count Number of values.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *          On failure the input is untouched. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bead_sort(unsigned* values, size_t count);

/** @brief Top-first row-major bead grids and movement counts for a completed fall. */
typedef struct datamunge_algorithms_BeadFall {
  unsigned char* before;    /**< Initial grid of rows times cols bytes. */
  unsigned char* after;     /**< Settled grid of the same shape. */
  size_t rows;              /**< Number of input values, even for an empty-width grid. */
  size_t cols;              /**< Largest input value, or zero. */
  int ticks;                /**< Number of ticks with movement. */
  long long bead_moves;     /**< Total number of single-cell moves. */
  long long* moves_per_tick; /**< One count per tick in time order. */
} datamunge_algorithms_BeadFall;

/** @brief Move each eligible bead down one cell per tick until the grid settles.
 *  @param values Initial number of beads in each row, filled from the left.
 *  @param count Number of rows.
 *  @param out Receives the owned result on success. Release with datamunge_algorithms_BeadFall_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for more than 100 million cells,
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bead_sort_gravity(const unsigned* values, size_t count,
                                                                      datamunge_algorithms_BeadFall* out);

/** @brief Free the grids and counts and reset the record.
 *  @param fall Result to release. NULL is accepted. */
DATAMUNGE_C_API void datamunge_algorithms_BeadFall_free(datamunge_algorithms_BeadFall* fall);

DATAMUNGE_C_END
#endif
