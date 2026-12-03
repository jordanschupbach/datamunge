/** @file berlekamp_massey.h
 *  @brief The Berlekamp-Massey algorithm over GF(2): the shortest LFSR generating a binary
 *         sequence (its linear complexity and connection polynomial).
 *
 *  C++: datamunge/algorithms/berlekamp_massey.hpp wraps this API.
 *
 *  Reference: Massey (1969), Shift-register synthesis and BCH decoding, IEEE Trans. Inf. Theory 15.
 */
#ifndef DATAMUNGE_ALGORITHMS_BERLEKAMP_MASSEY_H
#define DATAMUNGE_ALGORITHMS_BERLEKAMP_MASSEY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Shortest LFSR generating s (only the low bit of each value is used).
 *  @param s The sequence.
 *  @param n Its length (at most INT_MAX - 1).
 *  @param polynomial Receives the connection polynomial C[0..L] with C[0] = 1 (caller buffer of n + 1).
 *  @param length Receives L, the linear complexity.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("berlekamp_massey: sequence too long");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_berlekamp_massey(const int* s, size_t n, int* polynomial,
                                                                       int* length);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BERLEKAMP_MASSEY_H */
