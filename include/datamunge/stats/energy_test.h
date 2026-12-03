/** @file energy_test.h
 *  @brief Two-sample energy-distance tests calibrated by pooled-label permutations: a
 *         Monte Carlo version over a caller's random source and an exact enumeration.
 *
 *  Samples are row-major observation-by-feature matrices. The statistic is
 *  2 E|X-Y| - E|X-X'| - E|Y-Y'| scaled by n m / (n + m), computed from cached Euclidean
 *  distances; candidate assignments within 64 long-double epsilons of the observed
 *  statistic count as ties in the upper tail.
 *
 *  C++: datamunge/stats/energy_test.hpp wraps this API.
 *
 *  Reference: G. J. Szekely and M. L. Rizzo (2004), Testing for equal distributions in high
 *  dimension, InterStat 5.
 */
#ifndef DATAMUNGE_STATS_ENERGY_TEST_H
#define DATAMUNGE_STATS_ENERGY_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Monte Carlo energy test with @p draws pooled-label shuffles.
 *  @param first First sample.  @param first_rows Its rows.  @param first_cols Its features.
 *  @param first_size Its storage length (must be rows * cols).
 *  @param second Second sample.  @param second_rows Its rows.  @param second_cols Its features.
 *  @param second_size Its storage length.
 *  @param draws Shuffles (positive).  @param rng Source (one uniform_u64 per selected position).
 *  @param out Receives the result (statistic, estimate1 = unscaled distance, parameter1 = draws,
 *         parameter2 = tail count, p_value = (1 + tail)/(1 + draws), alternative greater, method).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY;
 *          the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_energy_distance_test(
    const double* first, size_t first_rows, size_t first_cols, size_t first_size, const double* second,
    size_t second_rows, size_t second_cols, size_t second_size, size_t draws, datamunge_random_Source* rng,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Exact energy test over every assignment of the smaller group size.
 *  @param first First sample.  @param first_rows Its rows.  @param first_cols Its features.
 *  @param first_size Its storage length.
 *  @param second Second sample.  @param second_rows Its rows.  @param second_cols Its features.
 *  @param second_size Its storage length.
 *  @param max_assignments Positive cap on the assignment count (C++ default 100000).
 *  @param out Receives the result (parameter1 = assignments, p_value = tail / assignments).
 *  @return As datamunge_stats_energy_distance_test(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_energy_distance_test_exact(
    const double* first, size_t first_rows, size_t first_cols, size_t first_size, const double* second,
    size_t second_rows, size_t second_cols, size_t second_size, size_t max_assignments,
    datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ENERGY_TEST_H */
