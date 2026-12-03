/** @file edf_tests.h
 *  @brief Anderson-Darling and Cramer-von Mises goodness-of-fit and k-sample tests calibrated by
 *         simulation or exact enumeration of pooled labels.
 *
 *  C++: datamunge/stats/edf_tests.hpp wraps this API (std::function CDFs through a trampoline, a
 *  RandomGenerator lent as a datamunge_random_Source). Results fill an initialized
 *  datamunge_stats_HypothesisTestResult (replaced on success, untouched on failure): statistic,
 *  p_value, parameter1 = reference draws or assignments, parameter2 = extreme count, alternative
 *  Greater.
 */
#ifndef DATAMUNGE_STATS_EDF_TESTS_H
#define DATAMUNGE_STATS_EDF_TESTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Anderson-Darling test of a specified continuous CDF, simulated from sorted uniforms.
 *  @param x Finite sample.  @param n Its length.  @param cdf Reference CDF (values must be
 *         nondecreasing in [0, 1] in sorted order; an error status is returned unchanged).
 *  @param context Passed to @p cdf.  @param draws Positive number of simulated samples.
 *  @param rng Source of uniform draws.  @param out Result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: draw count must be positive",
 *          "EDF test: a CDF is required", "EDF test: CDF must be nondecreasing with probabilities in [0,1]",
 *          the shared sample check), a callback status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_anderson_darling_test(const double* x, size_t n,
                                                                       datamunge_random_CdfFn cdf, void* context,
                                                                       size_t draws, datamunge_random_Source* rng,
                                                                       datamunge_stats_HypothesisTestResult* out);

/** @brief Anderson-Darling test of normality with estimated mean and SD (estimate1/estimate2),
 *         simulated from standard normal samples.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: draw count must be positive",
 *          "Anderson–Darling normality test: sample must vary", the shared sample check with minimum 3),
 *          a source status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_anderson_darling_normal_test(const double* x, size_t n, size_t draws,
                                                                              datamunge_random_Source* rng,
                                                                              datamunge_stats_HypothesisTestResult* out);

/** @brief Midrank k-sample Anderson-Darling test calibrated by random pooled-label assignments.
 *  @param groups @p k pointers to the samples.  @param sizes Their sizes.  @param k Group count (at least 2).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: draw count must be positive",
 *          "k-sample Anderson–Darling: need at least two groups", the shared sample check),
 *          DATAMUNGE_LENGTH_ERROR ("k-sample Anderson–Darling: pooled sample is too large"), a source
 *          status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_anderson_darling_k_sample_test(
    const double* const* groups, const size_t* sizes, size_t k, size_t draws, datamunge_random_Source* rng,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Midrank k-sample Anderson-Darling test over every distinct pooled-label assignment.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: exact assignment cap must be positive",
 *          the group checks), DATAMUNGE_LENGTH_ERROR ("pooled permutation: exact assignment cap exceeded",
 *          pooled size) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_anderson_darling_k_sample_test_exact(
    const double* const* groups, const size_t* sizes, size_t k, size_t max_assignments,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Cramer-von Mises test of a specified continuous CDF (as datamunge_stats_anderson_darling_test()). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cramer_von_mises_test(const double* x, size_t n,
                                                                       datamunge_random_CdfFn cdf, void* context,
                                                                       size_t draws, datamunge_random_Source* rng,
                                                                       datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample Cramer-von Mises test calibrated by random pooled-label assignments.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: draw count must be positive", the shared
 *          sample check), DATAMUNGE_LENGTH_ERROR ("Cramér–von Mises test: pooled sample is too large"), a
 *          source status or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cramer_von_mises_test_two_sample(
    const double* first, size_t n_first, const double* second, size_t n_second, size_t draws,
    datamunge_random_Source* rng, datamunge_stats_HypothesisTestResult* out);

/** @brief Two-sample Cramer-von Mises test over every assignment of the smaller sample size.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EDF test: exact assignment cap must be positive",
 *          the shared sample check), DATAMUNGE_LENGTH_ERROR (cap exceeded, pooled size) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cramer_von_mises_test_two_sample_exact(
    const double* first, size_t n_first, const double* second, size_t n_second, size_t max_assignments,
    datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EDF_TESTS_H */
