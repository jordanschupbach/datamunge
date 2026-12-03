/** @file permutation_test.h
 *  @brief Monte Carlo two-sample permutation test with an optional statistic callback and a
 *         record of every sampled relabeling.
 *
 *  C++: datamunge/stats/permutation_test.hpp wraps this API
 *  (datamunge::stats::permutation_test_two_sample, permutation_test_trace).
 *
 *  Relabelings are Fisher-Yates shuffles of the pooled ids (for i = n..2, swap i-1 with a
 *  datamunge_random_uniform_u64() pick in [0, i-1]) over an MT19937-64 engine seeded with
 *  `options.seed`.
 */
#ifndef DATAMUNGE_STATS_PERMUTATION_TEST_H
#define DATAMUNGE_STATS_PERMUTATION_TEST_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief A two-sample statistic. Returns DATAMUNGE_OK and writes @p out, or a failure status.
 *  @param a First group.
 *  @param na First group size.
 *  @param b Second group.
 *  @param nb Second group size.
 *  @param user Caller data.
 *  @param out Receives the statistic. */
typedef datamunge_status (*datamunge_stats_TwoSampleStatistic)(const double* a, size_t na, const double* b, size_t nb,
                                                                void* user, double* out);

/** @brief Test settings. */
typedef struct datamunge_stats_PermutationTestOptions {
  size_t num_permutations;               /**< Positive number B of sampled relabelings (C++ default 5000). */
  datamunge_stats_Alternative alternative; /**< Greater, Less or absolute two-sided comparison. */
  uint64_t seed;                         /**< MT19937-64 seed (C++ default 42). */
} datamunge_stats_PermutationTestOptions;

/** @brief Test result. Release with datamunge_stats_PermutationTestResult_free(). */
typedef struct datamunge_stats_PermutationTestResult {
  double observed;           /**< Statistic on the original labeling. */
  double p_value;            /**< (1 + #extreme) / (B + 1). */
  double null_mean;          /**< Mean of the permutation distribution. */
  double null_sd;            /**< Sample standard deviation of the permutation distribution. */
  size_t num_permutations;   /**< B. */
  double* null_distribution; /**< The B permuted statistics. */
} datamunge_stats_PermutationTestResult;

/** @brief Result plus every draw. Release with datamunge_stats_PermutationTrace_free(). */
typedef struct datamunge_stats_PermutationTrace {
  datamunge_stats_PermutationTestResult result; /**< The result. */
  size_t draw_count;                            /**< Number of draws (B). */
  size_t group_size;                            /**< First-group size nx. */
  size_t* first_groups;                         /**< draw_count x group_size pooled ids, row-major. */
  double* statistics;                           /**< Statistic of each draw. */
  bool* extreme;                                /**< Whether each draw counted as extreme. */
} datamunge_stats_PermutationTrace;

/** @brief The C++ default options (5000 permutations, two-sided, seed 42).
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_PermutationTestOptions datamunge_stats_permutation_test_options_default(void);
/** @brief Releases @p r's array and zeroes it (NULL is allowed).  @param r The result. */
DATAMUNGE_C_API void datamunge_stats_PermutationTestResult_free(datamunge_stats_PermutationTestResult* r);
/** @brief Releases @p t's arrays and zeroes it (NULL is allowed).  @param t The trace. */
DATAMUNGE_C_API void datamunge_stats_PermutationTrace_free(datamunge_stats_PermutationTrace* t);

/** @brief Monte Carlo permutation test of two samples.
 *  @param x First sample (non-empty, finite).
 *  @param nx Its size.
 *  @param y Second sample (non-empty, finite).
 *  @param ny Its size.
 *  @param statistic Statistic callback, or NULL for mean(a) - mean(b).
 *  @param user Passed to @p statistic.
 *  @param options Settings.
 *  @param out Receives the result; release with datamunge_stats_PermutationTestResult_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("permutation_test_two_sample: both samples must
 *          be non-empty", "permutation_test_two_sample: num_permutations must be >= 1", "permutation
 *          alternative", "permutation finite samples required", "permutation nonfinite observed
 *          statistic", "permutation nonfinite sampled statistic"); DATAMUNGE_LENGTH_ERROR
 *          ("permutation count range"); DATAMUNGE_OVERFLOW ("permutation mean overflow",
 *          "permutation null SD overflow"); the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_permutation_test_two_sample(
    const double* x, size_t nx, const double* y, size_t ny, datamunge_stats_TwoSampleStatistic statistic, void* user,
    const datamunge_stats_PermutationTestOptions* options, datamunge_stats_PermutationTestResult* out);

/** @brief As datamunge_stats_permutation_test_two_sample(), recording every draw.
 *  @param x First sample.
 *  @param nx Its size.
 *  @param y Second sample.
 *  @param ny Its size.
 *  @param statistic Statistic callback, or NULL.
 *  @param user Passed to @p statistic.
 *  @param options Settings.
 *  @param max_entries Cap on B * (nx + 1) recorded entries (0 disables).
 *  @param out Receives the trace; release with datamunge_stats_PermutationTrace_free().
 *  @return As the plain call; DATAMUNGE_LENGTH_ERROR ("permutation history policy"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_permutation_test_trace(
    const double* x, size_t nx, const double* y, size_t ny, datamunge_stats_TwoSampleStatistic statistic, void* user,
    const datamunge_stats_PermutationTestOptions* options, size_t max_entries, datamunge_stats_PermutationTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PERMUTATION_TEST_H */
