/** @file subset_sum.h
 *  @brief Exact subset sum by meet in the middle: enumerate and sort the right-half sums, then
 *         binary-search each left-half complement, with exact (wider than 64-bit) sums, work
 *         counters and an optional enumeration/probe history.
 *
 *  C++: datamunge/algorithms/subset_sum.hpp wraps this API (datamunge::algorithms::subset_sum_run,
 *  subset_sum_trace, subset_sum).
 *
 *  Reference: Horowitz and Sahni (1974), Computing Partitions with Applications to the Knapsack
 *  Problem, J. ACM 21(2).
 */
#ifndef DATAMUNGE_ALGORITHMS_SUBSET_SUM_H
#define DATAMUNGE_ALGORITHMS_SUBSET_SUM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Room for an exact signed decimal sum (at most 40 digits, sign and terminator). */
#define DATAMUNGE_ALGORITHMS_SUBSET_SUM_DIGITS 44

/** @brief Geometry and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_SubsetSumOptions {
  size_t max_half_subsets; /**< Larger-half subset count (default 2000000); at most 62 keys always. */
  size_t max_records;      /**< Right-enumeration plus left-probe records (default 1000000). */
} datamunge_algorithms_SubsetSumOptions;

/** @brief One right-half subset in enumeration order. */
typedef struct datamunge_algorithms_SubsetSumHalf {
  uint64_t mask;                                    /**< Right-half mask. */
  char sum[DATAMUNGE_ALGORITHMS_SUBSET_SUM_DIGITS]; /**< Exact signed decimal sum. */
} datamunge_algorithms_SubsetSumHalf;

/** @brief One left-half lookup. */
typedef struct datamunge_algorithms_SubsetSumProbe {
  uint64_t left_mask;                                    /**< Left-half mask. */
  char left_sum[DATAMUNGE_ALGORITHMS_SUBSET_SUM_DIGITS]; /**< Exact signed decimal left sum. */
  char needed[DATAMUNGE_ALGORITHMS_SUBSET_SUM_DIGITS];   /**< Exact target minus left sum. */
  bool matched;                                          /**< Whether the complement was found. */
  uint64_t right_mask;                                   /**< Matched right mask (0 when unmatched). */
} datamunge_algorithms_SubsetSumProbe;

/** @brief Result, counters and history. Release with datamunge_algorithms_SubsetSumRun_free(). */
typedef struct datamunge_algorithms_SubsetSumRun {
  bool found;                 /**< A subset (possibly empty) sums to the target. */
  size_t* indices;            /**< Increasing original indices of the witness. */
  size_t index_count;         /**< Number of indices. */
  size_t left_size;           /**< floor(n / 2). */
  size_t right_subsets;       /**< Right masks enumerated. */
  size_t left_probes;         /**< Left masks probed. */
  size_t bit_tests;           /**< Bit positions tested while summing. */
  size_t selected_additions;  /**< Key additions. */
  size_t sort_comparisons;    /**< Comparisons of the stable merge sort of right sums. */
  size_t lookup_comparisons;  /**< Lower-bound comparisons. */
  datamunge_algorithms_SubsetSumHalf* right;   /**< Right enumeration (trace only). */
  size_t right_count;         /**< Number of right records. */
  datamunge_algorithms_SubsetSumProbe* probes; /**< Left probes (trace only). */
  size_t probe_count;         /**< Number of probes. */
} datamunge_algorithms_SubsetSumRun;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_SubsetSumOptions datamunge_algorithms_SubsetSumOptions_default(void);

/** @brief Finds the first left mask (ascending) whose complement is a right-half sum; among equal
 *         right sums the smallest right mask is used (stable sort).
 *  @param nums Keys (at most 62).
 *  @param n Number of keys.
 *  @param target Target sum.
 *  @param options Limits (NULL means the defaults).
 *  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("subset intrinsic62 keys", "subset complete half geometry",
 *          "subset event capacity"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_subset_sum_run(const long long* nums, size_t n, long long target,
                                                                     const datamunge_algorithms_SubsetSumOptions* options,
                                                                     datamunge_algorithms_SubsetSumRun* out);

/** @brief As datamunge_algorithms_subset_sum_run(), also recording the enumeration and probes
 *         (additional DATAMUNGE_LENGTH_ERROR "subset history"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_subset_sum_trace(const long long* nums, size_t n, long long target,
                                                                       const datamunge_algorithms_SubsetSumOptions* options,
                                                                       datamunge_algorithms_SubsetSumRun* out);

/** @brief Releases a run and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_SubsetSumRun_free(datamunge_algorithms_SubsetSumRun* run);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SUBSET_SUM_H */
