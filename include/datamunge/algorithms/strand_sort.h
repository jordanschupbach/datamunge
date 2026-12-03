/** @file strand_sort.h
 *  @brief Strand sort: repeatedly extract a greedy nondecreasing strand and merge it stably
 *         into the result, with comparison counts, optional per-pass history and a workload.
 *
 *  One kernel per element type: _i32 (int), _i64 (int64_t), _u32 (unsigned), _u64 (uint64_t),
 *  _f32 (float), _f64 (double). Floating keys must be finite.
 *
 *  C++: datamunge/algorithms/strand_sort.hpp wraps this API (datamunge::algorithms::strand_sort_run,
 *  strand_sort_trace, strand_sort, strand_sort_example_arrays); other key types keep a generic C++
 *  implementation.
 */
#ifndef DATAMUNGE_ALGORITHMS_STRAND_SORT_H
#define DATAMUNGE_ALGORITHMS_STRAND_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Key, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_StrandSortOptions {
  size_t max_keys;           /**< Input keys (default 1000000). */
  size_t max_comparisons;    /**< Extraction plus merge comparisons (default 20000000). */
  size_t max_history_values; /**< Pass records plus copied keys when tracing (default 1000000). */
} datamunge_algorithms_StrandSortOptions;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_StrandSortOptions datamunge_algorithms_StrandSortOptions_default(void);

/* clang-format off */
/** @brief Declares the step/run types and kernel for element type @p T with suffix @p S. */
#define DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(T, S)                                                   \
  /** @brief One completed pass; the three arrays share one allocation owned by the run. */            \
  typedef struct datamunge_algorithms_StrandSortStep_##S {                                              \
    T* strand; size_t strand_size;       /**< Extracted nondecreasing subsequence. */                   \
    T* remaining; size_t remaining_size; /**< Unselected keys in input order. */                        \
    T* merged; size_t merged_size;       /**< Result after merging the strand. */                       \
  } datamunge_algorithms_StrandSortStep_##S;                                                            \
  /** @brief Counters and optional history. Release with the matching _free(). */                      \
  typedef struct datamunge_algorithms_StrandSortRun_##S {                                               \
    size_t strands;                /**< Passes. */                                                      \
    size_t extraction_comparisons; /**< Tests against the strand tail. */                               \
    size_t merge_comparisons;      /**< Tests while both merge inputs remain. */                        \
    datamunge_algorithms_StrandSortStep_##S* steps; /**< Passes in order (trace only). */              \
    size_t step_count;             /**< Number of steps. */                                             \
  } datamunge_algorithms_StrandSortRun_##S;                                                             \
  /** @brief Sorts @p values ascending in place (stable).                                               \
   *  @param values Keys; unchanged on failure.                                                         \
   *  @param n Number of keys.                                                                          \
   *  @param options Limits (NULL means the defaults).                                                  \
   *  @param capture Nonzero to record every pass.                                                      \
   *  @param out Receives the counters (may be NULL when capture is zero); release with _free().        \
   *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("strand: keys", "strand: comparisons",              \
   *          "strand: history", "strand: history capacity"); DATAMUNGE_INVALID_ARGUMENT                \
   *          ("strand: finite floating keys"); DATAMUNGE_NO_MEMORY. */                                 \
  DATAMUNGE_C_API datamunge_status datamunge_algorithms_strand_sort_run_##S(                            \
      T* values, size_t n, const datamunge_algorithms_StrandSortOptions* options, int capture,          \
      datamunge_algorithms_StrandSortRun_##S* out);                                                     \
  /** @brief Releases a run's history and zeroes it (NULL is ignored). */                               \
  DATAMUNGE_C_API void datamunge_algorithms_StrandSortRun_##S##_free(datamunge_algorithms_StrandSortRun_##S* run);
/* clang-format on */

DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(int, i32)
DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(int64_t, i64)
DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(unsigned, u32)
DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(uint64_t, u64)
DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(float, f32)
DATAMUNGE_ALGORITHMS_STRAND_SORT_DECLARE(double, f64)

/** @brief Eleven 400-key arrays 0..399 whose first 0, 40, ..., 400 keys are shuffled (Fisher-Yates
 *         with the library's bounded sampler over one MT19937-64 seeded 7).
 *  @param out Receives 11 * 400 keys, array-major (release with datamunge_free()).
 *  @param arrays Receives 11.
 *  @param size Receives 400.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_strand_sort_example_arrays(int** out, size_t* arrays,
                                                                                 size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STRAND_SORT_H */
