/** @file stooge_sort.h
 *  @brief Stooge sort (endpoint exchange, then recurse on the first two thirds, last two thirds,
 *         first two thirds) with comparison/swap counts and an optional postorder call history.
 *
 *  One kernel per element type: _i32 (int), _i64 (int64_t), _u32 (unsigned), _u64 (uint64_t),
 *  _f32 (float), _f64 (double). Floating keys must be finite.
 *
 *  C++: datamunge/algorithms/stooge_sort.hpp wraps this API (datamunge::algorithms::stooge_sort_run,
 *  stooge_sort_trace, stooge_sort); other key types keep a generic C++ implementation.
 *
 *  Reference: Cormen, Leiserson, Rivest and Stein, Introduction to Algorithms, problem 7-3.
 */
#ifndef DATAMUNGE_ALGORITHMS_STOOGE_SORT_H
#define DATAMUNGE_ALGORITHMS_STOOGE_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Key, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_StoogeSortOptions {
  size_t max_keys;           /**< Keys (default 1000000). */
  size_t max_comparisons;    /**< Endpoint comparisons, one per call (default 20000000). */
  size_t max_history_values; /**< Retained records plus copied keys when tracing (default 1000000). */
} datamunge_algorithms_StoogeSortOptions;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_StoogeSortOptions datamunge_algorithms_StoogeSortOptions_default(void);

/* clang-format off */
/** @brief Declares the step/run types and kernels for element type @p T with suffix @p S. */
#define DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(T, S)                                                   \
  /** @brief One completed call (postorder). */                                                         \
  typedef struct datamunge_algorithms_StoogeSortStep_##S {                                              \
    size_t first;   /**< Inclusive start. */                                                            \
    size_t last;    /**< Inclusive end. */                                                              \
    size_t depth;   /**< Recursion depth (root 0). */                                                   \
    bool swapped;   /**< Whether the endpoints were exchanged. */                                       \
    T* after;       /**< All keys after the call and its children (owned by the run). */                \
  } datamunge_algorithms_StoogeSortStep_##S;                                                            \
  /** @brief Counters and optional history. Release with the matching _free(). */                      \
  typedef struct datamunge_algorithms_StoogeSortRun_##S {                                               \
    size_t comparisons; /**< Endpoint comparisons. */                                                   \
    size_t swaps;       /**< Endpoint exchanges. */                                                     \
    datamunge_algorithms_StoogeSortStep_##S* steps; /**< Calls in postorder (trace only). */            \
    size_t step_count;  /**< Number of steps. */                                                        \
    T* after_storage;   /**< Storage behind steps[k].after. */                                          \
  } datamunge_algorithms_StoogeSortRun_##S;                                                             \
  /** @brief Sorts @p values ascending in place (unstable).                                             \
   *  @param values Keys; left partially sorted on failure.                                             \
   *  @param n Number of keys.                                                                          \
   *  @param options Limits (NULL means the defaults).                                                  \
   *  @param capture Nonzero to record every call.                                                      \
   *  @param out Receives the counters (may be NULL when capture is zero); release with _free().        \
   *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("stooge: keys", "stooge: comparisons",              \
   *          "stooge: history", "stooge: history capacity"); DATAMUNGE_INVALID_ARGUMENT                \
   *          ("stooge: finite floating keys"); DATAMUNGE_NO_MEMORY. */                                 \
  DATAMUNGE_C_API datamunge_status datamunge_algorithms_stooge_sort_run_##S(                            \
      T* values, size_t n, const datamunge_algorithms_StoogeSortOptions* options, int capture,          \
      datamunge_algorithms_StoogeSortRun_##S* out);                                                     \
  /** @brief Releases a run's history and zeroes it (NULL is ignored). */                               \
  DATAMUNGE_C_API void datamunge_algorithms_StoogeSortRun_##S##_free(datamunge_algorithms_StoogeSortRun_##S* run);
/* clang-format on */

DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(int, i32)
DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(int64_t, i64)
DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(unsigned, u32)
DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(uint64_t, u64)
DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(float, f32)
DATAMUNGE_ALGORITHMS_STOOGE_SORT_DECLARE(double, f64)

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_STOOGE_SORT_H */
