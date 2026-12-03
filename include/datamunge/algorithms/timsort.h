/** @file timsort.h
 *  @brief Timsort: detect natural runs (reversing strictly descending ones), extend short runs to
 *         minrun by binary insertion, and keep a run stack whose lengths satisfy the (repaired)
 *         merge-collapse invariants, merging adjacent runs stably. Counts comparisons, writes and
 *         buffer copies, optionally records every event with the full key array, and profiles
 *         the raw natural runs of an input.
 *
 *  One kernel per element type: _i32 (int), _i64 (int64_t), _u32 (unsigned), _u64 (uint64_t),
 *  _f32 (float), _f64 (double). Floating keys must be finite.
 *
 *  C++: datamunge/algorithms/timsort.hpp wraps this API (datamunge::algorithms::timsort_run,
 *  timsort_trace, timsort, timsort_input_profile, timsort_example_arrays); other key types keep a
 *  generic C++ implementation.
 *
 *  Reference: T. Peters (2002), listsort.txt (CPython); de Gouw et al. (2015), OpenJDK's
 *  java.utils.Collection.sort() is broken, CAV 2015 (the repaired invariant).
 */
#ifndef DATAMUNGE_ALGORITHMS_TIMSORT_H
#define DATAMUNGE_ALGORITHMS_TIMSORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Key, work and history limits (zero disables a limit). */
typedef struct datamunge_algorithms_TimsortOptions {
  size_t max_keys;           /**< Keys (default 1000000); at most INT_MAX always. */
  size_t max_comparisons;    /**< Key comparisons (default 20000000). */
  size_t max_assignments;    /**< Insertion/merge writes (default 20000000). */
  size_t max_history_values; /**< Per event 1 + n + stack length (default 1000000). */
} datamunge_algorithms_TimsortOptions;

/** @brief Raw natural runs of an input. Release with datamunge_algorithms_TimsortInputProfile_free(). */
typedef struct datamunge_algorithms_TimsortInputProfile {
  size_t* lengths;    /**< Maximal run lengths, left to right. */
  bool* descending;   /**< Strictly descending flag per run. */
  size_t run_count;   /**< Number of runs. */
  size_t comparisons; /**< Profile comparisons. */
} datamunge_algorithms_TimsortInputProfile;

/** @brief Returns the default options. */
DATAMUNGE_C_API datamunge_algorithms_TimsortOptions datamunge_algorithms_TimsortOptions_default(void);

/** @brief Releases a profile and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_algorithms_TimsortInputProfile_free(datamunge_algorithms_TimsortInputProfile* p);

/* clang-format off */
/** @brief Declares the step/run types and kernels for element type @p T with suffix @p S. */
#define DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(T, S)                                                       \
  /** @brief One event; its arrays share one allocation owned by the run. */                           \
  typedef struct datamunge_algorithms_TimsortStep_##S {                                                 \
    const char* action;     /**< Static "natural", "extend", "push" or "merge". */                      \
    size_t base;            /**< Left run start. */                                                     \
    size_t left_length;     /**< Natural/extended/left-merge run length. */                             \
    size_t right_length;    /**< Right-merge run length (0 otherwise). */                               \
    size_t* stack_lengths;  /**< Run-stack lengths after the event. */                                  \
    size_t stack_count;     /**< Number of stacked runs. */                                             \
    T* after;               /**< All n keys after the event. */                                         \
  } datamunge_algorithms_TimsortStep_##S;                                                               \
  /** @brief Counters and optional history. Release with the matching _free(). */                      \
  typedef struct datamunge_algorithms_TimsortRun_##S {                                                  \
    size_t minrun;          /**< Minimum run length (n below 64; 0 for empty input). */                 \
    size_t natural_runs;    /**< Natural runs detected. */                                              \
    size_t reversed_swaps;  /**< Swaps reversing descending runs. */                                    \
    size_t comparisons;     /**< Key comparisons. */                                                    \
    size_t assignments;     /**< Insertion/merge writes. */                                             \
    size_t buffer_copies;   /**< Keys copied to the merge buffer. */                                    \
    size_t merges;          /**< Merges. */                                                             \
    datamunge_algorithms_TimsortStep_##S* steps; /**< Events (trace only). */                           \
    size_t step_count;      /**< Number of events. */                                                   \
  } datamunge_algorithms_TimsortRun_##S;                                                                \
  /** @brief Sorts @p values ascending in place (stable).                                               \
   *  @param values Keys; contents unspecified on failure.                                              \
   *  @param n Number of keys.                                                                          \
   *  @param options Limits (NULL means the defaults).                                                  \
   *  @param capture Nonzero to record every event.                                                     \
   *  @param out Receives the counters (zeroed on failure); release with _free().                       \
   *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Timsort keys/index capacity", "Timsort work",      \
   *          "Timsort scratch count", "Timsort history", "Timsort history capacity");                  \
   *          DATAMUNGE_INVALID_ARGUMENT ("Timsort finite keys"); DATAMUNGE_NO_MEMORY. */               \
  DATAMUNGE_C_API datamunge_status datamunge_algorithms_timsort_run_##S(                                \
      T* values, size_t n, const datamunge_algorithms_TimsortOptions* options, int capture,             \
      datamunge_algorithms_TimsortRun_##S* out);                                                        \
  /** @brief Releases a run's history and zeroes it (NULL is ignored). */                               \
  DATAMUNGE_C_API void datamunge_algorithms_TimsortRun_##S##_free(datamunge_algorithms_TimsortRun_##S* run); \
  /** @brief Profiles the raw natural runs (only max_keys and max_comparisons apply).                   \
   *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Timsort profile keys", "Timsort profile            \
   *          comparisons"); DATAMUNGE_INVALID_ARGUMENT ("Timsort profile finite keys");                \
   *          DATAMUNGE_NO_MEMORY. */                                                                   \
  DATAMUNGE_C_API datamunge_status datamunge_algorithms_timsort_input_profile_##S(                      \
      const T* values, size_t n, const datamunge_algorithms_TimsortOptions* options,                    \
      datamunge_algorithms_TimsortInputProfile* out);
/* clang-format on */

DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(int, i32)
DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(int64_t, i64)
DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(unsigned, u32)
DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(uint64_t, u64)
DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(float, f32)
DATAMUNGE_ALGORITHMS_TIMSORT_DECLARE(double, f64)

/** @brief Eleven 1000-key arrays 0..999 whose first 0, 100, ..., 1000 keys are shuffled
 *         (Fisher-Yates with the library's bounded sampler over one MT19937-64 seeded 9).
 *  @param out Receives 11 * 1000 keys, array-major (release with datamunge_free()).
 *  @param arrays Receives 11.
 *  @param size Receives 1000.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_timsort_example_arrays(int** out, size_t* arrays, size_t* size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_TIMSORT_H */
