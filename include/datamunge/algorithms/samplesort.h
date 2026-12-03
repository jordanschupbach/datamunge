/** @file samplesort.h
 *  @brief Deterministic bounded-depth samplesort (24-key samples, 7 splitters, 8 buckets) with
 *         counted comparisons and optional preorder histories.
 *
 *  Sorting is unstable among equal keys. Samples and depth fallbacks are sorted with a counted
 *  top-down merge sort. One function family per element type: suffixes i32 (int), i64 (int64_t),
 *  u32 (unsigned), u64 (uint64_t), f32 (float), f64 (double).
 *
 *  C++: datamunge/algorithms/samplesort.hpp dispatches to this API for those types.
 *
 *  Reference: Frazer and McKellar (1970), Samplesort: a sampling approach to minimal storage
 *  tree sorting.
 */
#ifndef DATAMUNGE_ALGORITHMS_SAMPLESORT_H
#define DATAMUNGE_ALGORITHMS_SAMPLESORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Key, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SampleSortOptions {
  size_t max_keys;          /**< Complete key count (default 1000000). */
  size_t max_comparisons;   /**< Comparator calls (default 20000000). */
  size_t max_trace_entries; /**< Copied keys, indices, bucket sizes and headers (default 1000000). */
  size_t depth_limit;       /**< Depth fallback threshold in [1, 256] (default 64). */
} datamunge_algorithms_SampleSortOptions;

/** @brief Stage of one recursion event (same values as C++ SampleSortStage). */
typedef enum datamunge_algorithms_SampleSortStage {
  DATAMUNGE_ALGORITHMS_SAMPLESORT_INSERTION = 0,             /**< At most sixteen keys. */
  DATAMUNGE_ALGORITHMS_SAMPLESORT_PARTITION = 1,             /**< Sampled split and concatenation. */
  DATAMUNGE_ALGORITHMS_SAMPLESORT_WHOLE_BUCKET_FALLBACK = 2, /**< One bucket held the whole parent range. */
  DATAMUNGE_ALGORITHMS_SAMPLESORT_DEPTH_FALLBACK = 3         /**< Depth policy reached: counted merge sort. */
} datamunge_algorithms_SampleSortStage;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SampleSortOptions datamunge_algorithms_SampleSortOptions_default(void) {
  datamunge_algorithms_SampleSortOptions o;
  o.max_keys = 1000000;
  o.max_comparisons = 20000000;
  o.max_trace_entries = 1000000;
  o.depth_limit = 64;
  return o;
}

/* clang-format off */
/** @brief Declares the step/run types and functions for one element type. */
#define DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(T, S)                                                   \
  /** @brief One preorder event; arrays are owned by the run. */                                       \
  typedef struct datamunge_algorithms_SampleSortStep_##S {                                             \
    size_t offset;                               /**< Array offset. */                                  \
    size_t depth;                                /**< Recursion depth. */                               \
    datamunge_algorithms_SampleSortStage stage;  /**< Performed stage. */                               \
    T* before; size_t before_size;               /**< Keys before the event. */                         \
    T* after; size_t after_size;                 /**< Keys after the event. */                          \
    T* sample; size_t sample_size;               /**< Sorted sample (partitions). */                    \
    T* splitters; size_t splitters_size;         /**< Seven splitters (partitions). */                  \
    size_t* sample_indices; size_t sample_indices_size; /**< Sample addresses (partitions). */          \
    size_t* bucket_sizes; size_t bucket_sizes_size;     /**< Eight bucket sizes (partitions). */        \
  } datamunge_algorithms_SampleSortStep_##S;                                                           \
  /** @brief Counters and optional history. Release with the matching _free(). */                      \
  typedef struct datamunge_algorithms_SampleSortRun_##S {                                              \
    size_t comparisons;           /**< All comparator calls. */                                        \
    size_t sample_comparisons;    /**< Calls sorting samples. */                                       \
    size_t splitter_comparisons;  /**< Calls classifying keys. */                                      \
    size_t leaf_comparisons;      /**< Calls in insertion sorts and fallbacks. */                      \
    size_t sample_reads;          /**< Sampled keys read. */                                           \
    size_t classification_writes; /**< Bucket writes plus concatenation writes. */                     \
    size_t partitions;            /**< Partition events. */                                            \
    size_t fallbacks;             /**< Merge-sort fallbacks. */                                        \
    size_t maximum_depth;         /**< Deepest event. */                                               \
    datamunge_algorithms_SampleSortStep_##S* steps; /**< Events (trace only), else NULL. */           \
    size_t steps_size;            /**< Number of events. */                                            \
  } datamunge_algorithms_SampleSortRun_##S;                                                            \
  /** @brief Sorts values in place (ascending) and reports the work.                                   \
   *  @param values Keys (finite for floating types); left partially sorted on failure.               \
   *  @param size Number of keys.                                                                       \
   *  @param options Policies.                                                                          \
   *  @param capture Nonzero to record every event.                                                     \
   *  @param out Receives counters (may be NULL when capture is zero); release with _free().           \
   *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (depth policy, nonfinite key);                  \
   *          DATAMUNGE_LENGTH_ERROR (input, comparison, trace or geometry policy); DATAMUNGE_NO_MEMORY. */ \
  DATAMUNGE_C_API datamunge_status datamunge_algorithms_samplesort_run_##S(                            \
      T* values, size_t size, datamunge_algorithms_SampleSortOptions options, int capture,              \
      datamunge_algorithms_SampleSortRun_##S* out);                                                     \
  /** @brief Releases a run's history (NULL is accepted). @param run The run. */                       \
  DATAMUNGE_C_API void datamunge_algorithms_SampleSortRun_##S##_free(datamunge_algorithms_SampleSortRun_##S* run);
/* clang-format on */

DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(int, i32)
DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(int64_t, i64)
DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(unsigned, u32)
DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(uint64_t, u64)
DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(float, f32)
DATAMUNGE_ALGORITHMS_SAMPLESORT_DECLARE(double, f64)

/** @brief Reproducible workload: n values std::mt19937_64(seed)() % 1000000.
 *  @param n Value count.
 *  @param seed MT19937-64 seed.
 *  @param max_keys Cap on n; zero disables it.
 *  @param out Caller buffer of n ints.
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR ("samplesort: workload capacity"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_samplesort_example_values(size_t n, uint64_t seed, size_t max_keys,
                                                                                int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SAMPLESORT_H */
