/** @file uniform_binary_search.h
 *  @brief Uniform binary search over a precomputed descending power-of-two stride schedule.
 *
 *  C++: datamunge/algorithms/uniform_binary_search.hpp wraps this API (other key types keep a
 *  generic C++ loop).
 *
 *  Reference: Knuth, The Art of Computer Programming, Vol. 3, Sec. 6.2.1 (uniform binary search).
 */
#ifndef DATAMUNGE_ALGORITHMS_UNIFORM_BINARY_SEARCH_H
#define DATAMUNGE_ALGORITHMS_UNIFORM_BINARY_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Maximum schedule length (strides 2^30 .. 1 for n up to INT_MAX). */
#define DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS 31

/** @brief One fixed-schedule probe. */
typedef struct datamunge_algorithms_UniformSearchStep {
  int step;           /**< Scheduled positive stride. */
  long long before;   /**< Running index before the probe (-1 initially). */
  long long probe;    /**< Candidate index, possibly beyond the input. */
  int accepted;       /**< Nonzero when in bounds and a[probe] <= key. */
  long long after;    /**< Running index after the probe. */
} datamunge_algorithms_UniformSearchStep;

/** @brief Search result with every probe. */
typedef struct datamunge_algorithms_UniformSearchWork {
  size_t index; /**< Rightmost equal index, or SIZE_MAX when absent. */
  datamunge_algorithms_UniformSearchStep probes[DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS]; /**< Probes in schedule order. */
  size_t probe_count; /**< Number of probes (schedule length). */
  size_t comparisons; /**< In-bounds <= tests plus the final equality test. */
} datamunge_algorithms_UniformSearchWork;

/** @brief Descending powers of two from the largest one <= n down to 1 (empty for n = 0).
 *  @param n Array length, nonnegative.
 *  @param out Buffer of DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS strides.
 *  @param count Receives the schedule length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative search size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_search_table(
    int n, int out[DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS], size_t* count);

/** @brief Searches a sorted array with the exact schedule of uniform_search_table(n).
 *
 *  Errors, in order: DATAMUNGE_LENGTH_ERROR ("search length", n > INT_MAX);
 *  DATAMUNGE_INVALID_ARGUMENT ("search schedule", "nonfinite key" for floating types,
 *  "unsorted search input").
 *  @param a Sorted keys (may be NULL when @p n is 0).  @param n Key count.  @param key Search key.
 *  @param steps Schedule.  @param step_count Schedule length.  @param out Receives the work.
 *  @return DATAMUNGE_OK or an error above. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_binary_search_work_f64(
    const double* a, size_t n, double key, const int* steps, size_t step_count,
    datamunge_algorithms_UniformSearchWork* out);
/** @copydoc datamunge_algorithms_uniform_binary_search_work_f64 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_binary_search_work_f32(
    const float* a, size_t n, float key, const int* steps, size_t step_count,
    datamunge_algorithms_UniformSearchWork* out);
/** @copydoc datamunge_algorithms_uniform_binary_search_work_f64 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_binary_search_work_i64(
    const int64_t* a, size_t n, int64_t key, const int* steps, size_t step_count,
    datamunge_algorithms_UniformSearchWork* out);
/** @copydoc datamunge_algorithms_uniform_binary_search_work_f64 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_uniform_binary_search_work_i32(
    const int32_t* a, size_t n, int32_t key, const int* steps, size_t step_count,
    datamunge_algorithms_UniformSearchWork* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UNIFORM_BINARY_SEARCH_H */
