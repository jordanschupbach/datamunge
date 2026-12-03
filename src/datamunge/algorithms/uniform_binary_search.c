/** @file uniform_binary_search.c
 *  @brief Schedule validation and fixed-stride probes, one kernel per key type. */
#include <datamunge/algorithms/uniform_binary_search.h>
#include <limits.h>
#include <math.h>
#include <string.h>

datamunge_status datamunge_algorithms_uniform_search_table(int n, int out[DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS],
                                                           size_t* count) {
  *count = 0;
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative search size");
  if (!n) return DATAMUNGE_OK;
  int s = 1;
  while (s <= n / 2) s *= 2;
  size_t k = 0;
  for (; s; s /= 2) out[k++] = s;
  *count = k;
  return DATAMUNGE_OK;
}

/** @brief Validates the length and schedule. */
static datamunge_status check_schedule(size_t n, const int* steps, size_t step_count) {
  if (n > INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "search length");
  int table[DATAMUNGE_ALGORITHMS_UNIFORM_SEARCH_MAX_STEPS];
  size_t count = 0;
  (void)datamunge_algorithms_uniform_search_table((int)n, table, &count);
  if (count != step_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search schedule");
  for (size_t i = 0; i < count; ++i)
    if (steps[i] != table[i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search schedule");
  return DATAMUNGE_OK;
}

#define DM_UBS_FINITE_CHECK_1(T)                                                     \
  if (!isfinite(key)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite key"); \
  for (size_t j = 0; j < n; ++j)                                                     \
    if (!isfinite(a[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite key");
#define DM_UBS_FINITE_CHECK_0(T)

#define DM_UBS_DEFINE(SUFFIX, T, FLOATING)                                                              \
  datamunge_status datamunge_algorithms_uniform_binary_search_work_##SUFFIX(                            \
      const T* a, size_t n, T key, const int* steps, size_t step_count,                                 \
      datamunge_algorithms_UniformSearchWork* out) {                                                    \
    memset(out, 0, sizeof *out);                                                                        \
    out->index = (size_t)-1;                                                                            \
    DATAMUNGE_TRY(check_schedule(n, steps, step_count));                                                \
    DM_UBS_FINITE_CHECK_##FLOATING(T)                                                                   \
    for (size_t j = 1; j < n; ++j)                                                                      \
      if (a[j] < a[j - 1]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unsorted search input"); \
    long long i = -1;                                                                                   \
    for (size_t s = 0; s < step_count; ++s) {                                                           \
      int step = steps[s];                                                                              \
      long long probe = i + step;                                                                       \
      int accepted = 0;                                                                                 \
      if (probe < (long long)n) {                                                                       \
        ++out->comparisons;                                                                             \
        accepted = a[probe] <= key;                                                                     \
      }                                                                                                 \
      datamunge_algorithms_UniformSearchStep* p = &out->probes[out->probe_count++];                     \
      p->step = step;                                                                                   \
      p->before = i;                                                                                    \
      p->probe = probe;                                                                                 \
      p->accepted = accepted;                                                                           \
      p->after = accepted ? probe : i;                                                                  \
      if (accepted) i = probe;                                                                          \
    }                                                                                                   \
    if (i >= 0) {                                                                                       \
      ++out->comparisons;                                                                               \
      if (a[i] == key) out->index = (size_t)i;                                                          \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                \
  }

DM_UBS_DEFINE(f64, double, 1)
DM_UBS_DEFINE(f32, float, 1)
DM_UBS_DEFINE(i64, int64_t, 0)
DM_UBS_DEFINE(i32, int32_t, 0)
