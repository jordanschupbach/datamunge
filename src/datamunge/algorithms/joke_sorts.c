/** @file joke_sorts.c
 *  @brief Bogosort and slowsort (datamunge/algorithms/joke_sorts.h). */
#include <datamunge/algorithms/joke_sorts.h>

uint64_t datamunge_algorithms_joke_rng_next(uint64_t* state) {
  uint64_t s = *state;
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  *state = s;
  return s;
}

#define DM_JOKE_SORTS(T, S)                                                                   \
  static int is_sorted_##S(const T* v, size_t n) {                                            \
    size_t i;                                                                                 \
    for (i = 1; i < n; ++i)                                                                   \
      if (v[i] < v[i - 1]) return 0;                                                          \
    return 1;                                                                                 \
  }                                                                                           \
  void datamunge_algorithms_bogosort_##S(T* v, size_t n, uint64_t seed, long max_shuffles) {  \
    uint64_t state = seed ? seed : 0x9E3779B97F4A7C15ULL;                                     \
    long tries = 0;                                                                           \
    while (!is_sorted_##S(v, n) && tries++ < max_shuffles) {                                  \
      size_t i;                                                                               \
      for (i = n; i > 1; --i) {                                                               \
        size_t j = (size_t)(datamunge_algorithms_joke_rng_next(&state) % i);                  \
        T t = v[i - 1];                                                                       \
        v[i - 1] = v[j];                                                                      \
        v[j] = t;                                                                             \
      }                                                                                       \
    }                                                                                         \
  }                                                                                           \
  static void slowsort_rec_##S(T* a, size_t i, size_t j) {                                    \
    size_t m;                                                                                 \
    if (i >= j) return;                                                                       \
    m = (i + j) / 2;                                                                          \
    slowsort_rec_##S(a, i, m);                                                                \
    slowsort_rec_##S(a, m + 1, j);                                                            \
    if (a[j] < a[m]) {                                                                        \
      T t = a[j];                                                                             \
      a[j] = a[m];                                                                            \
      a[m] = t;                                                                               \
    }                                                                                         \
    slowsort_rec_##S(a, i, j - 1);                                                            \
  }                                                                                           \
  void datamunge_algorithms_slowsort_##S(T* v, size_t n) {                                    \
    if (n > 1) slowsort_rec_##S(v, 0, n - 1);                                                 \
  }

DM_JOKE_SORTS(double, f64)
DM_JOKE_SORTS(int64_t, i64)
DM_JOKE_SORTS(int32_t, i32)
