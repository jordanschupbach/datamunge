/** @file stooge_sort.c
 *  @brief Stooge sort kernels per element type (C port of stooge_sort.hpp). */
#include <datamunge/algorithms/stooge_sort.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_StoogeSortOptions datamunge_algorithms_StoogeSortOptions_default(void) {
  datamunge_algorithms_StoogeSortOptions o = {1000000, 20000000, 1000000};
  return o;
}

/* clang-format off */
#define STOOGE_DEFINE(T, S, FLOATING)                                                                    \
  typedef struct stooge_ctx_##S {                                                                       \
    T* v;                                                                                               \
    size_t n;                                                                                           \
    const datamunge_algorithms_StoogeSortOptions* o;                                                    \
    int capture;                                                                                        \
    size_t retained, step_cap;                                                                          \
    datamunge_algorithms_StoogeSortRun_##S* r;                                                          \
  } stooge_ctx_##S;                                                                                     \
  static datamunge_status stooge_visit_##S(stooge_ctx_##S* c, size_t first, size_t last, size_t depth) { \
    datamunge_algorithms_StoogeSortRun_##S* r = c->r;                                                   \
    size_t length;                                                                                      \
    bool swapped;                                                                                       \
    if (r->comparisons == SIZE_MAX || (c->o->max_comparisons && r->comparisons >= c->o->max_comparisons)) \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stooge: comparisons");                            \
    ++r->comparisons;                                                                                   \
    swapped = c->v[last] < c->v[first];                                                                 \
    if (swapped) {                                                                                      \
      T t = c->v[first];                                                                                \
      c->v[first] = c->v[last];                                                                         \
      c->v[last] = t;                                                                                   \
      ++r->swaps;                                                                                       \
    }                                                                                                   \
    length = last - first + 1;                                                                          \
    if (length > 2) {                                                                                   \
      size_t third = length / 3;                                                                        \
      DATAMUNGE_TRY(stooge_visit_##S(c, first, last - third, depth + 1));                               \
      DATAMUNGE_TRY(stooge_visit_##S(c, first + third, last, depth + 1));                               \
      DATAMUNGE_TRY(stooge_visit_##S(c, first, last - third, depth + 1));                               \
    }                                                                                                   \
    if (c->capture) {                                                                                   \
      size_t n = c->n;                                                                                  \
      datamunge_algorithms_StoogeSortStep_##S s;                                                        \
      if (n == SIZE_MAX || c->retained > SIZE_MAX - n - 1)                                              \
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stooge: history capacity");                     \
      c->retained += n + 1;                                                                             \
      if (c->o->max_history_values && c->retained > c->o->max_history_values)                           \
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stooge: history");                              \
      if (r->step_count == c->step_cap) {                                                               \
        size_t cap = c->step_cap ? 2 * c->step_cap : 16;                                                \
        datamunge_algorithms_StoogeSortStep_##S* steps;                                                 \
        T* keys;                                                                                        \
        steps = (datamunge_algorithms_StoogeSortStep_##S*)datamunge_realloc(r->steps, cap * sizeof *steps); \
        if (!steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "stooge: out of memory");               \
        r->steps = steps;                                                                               \
        keys = (T*)datamunge_realloc(r->after_storage, cap * n * sizeof(T));                            \
        if (!keys) return datamunge_error(DATAMUNGE_NO_MEMORY, "stooge: out of memory");                \
        r->after_storage = keys;                                                                        \
        c->step_cap = cap;                                                                              \
      }                                                                                                 \
      s.first = first;                                                                                  \
      s.last = last;                                                                                    \
      s.depth = depth;                                                                                  \
      s.swapped = swapped;                                                                              \
      s.after = NULL;                                                                                   \
      memcpy(r->after_storage + r->step_count * n, c->v, n * sizeof(T));                                \
      r->steps[r->step_count++] = s;                                                                    \
    }                                                                                                   \
    return DATAMUNGE_OK;                                                                                \
  }                                                                                                     \
  void datamunge_algorithms_StoogeSortRun_##S##_free(datamunge_algorithms_StoogeSortRun_##S* run) {     \
    if (!run) return;                                                                                   \
    datamunge_free(run->steps);                                                                         \
    datamunge_free(run->after_storage);                                                                 \
    memset(run, 0, sizeof *run);                                                                        \
  }                                                                                                     \
  datamunge_status datamunge_algorithms_stooge_sort_run_##S(                                            \
      T* values, size_t n, const datamunge_algorithms_StoogeSortOptions* options, int capture,          \
      datamunge_algorithms_StoogeSortRun_##S* out) {                                                    \
    datamunge_algorithms_StoogeSortOptions o =                                                          \
        options ? *options : datamunge_algorithms_StoogeSortOptions_default();                          \
    datamunge_algorithms_StoogeSortRun_##S r;                                                           \
    stooge_ctx_##S c;                                                                                   \
    datamunge_status st = DATAMUNGE_OK;                                                                 \
    size_t i;                                                                                           \
    memset(&r, 0, sizeof r);                                                                            \
    if (out) memset(out, 0, sizeof *out);                                                               \
    if (o.max_keys && n > o.max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "stooge: keys");   \
    if (FLOATING)                                                                                       \
      for (i = 0; i < n; ++i)                                                                           \
        if (!isfinite((double)values[i]))                                                               \
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stooge: finite floating keys");           \
    c.v = values;                                                                                       \
    c.n = n;                                                                                            \
    c.o = &o;                                                                                           \
    c.capture = capture && out;                                                                         \
    c.retained = 0;                                                                                     \
    c.step_cap = 0;                                                                                     \
    c.r = &r;                                                                                           \
    if (n > 1) st = stooge_visit_##S(&c, 0, n - 1, 0);                                                  \
    if (st != DATAMUNGE_OK) {                                                                           \
      datamunge_algorithms_StoogeSortRun_##S##_free(&r);                                                \
      return st;                                                                                        \
    }                                                                                                   \
    for (i = 0; i < r.step_count; ++i) r.steps[i].after = r.after_storage + i * n;                      \
    if (out) *out = r;                                                                                  \
    else datamunge_algorithms_StoogeSortRun_##S##_free(&r);                                             \
    return DATAMUNGE_OK;                                                                                \
  }
/* clang-format on */

STOOGE_DEFINE(int, i32, 0)
STOOGE_DEFINE(int64_t, i64, 0)
STOOGE_DEFINE(unsigned, u32, 0)
STOOGE_DEFINE(uint64_t, u64, 0)
STOOGE_DEFINE(float, f32, 1)
STOOGE_DEFINE(double, f64, 1)
