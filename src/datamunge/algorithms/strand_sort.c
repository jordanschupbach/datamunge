/** @file strand_sort.c
 *  @brief Strand sort kernels per element type and the prefix-shuffle workload
 *         (C port of strand_sort.hpp / strand_sort.cpp). */
#include <datamunge/algorithms/strand_sort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_StrandSortOptions datamunge_algorithms_StrandSortOptions_default(void) {
  datamunge_algorithms_StrandSortOptions o = {1000000, 20000000, 1000000};
  return o;
}

static datamunge_status strand_count(const datamunge_algorithms_StrandSortOptions* o, size_t* work, size_t* counter) {
  if (*work == SIZE_MAX || (o->max_comparisons && *work >= o->max_comparisons))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "strand: comparisons");
  ++*work;
  ++*counter;
  return DATAMUNGE_OK;
}

static datamunge_status strand_keep(const datamunge_algorithms_StrandSortOptions* o, size_t* retained, size_t n) {
  if (n > SIZE_MAX - *retained) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "strand: history capacity");
  *retained += n;
  if (o->max_history_values && *retained > o->max_history_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "strand: history");
  return DATAMUNGE_OK;
}

/* clang-format off */
#define STRAND_DEFINE(T, S, FLOATING)                                                                    \
  void datamunge_algorithms_StrandSortRun_##S##_free(datamunge_algorithms_StrandSortRun_##S* run) {     \
    size_t k;                                                                                           \
    if (!run) return;                                                                                   \
    for (k = 0; k < run->step_count; ++k) datamunge_free(run->steps[k].strand);                         \
    datamunge_free(run->steps);                                                                         \
    memset(run, 0, sizeof *run);                                                                        \
  }                                                                                                     \
  datamunge_status datamunge_algorithms_strand_sort_run_##S(                                            \
      T* values, size_t n, const datamunge_algorithms_StrandSortOptions* options, int capture,          \
      datamunge_algorithms_StrandSortRun_##S* out) {                                                    \
    datamunge_algorithms_StrandSortOptions o =                                                          \
        options ? *options : datamunge_algorithms_StrandSortOptions_default();                          \
    datamunge_algorithms_StrandSortRun_##S r;                                                           \
    datamunge_status st = DATAMUNGE_OK;                                                                 \
    size_t work = 0, retained = 0, step_cap = 0, i, j, input_size, result_size = 0;                     \
    T *buf = NULL, *input, *result, *strand, *remaining, *merged;                                       \
    memset(&r, 0, sizeof r);                                                                            \
    if (out) memset(out, 0, sizeof *out);                                                               \
    capture = capture && out;                                                                           \
    if (o.max_keys && n > o.max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "strand: keys");   \
    if (FLOATING)                                                                                       \
      for (i = 0; i < n; ++i)                                                                           \
        if (!isfinite((double)values[i]))                                                               \
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "strand: finite floating keys");           \
    if (!n) {                                                                                           \
      if (out) *out = r;                                                                                \
      return DATAMUNGE_OK;                                                                              \
    }                                                                                                   \
    buf = (T*)datamunge_alloc(5 * n * sizeof(T));                                                       \
    if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "strand: out of memory");                     \
    input = buf;                                                                                        \
    result = buf + n;                                                                                   \
    strand = buf + 2 * n;                                                                               \
    remaining = buf + 3 * n;                                                                            \
    merged = buf + 4 * n;                                                                               \
    memcpy(input, values, n * sizeof(T));                                                               \
    input_size = n;                                                                                     \
    while (input_size) {                                                                                \
      size_t strand_size = 1, remaining_size = 0, merged_size = 0;                                      \
      T* tmp;                                                                                           \
      strand[0] = input[0];                                                                             \
      for (i = 1; i < input_size; ++i) {                                                                \
        if ((st = strand_count(&o, &work, &r.extraction_comparisons)) != DATAMUNGE_OK) goto done;       \
        if (!(input[i] < strand[strand_size - 1])) strand[strand_size++] = input[i];                    \
        else remaining[remaining_size++] = input[i];                                                    \
      }                                                                                                 \
      i = 0;                                                                                            \
      j = 0;                                                                                            \
      while (i < result_size && j < strand_size) {                                                      \
        if ((st = strand_count(&o, &work, &r.merge_comparisons)) != DATAMUNGE_OK) goto done;            \
        if (strand[j] < result[i]) merged[merged_size++] = strand[j++];                                 \
        else merged[merged_size++] = result[i++];                                                       \
      }                                                                                                 \
      while (i < result_size) merged[merged_size++] = result[i++];                                      \
      while (j < strand_size) merged[merged_size++] = strand[j++];                                      \
      ++r.strands;                                                                                      \
      if (capture) {                                                                                    \
        datamunge_algorithms_StrandSortStep_##S s;                                                      \
        if ((st = strand_keep(&o, &retained, 1)) != DATAMUNGE_OK ||                                     \
            (st = strand_keep(&o, &retained, strand_size)) != DATAMUNGE_OK ||                           \
            (st = strand_keep(&o, &retained, remaining_size)) != DATAMUNGE_OK ||                        \
            (st = strand_keep(&o, &retained, merged_size)) != DATAMUNGE_OK)                             \
          goto done;                                                                                    \
        if (r.step_count == step_cap) {                                                                 \
          size_t cap = step_cap ? 2 * step_cap : 8;                                                     \
          datamunge_algorithms_StrandSortStep_##S* grown =                                              \
              (datamunge_algorithms_StrandSortStep_##S*)datamunge_realloc(r.steps, cap * sizeof *grown); \
          if (!grown) goto oom;                                                                         \
          r.steps = grown;                                                                              \
          step_cap = cap;                                                                               \
        }                                                                                               \
        s.strand = (T*)datamunge_alloc((strand_size + remaining_size + merged_size) * sizeof(T));       \
        if (!s.strand) goto oom;                                                                        \
        s.strand_size = strand_size;                                                                    \
        s.remaining = s.strand + strand_size;                                                           \
        s.remaining_size = remaining_size;                                                              \
        s.merged = s.remaining + remaining_size;                                                        \
        s.merged_size = merged_size;                                                                    \
        memcpy(s.strand, strand, strand_size * sizeof(T));                                              \
        if (remaining_size) memcpy(s.remaining, remaining, remaining_size * sizeof(T));                 \
        memcpy(s.merged, merged, merged_size * sizeof(T));                                              \
        r.steps[r.step_count++] = s;                                                                    \
      }                                                                                                 \
      tmp = result;                                                                                     \
      result = merged;                                                                                  \
      merged = tmp;                                                                                     \
      result_size = merged_size;                                                                        \
      tmp = input;                                                                                      \
      input = remaining;                                                                                \
      remaining = tmp;                                                                                  \
      input_size = remaining_size;                                                                      \
    }                                                                                                   \
    memcpy(values, result, n * sizeof(T));                                                              \
    goto done;                                                                                          \
  oom:                                                                                                  \
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "strand: out of memory");                                 \
  done:                                                                                                 \
    datamunge_free(buf);                                                                                \
    if (st != DATAMUNGE_OK) {                                                                           \
      datamunge_algorithms_StrandSortRun_##S##_free(&r);                                                \
      return st;                                                                                        \
    }                                                                                                   \
    if (out) *out = r;                                                                                  \
    else datamunge_algorithms_StrandSortRun_##S##_free(&r);                                             \
    return DATAMUNGE_OK;                                                                                \
  }
/* clang-format on */

STRAND_DEFINE(int, i32, 0)
STRAND_DEFINE(int64_t, i64, 0)
STRAND_DEFINE(unsigned, u32, 0)
STRAND_DEFINE(uint64_t, u64, 0)
STRAND_DEFINE(float, f32, 1)
STRAND_DEFINE(double, f64, 1)

datamunge_status datamunge_algorithms_strand_sort_example_arrays(int** out, size_t* arrays, size_t* size) {
  const size_t n = 400, count = 11;
  datamunge_random_MersenneTwister64* engine;
  datamunge_random_Source source;
  int* data;
  size_t a, i;
  *out = NULL;
  *arrays = 0;
  *size = 0;
  data = (int*)datamunge_alloc(n * count * sizeof(int));
  engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!data || !engine) {
    datamunge_free(data);
    datamunge_free(engine);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "strand: out of memory");
  }
  datamunge_random_MersenneTwister64_seed(engine, 7);
  source = datamunge_random_MersenneTwister64_source(engine);
  for (a = 0; a < count; ++a) {
    int* v = data + a * n;
    size_t prefix = 4 * 10 * a;
    for (i = 0; i < n; ++i) v[i] = (int)i;
    for (i = prefix; i > 1; --i) { /* Fisher-Yates over the prefix (replaces std::shuffle) */
      uint64_t pick = 0;
      int t;
      datamunge_random_uniform_u64(&source, 0, (uint64_t)(i - 1), &pick);
      t = v[i - 1];
      v[i - 1] = v[(size_t)pick];
      v[(size_t)pick] = t;
    }
  }
  datamunge_free(engine);
  *out = data;
  *arrays = count;
  *size = n;
  return DATAMUNGE_OK;
}
