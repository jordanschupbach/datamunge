/** @file timsort.c
 *  @brief Natural-run sorting with checked work and repaired merge-collapse (C port of timsort.hpp). */
#include <datamunge/algorithms/timsort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <limits.h>
#include <math.h>
#include <string.h>

datamunge_algorithms_TimsortOptions datamunge_algorithms_TimsortOptions_default(void) {
  datamunge_algorithms_TimsortOptions o = {1000000, 20000000, 20000000, 1000000};
  return o;
}

void datamunge_algorithms_TimsortInputProfile_free(datamunge_algorithms_TimsortInputProfile* p) {
  if (!p) return;
  datamunge_free(p->lengths);
  datamunge_free(p->descending);
  memset(p, 0, sizeof *p);
}

static datamunge_status timsort_count(size_t* counter, size_t limit) {
  if (*counter == SIZE_MAX || (limit && *counter >= limit)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort work");
  ++*counter;
  return DATAMUNGE_OK;
}

typedef struct TimsortRunEntry {
  size_t base, length;
} TimsortRunEntry;

/* clang-format off */
#define TIMSORT_DEFINE(T, S, FLOATING)                                                                    \
  typedef datamunge_algorithms_TimsortRun_##S Run_##S;                                                   \
  typedef datamunge_algorithms_TimsortStep_##S Step_##S;                                                 \
  void datamunge_algorithms_TimsortRun_##S##_free(Run_##S* run) {                                        \
    size_t k;                                                                                             \
    if (!run) return;                                                                                     \
    for (k = 0; k < run->step_count; ++k) datamunge_free(run->steps[k].stack_lengths);                   \
    datamunge_free(run->steps);                                                                           \
    memset(run, 0, sizeof *run);                                                                          \
  }                                                                                                       \
  typedef struct Ctx_##S {                                                                                \
    T* v; size_t n; Run_##S* r; const datamunge_algorithms_TimsortOptions* o; int capture;               \
    TimsortRunEntry* stack; size_t depth; T* tmp; size_t retained, step_cap;                             \
  } Ctx_##S;                                                                                              \
  static datamunge_status less_##S(Ctx_##S* c, T x, T y, int* out) {                                     \
    DATAMUNGE_TRY(timsort_count(&c->r->comparisons, c->o->max_comparisons));                             \
    *out = x < y;                                                                                         \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  static datamunge_status record_##S(Ctx_##S* c, const char* action, size_t base, size_t left,           \
                                     size_t right) {                                                      \
    size_t added, k;                                                                                      \
    Step_##S* s;                                                                                          \
    void* block;                                                                                          \
    if (!c->capture) return DATAMUNGE_OK;                                                                 \
    if (c->depth > SIZE_MAX - c->n - 1)                                                                   \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort history capacity");                         \
    added = 1 + c->n + c->depth;                                                                          \
    if (c->retained > SIZE_MAX - added ||                                                                 \
        (c->o->max_history_values && (c->retained > c->o->max_history_values ||                           \
                                      added > c->o->max_history_values - c->retained)))                    \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort history");                                  \
    c->retained += added;                                                                                 \
    if (c->r->step_count == c->step_cap) {                                                                \
      size_t cap = c->step_cap ? 2 * c->step_cap : 64;                                                    \
      Step_##S* g = (Step_##S*)datamunge_realloc(c->r->steps, cap * sizeof *g);                           \
      if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "Timsort: out of memory");                      \
      c->r->steps = g;                                                                                    \
      c->step_cap = cap;                                                                                  \
    }                                                                                                     \
    /* one block: stack lengths (size_t) first, then the keys (alignment of size_t suffices) */           \
    block = datamunge_alloc(c->depth * sizeof(size_t) + c->n * sizeof(T) + sizeof(T));                    \
    if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "Timsort: out of memory");                    \
    s = &c->r->steps[c->r->step_count++];                                                                 \
    s->action = action;                                                                                   \
    s->base = base;                                                                                       \
    s->left_length = left;                                                                                \
    s->right_length = right;                                                                              \
    s->stack_lengths = (size_t*)block;                                                                    \
    s->stack_count = c->depth;                                                                            \
    for (k = 0; k < c->depth; ++k) s->stack_lengths[k] = c->stack[k].length;                              \
    s->after = (T*)(void*)((size_t*)block + c->depth);                                                    \
    if (c->n) memcpy(s->after, c->v, c->n * sizeof(T));                                                   \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  static datamunge_status natural_end_##S(const T* v, size_t n, size_t lo, size_t* comparisons,          \
                                          datamunge_status (*cmp)(void*, T, T, int*), void* ctx,         \
                                          size_t* end_out, bool* desc_out) {                              \
    size_t end = lo + 1;                                                                                  \
    int descending = 0, lt;                                                                               \
    (void)comparisons;                                                                                    \
    if (end < n) {                                                                                        \
      DATAMUNGE_TRY(cmp(ctx, v[end], v[lo], &descending));                                                \
      ++end;                                                                                              \
      if (descending) {                                                                                   \
        while (end < n) {                                                                                 \
          DATAMUNGE_TRY(cmp(ctx, v[end], v[end - 1], &lt));                                               \
          if (!lt) break;                                                                                 \
          ++end;                                                                                          \
        }                                                                                                 \
      } else {                                                                                            \
        while (end < n) {                                                                                 \
          DATAMUNGE_TRY(cmp(ctx, v[end], v[end - 1], &lt));                                               \
          if (lt) break;                                                                                  \
          ++end;                                                                                          \
        }                                                                                                 \
      }                                                                                                   \
    }                                                                                                     \
    *end_out = end;                                                                                       \
    *desc_out = descending != 0;                                                                          \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  static datamunge_status sort_less_##S(void* ctx, T x, T y, int* out) {                                 \
    return less_##S((Ctx_##S*)ctx, x, y, out);                                                            \
  }                                                                                                       \
  static datamunge_status merge_##S(Ctx_##S* c, size_t at) {                                             \
    size_t base = c->stack[at].base, left = c->stack[at].length, right = c->stack[at + 1].length;        \
    size_t mid = base + left, hi = mid + right, i = 0, j = mid, k = base;                                 \
    Run_##S* r = c->r;                                                                                    \
    if (left) memcpy(c->tmp, c->v + base, left * sizeof(T));                                              \
    if (r->buffer_copies > SIZE_MAX - left) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort scratch count"); \
    r->buffer_copies += left;                                                                             \
    while (i < left && j < hi) {                                                                          \
      int lt;                                                                                             \
      DATAMUNGE_TRY(timsort_count(&r->assignments, c->o->max_assignments));                               \
      DATAMUNGE_TRY(less_##S(c, c->v[j], c->tmp[i], &lt));                                                \
      if (!lt) c->v[k++] = c->tmp[i++];                                                                   \
      else c->v[k++] = c->v[j++];                                                                         \
    }                                                                                                     \
    while (i < left) {                                                                                    \
      DATAMUNGE_TRY(timsort_count(&r->assignments, c->o->max_assignments));                               \
      c->v[k++] = c->tmp[i++];                                                                            \
    }                                                                                                     \
    c->stack[at].length += right;                                                                         \
    memmove(c->stack + at + 1, c->stack + at + 2, (c->depth - at - 2) * sizeof *c->stack);                \
    --c->depth;                                                                                           \
    ++r->merges;                                                                                          \
    return record_##S(c, "merge", base, left, right);                                                     \
  }                                                                                                       \
  static datamunge_status collapse_##S(Ctx_##S* c) {                                                     \
    TimsortRunEntry* st = c->stack;                                                                       \
    while (c->depth > 1) {                                                                                \
      size_t at = c->depth - 2;                                                                           \
      if ((at > 0 && st[at - 1].length <= st[at].length + st[at + 1].length) ||                           \
          (at > 1 && st[at - 2].length <= st[at - 1].length + st[at].length)) {                           \
        if (at > 0 && st[at - 1].length < st[at + 1].length) --at;                                        \
        DATAMUNGE_TRY(merge_##S(c, at));                                                                  \
      } else if (st[at].length <= st[at + 1].length) {                                                    \
        DATAMUNGE_TRY(merge_##S(c, at));                                                                  \
      } else {                                                                                            \
        break;                                                                                            \
      }                                                                                                   \
    }                                                                                                     \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  static datamunge_status sort_##S(Ctx_##S* c) {                                                         \
    Run_##S* r = c->r;                                                                                    \
    size_t lo = 0, n = c->n;                                                                              \
    while (lo < n) {                                                                                      \
      size_t end, length;                                                                                 \
      bool descending;                                                                                    \
      DATAMUNGE_TRY(natural_end_##S(c->v, n, lo, &r->comparisons, sort_less_##S, c, &end, &descending)); \
      if (descending) {                                                                                   \
        size_t a = lo, b = end;                                                                           \
        for (; a < --b; ++a) {                                                                            \
          T t = c->v[a];                                                                                  \
          c->v[a] = c->v[b];                                                                              \
          c->v[b] = t;                                                                                    \
          ++r->reversed_swaps;                                                                            \
        }                                                                                                 \
      }                                                                                                   \
      length = end - lo;                                                                                  \
      ++r->natural_runs;                                                                                  \
      DATAMUNGE_TRY(record_##S(c, "natural", lo, length, 0));                                             \
      if (length < r->minrun) {                                                                           \
        size_t force = r->minrun < n - lo ? r->minrun : n - lo, start;                                    \
        for (start = lo + length; start < lo + force; ++start) {                                          \
          const T pivot = c->v[start];                                                                    \
          size_t left = lo, right = start, i;                                                             \
          while (left < right) {                                                                          \
            size_t mid = left + (right - left) / 2;                                                       \
            int lt;                                                                                       \
            DATAMUNGE_TRY(less_##S(c, pivot, c->v[mid], &lt));                                            \
            if (lt) right = mid;                                                                          \
            else left = mid + 1;                                                                          \
          }                                                                                               \
          for (i = start; i > left; --i) {                                                                \
            DATAMUNGE_TRY(timsort_count(&r->assignments, c->o->max_assignments));                         \
            c->v[i] = c->v[i - 1];                                                                        \
          }                                                                                               \
          DATAMUNGE_TRY(timsort_count(&r->assignments, c->o->max_assignments));                           \
          c->v[left] = pivot;                                                                             \
        }                                                                                                 \
        length = force;                                                                                   \
        DATAMUNGE_TRY(record_##S(c, "extend", lo, length, 0));                                            \
      }                                                                                                   \
      c->stack[c->depth].base = lo;                                                                       \
      c->stack[c->depth].length = length;                                                                 \
      ++c->depth;                                                                                         \
      DATAMUNGE_TRY(record_##S(c, "push", lo, length, 0));                                                \
      DATAMUNGE_TRY(collapse_##S(c));                                                                     \
      lo += length;                                                                                       \
    }                                                                                                     \
    while (c->depth > 1) DATAMUNGE_TRY(merge_##S(c, c->depth - 2));                                       \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  datamunge_status datamunge_algorithms_timsort_run_##S(T* values, size_t n,                             \
                                                        const datamunge_algorithms_TimsortOptions* options, \
                                                        int capture, Run_##S* out) {                      \
    datamunge_algorithms_TimsortOptions o =                                                               \
        options ? *options : datamunge_algorithms_TimsortOptions_default();                               \
    Run_##S r;                                                                                            \
    Ctx_##S c;                                                                                            \
    datamunge_status st;                                                                                  \
    size_t shift = n, carry = 0, i;                                                                       \
    memset(out, 0, sizeof *out);                                                                          \
    memset(&r, 0, sizeof r);                                                                              \
    if (n > (size_t)INT_MAX || (o.max_keys && n > o.max_keys))                                            \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort keys/index capacity");                      \
    if (FLOATING)                                                                                         \
      for (i = 0; i < n; ++i)                                                                             \
        if (!isfinite((double)values[i]))                                                                 \
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Timsort finite keys");                      \
    while (shift >= 64) {                                                                                 \
      carry |= shift & 1;                                                                                 \
      shift >>= 1;                                                                                        \
    }                                                                                                     \
    r.minrun = shift + carry;                                                                             \
    if (n < 2) {                                                                                          \
      *out = r;                                                                                           \
      return DATAMUNGE_OK;                                                                                \
    }                                                                                                     \
    memset(&c, 0, sizeof c);                                                                              \
    c.v = values;                                                                                         \
    c.n = n;                                                                                              \
    c.r = &r;                                                                                             \
    c.o = &o;                                                                                             \
    c.capture = capture;                                                                                  \
    c.stack = (TimsortRunEntry*)datamunge_alloc(n * sizeof(TimsortRunEntry));                             \
    c.tmp = (T*)datamunge_alloc(n * sizeof(T));                                                           \
    if (!c.stack || !c.tmp) st = datamunge_error(DATAMUNGE_NO_MEMORY, "Timsort: out of memory");          \
    else st = sort_##S(&c);                                                                               \
    datamunge_free(c.stack);                                                                              \
    datamunge_free(c.tmp);                                                                                \
    if (st != DATAMUNGE_OK) {                                                                             \
      datamunge_algorithms_TimsortRun_##S##_free(&r);                                                     \
      return st;                                                                                          \
    }                                                                                                     \
    *out = r;                                                                                             \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  typedef struct ProfileCtx_##S {                                                                         \
    size_t* comparisons; size_t limit;                                                                    \
  } ProfileCtx_##S;                                                                                       \
  static datamunge_status profile_less_##S(void* ctx, T x, T y, int* out) {                              \
    ProfileCtx_##S* p = (ProfileCtx_##S*)ctx;                                                             \
    if (*p->comparisons == SIZE_MAX || (p->limit && *p->comparisons >= p->limit))                         \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort profile comparisons");                      \
    ++*p->comparisons;                                                                                    \
    *out = x < y;                                                                                         \
    return DATAMUNGE_OK;                                                                                  \
  }                                                                                                       \
  datamunge_status datamunge_algorithms_timsort_input_profile_##S(                                       \
      const T* values, size_t n, const datamunge_algorithms_TimsortOptions* options,                      \
      datamunge_algorithms_TimsortInputProfile* out) {                                                    \
    datamunge_algorithms_TimsortOptions o =                                                               \
        options ? *options : datamunge_algorithms_TimsortOptions_default();                               \
    datamunge_algorithms_TimsortInputProfile p;                                                           \
    ProfileCtx_##S ctx;                                                                                   \
    datamunge_status st;                                                                                  \
    size_t lo, i;                                                                                         \
    memset(out, 0, sizeof *out);                                                                          \
    memset(&p, 0, sizeof p);                                                                              \
    if (n > (size_t)INT_MAX || (o.max_keys && n > o.max_keys))                                            \
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Timsort profile keys");                             \
    if (FLOATING)                                                                                         \
      for (i = 0; i < n; ++i)                                                                             \
        if (!isfinite((double)values[i]))                                                                 \
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Timsort profile finite keys");              \
    p.lengths = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));                                   \
    p.descending = (bool*)datamunge_alloc((n ? n : 1) * sizeof(bool));                                    \
    if (!p.lengths || !p.descending) {                                                                    \
      datamunge_algorithms_TimsortInputProfile_free(&p);                                                  \
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Timsort profile: out of memory");                      \
    }                                                                                                     \
    ctx.comparisons = &p.comparisons;                                                                     \
    ctx.limit = o.max_comparisons;                                                                        \
    for (lo = 0; lo < n;) {                                                                               \
      size_t end;                                                                                         \
      bool desc;                                                                                          \
      st = natural_end_##S(values, n, lo, &p.comparisons, profile_less_##S, &ctx, &end, &desc);          \
      if (st != DATAMUNGE_OK) {                                                                           \
        datamunge_algorithms_TimsortInputProfile_free(&p);                                                \
        return st;                                                                                        \
      }                                                                                                   \
      p.lengths[p.run_count] = end - lo;                                                                  \
      p.descending[p.run_count] = desc;                                                                   \
      ++p.run_count;                                                                                      \
      lo = end;                                                                                           \
    }                                                                                                     \
    *out = p;                                                                                             \
    return DATAMUNGE_OK;                                                                                  \
  }
/* clang-format on */

TIMSORT_DEFINE(int, i32, 0)
TIMSORT_DEFINE(int64_t, i64, 0)
TIMSORT_DEFINE(unsigned, u32, 0)
TIMSORT_DEFINE(uint64_t, u64, 0)
TIMSORT_DEFINE(float, f32, 1)
TIMSORT_DEFINE(double, f64, 1)

datamunge_status datamunge_algorithms_timsort_example_arrays(int** out, size_t* arrays, size_t* size) {
  const size_t n = 1000, count = 11;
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
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Timsort: out of memory");
  }
  datamunge_random_MersenneTwister64_seed(engine, 9);
  source = datamunge_random_MersenneTwister64_source(engine);
  for (a = 0; a < count; ++a) {
    int* v = data + a * n;
    size_t prefix = 1000 * (10 * a) / 100;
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
