/** @file heap_permutations.c
 *  @brief Heap's recursion with complete count/capture preflight (heap_permutations.h). */
#include <datamunge/algorithms/heap_permutations.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/* std::vector<std::vector<int>>::max_size() under libstdc++: PTRDIFF_MAX / sizeof(std::vector<int>). */
#define ROWS_MAX ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Heap count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_heap_permutation_size(size_t n, datamunge_algorithms_HeapPermutationSize* out) {
  datamunge_algorithms_HeapPermutationSize s;
  size_t k;
  s.permutations = 1;
  s.copied_values = 0;
  s.recursive_calls = 1;
  for (k = 2; k <= n; ++k) {
    size_t c = 0;
    DATAMUNGE_TRY(multiply(s.permutations, k, &s.permutations));
    DATAMUNGE_TRY(multiply(s.recursive_calls, k, &c));
    if (c == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Heap count increment overflow");
    s.recursive_calls = c + 1;
  }
  DATAMUNGE_TRY(multiply(n, s.permutations, &s.copied_values));
  *out = s;
  return DATAMUNGE_OK;
}

typedef struct state {
  int* a;
  size_t n;
  datamunge_algorithms_HeapPermutationRun* out;
  datamunge_algorithms_HeapPermutationSwap* swaps; /* NULL without capture */
  size_t swap_count;
} state;

static void generate(state* s, size_t k) {
  size_t i;
  datamunge_algorithms_HeapPermutationWork* w = &s->out->work;
  ++w->recursive_calls;
  if (k <= 1) {
    if (s->n) memcpy(s->out->values + s->out->rows * s->n, s->a, s->n * sizeof(int));
    ++s->out->rows;
    ++w->emissions;
    w->copied_values += s->n;
    return;
  }
  for (i = 0; i + 1 < k; ++i) {
    size_t left, right;
    int lv, rv;
    generate(s, k - 1);
    left = k % 2 == 0 ? i : 0;
    right = k - 1;
    lv = s->a[left];
    rv = s->a[right];
    s->a[left] = rv;
    s->a[right] = lv;
    ++w->swaps;
    if (k % 2 == 0)
      ++w->even_swaps;
    else
      ++w->odd_swaps;
    if (s->swaps) {
      datamunge_algorithms_HeapPermutationSwap* e = &s->swaps[s->swap_count++];
      e->output_index = s->out->rows;
      e->prefix_size = k;
      e->block = i;
      e->left = left;
      e->right = right;
      e->left_value = lv;
      e->right_value = rv;
    }
  }
  generate(s, k - 1);
}

static datamunge_status execute(const int* items, size_t n, datamunge_algorithms_HeapPermutationOptions o,
                                datamunge_algorithms_HeapPermutationRun* run,
                                datamunge_algorithms_HeapPermutationSwap** swaps_out, size_t* swap_count) {
  datamunge_algorithms_HeapPermutationSize sz;
  size_t entries;
  state s;
  memset(run, 0, sizeof(*run));
  DATAMUNGE_TRY(datamunge_algorithms_heap_permutation_size(n, &sz));
  if ((o.max_permutations && sz.permutations > o.max_permutations) || (o.max_values && sz.copied_values > o.max_values) ||
      sz.permutations > ROWS_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Heap complete output limit");
  entries = sz.permutations - 1;
  if (swaps_out && ((o.max_trace_entries && entries > o.max_trace_entries) ||
                    entries > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_HeapPermutationSwap)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Heap complete history limit");
  memset(&s, 0, sizeof(s));
  s.n = n;
  s.out = run;
  if (swaps_out && entries) {
    s.swaps = (datamunge_algorithms_HeapPermutationSwap*)datamunge_alloc(entries * sizeof(*s.swaps));
    if (!s.swaps) return datamunge_error(DATAMUNGE_NO_MEMORY, "Heap permutations: out of memory");
  }
  if (sz.copied_values) {
    if (sz.copied_values > SIZE_MAX / sizeof(int) ||
        !(run->values = (int*)datamunge_alloc(sz.copied_values * sizeof(int)))) {
      datamunge_free(s.swaps);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Heap permutations: out of memory");
    }
  }
  if (n) {
    s.a = (int*)datamunge_alloc(n * sizeof(int));
    if (!s.a) {
      datamunge_free(s.swaps);
      datamunge_algorithms_HeapPermutationRun_free(run);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Heap permutations: out of memory");
    }
    memcpy(s.a, items, n * sizeof(int));
  }
  run->width = n;
  generate(&s, n);
  datamunge_free(s.a);
  if (swaps_out) {
    *swaps_out = s.swaps;
    *swap_count = s.swap_count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_heap_permutations_run(const int* items, size_t n,
                                                            datamunge_algorithms_HeapPermutationOptions options,
                                                            datamunge_algorithms_HeapPermutationRun* out) {
  return execute(items, n, options, out, NULL, NULL);
}

datamunge_status datamunge_algorithms_heap_permutations_trace(const int* items, size_t n,
                                                              datamunge_algorithms_HeapPermutationOptions options,
                                                              datamunge_algorithms_HeapPermutationTrace* out) {
  memset(out, 0, sizeof(*out));
  return execute(items, n, options, &out->run, &out->swaps, &out->swap_count);
}

void datamunge_algorithms_HeapPermutationRun_free(datamunge_algorithms_HeapPermutationRun* run) {
  if (!run) return;
  datamunge_free(run->values);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_HeapPermutationTrace_free(datamunge_algorithms_HeapPermutationTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HeapPermutationRun_free(&trace->run);
  datamunge_free(trace->swaps);
  memset(trace, 0, sizeof(*trace));
}
