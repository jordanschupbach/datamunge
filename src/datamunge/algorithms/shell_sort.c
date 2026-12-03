/** @file shell_sort.c
 *  @brief Shell and insertion sort work with bounded histories. */
#include <datamunge/algorithms/shell_sort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <stdint.h>
#include <string.h>

datamunge_status datamunge_algorithms_shell_sort_run(int* values, size_t n, datamunge_algorithms_ShellSortOptions o,
                                                     int trace, int insertion, datamunge_algorithms_ShellSortRun* r) {
  if (o.max_keys && n > o.max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "shell: keys");
  memset(r, 0, sizeof *r);
  r->size = n;
  size_t retained = 0, cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t gap = insertion ? (n > 1 ? 1 : 0) : n / 2; gap; gap = insertion ? 0 : gap / 2) {
    const size_t before = r->comparisons, shifted = r->shifts;
    for (size_t i = gap; i < n; ++i) {
      const int key = values[i];
      size_t j = i;
      while (j >= gap) {
        if (r->comparisons == SIZE_MAX || (o.max_comparisons && r->comparisons >= o.max_comparisons)) {
          values[j] = key; /* keep the array a permutation of the input */
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shell: comparisons");
          goto fail;
        }
        ++r->comparisons;
        if (values[j - gap] <= key) break;
        values[j] = values[j - gap];
        j -= gap;
        if (r->shifts == SIZE_MAX) {
          values[j] = key;
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shell: shifts");
          goto fail;
        }
        ++r->shifts;
      }
      values[j] = key;
    }
    if (trace) {
      if (n == SIZE_MAX || retained > SIZE_MAX - n - 1) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shell: history capacity");
        goto fail;
      }
      retained += n + 1;
      if (o.max_history_values && retained > o.max_history_values) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "shell: history");
        goto fail;
      }
      if (r->passes_size == cap) {
        const size_t c = cap ? 2 * cap : 8;
        datamunge_algorithms_ShellSortPass* p =
            (datamunge_algorithms_ShellSortPass*)datamunge_realloc(r->passes, c * sizeof *p);
        if (!p) goto nomem;
        r->passes = p;
        int* a = (int*)datamunge_realloc(r->afters, c * n * sizeof(int));
        if (!a) goto nomem;
        r->afters = a;
        cap = c;
      }
      r->passes[r->passes_size].gap = gap;
      r->passes[r->passes_size].comparisons = r->comparisons - before;
      r->passes[r->passes_size].shifts = r->shifts - shifted;
      memcpy(r->afters + r->passes_size * n, values, n * sizeof(int));
      ++r->passes_size;
    }
  }
  return DATAMUNGE_OK;
nomem:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
fail:
  datamunge_algorithms_ShellSortRun_free(r);
  return st;
}

void datamunge_algorithms_ShellSortRun_free(datamunge_algorithms_ShellSortRun* run) {
  if (!run) return;
  datamunge_free(run->passes);
  datamunge_free(run->afters);
  run->passes = NULL;
  run->afters = NULL;
  run->passes_size = 0;
}

void datamunge_algorithms_shell_sort_example_arrays(int* out) {
  datamunge_random_MersenneTwister32 rng;
  datamunge_random_MersenneTwister32_seed(&rng, 3);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&rng);
  size_t offset = 0;
  for (int n = 10; n <= 400; n += 10) {
    int* v = out + offset;
    for (int i = 0; i < n; ++i) v[i] = i;
    for (size_t i = (size_t)n - 1; i > 0; --i) {
      uint64_t j = 0;
      (void)datamunge_random_uniform_u64(&source, 0, i, &j); /* the engine source cannot fail */
      const int t = v[i];
      v[i] = v[j];
      v[j] = t;
    }
    offset += (size_t)n;
  }
}
