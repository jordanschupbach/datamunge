/** @file selection_sort.c
 *  @brief Checked suffix-minimum selection sort and the seeded study. */
#include <datamunge/algorithms/selection_sort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <stdint.h>
#include <string.h>

datamunge_status datamunge_algorithms_selection_sort_run(int* values, size_t n, datamunge_algorithms_SelectionSortOptions o,
                                                         int capture, datamunge_algorithms_SelectionSortRun* out) {
  const size_t max = SIZE_MAX, passes = n ? n - 1 : 0;
  if (o.max_keys && n > o.max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "selection: keys");
  size_t first = n, second = passes;
  if (first % 2 == 0)
    first /= 2;
  else
    second /= 2;
  if (second && first > max / second) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "selection: work capacity");
  const size_t comparisons = first * second;
  if (o.max_comparisons && comparisons > o.max_comparisons)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "selection: complete comparison policy");
  if (capture && (n == max || (passes && n + 1 > max / passes) ||
                  (o.max_trace_entries && passes * (n + 1) > o.max_trace_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "selection: complete history policy");
  memset(out, 0, sizeof *out);
  out->size = n;
  if (capture && passes) {
    out->steps = (datamunge_algorithms_SelectionSortStep*)datamunge_alloc(passes * sizeof *out->steps);
    out->afters = (int*)datamunge_alloc(passes * n * sizeof(int));
    if (!out->steps || !out->afters) {
      datamunge_algorithms_SelectionSortRun_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  for (size_t i = 0; i < passes; ++i) {
    size_t minimum = i, count = 0;
    for (size_t j = i + 1; j < n; ++j) {
      ++out->comparisons;
      ++count;
      if (values[j] < values[minimum]) minimum = j;
    }
    const int value = values[minimum];
    const bool swapped = minimum != i;
    if (swapped) {
      const int t = values[i];
      values[i] = values[minimum];
      values[minimum] = t;
      ++out->swaps;
    }
    if (capture) {
      datamunge_algorithms_SelectionSortStep* s = &out->steps[out->steps_size];
      s->position = i;
      s->minimum_index = minimum;
      s->minimum = value;
      s->swapped = swapped;
      s->comparisons = count;
      memcpy(out->afters + out->steps_size * n, values, n * sizeof(int));
      ++out->steps_size;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SelectionSortRun_free(datamunge_algorithms_SelectionSortRun* run) {
  if (!run) return;
  datamunge_free(run->steps);
  datamunge_free(run->afters);
  run->steps = NULL;
  run->afters = NULL;
  run->steps_size = 0;
}

void datamunge_algorithms_selection_sort_example_arrays(int* out) {
  datamunge_random_MersenneTwister32 rng;
  datamunge_random_MersenneTwister32_seed(&rng, 2);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&rng);
  size_t offset = 0;
  for (int n = 5; n <= 200; n += 5) {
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
