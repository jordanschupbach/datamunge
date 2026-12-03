/** @file insertion_sort.c
 *  @brief Strict-shift insertion kernel with optional identities and snapshots (insertion_sort.h). */
#include <datamunge/algorithms/insertion_sort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#define INC(x)                                                                       \
  do {                                                                               \
    if ((x) == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion count"); \
    ++(x);                                                                           \
  } while (0)

static datamunge_status admit(size_t n, datamunge_algorithms_InsertionSortOptions o, int trace) {
  size_t width;
  if (o.max_elements && n > o.max_elements) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion complete input cap");
  if (!trace || n < 2) return DATAMUNGE_OK;
  if (n > (SIZE_MAX - 1) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion snapshot width");
  width = 1 + 2 * n;
  if (n - 1 > SIZE_MAX / width || (o.max_history_entries && (n - 1) * width > o.max_history_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "insertion complete history cap");
  return DATAMUNGE_OK;
}

/* a: working values; ids: working identities or NULL; t: trace or NULL. */
static datamunge_status execute(int* a, size_t n, size_t* ids, datamunge_algorithms_InsertionSortWork* work,
                                datamunge_algorithms_InsertionSortTrace* t) {
  size_t i;
  if (ids)
    for (i = 0; i < n; ++i) ids[i] = i;
  for (i = 1; i < n; ++i) {
    const int key = a[i];
    size_t keyid = 0, j = i, comparisons = 0, shifts = 0;
    if (ids) keyid = ids[i];
    while (j > 0) {
      INC(work->comparisons);
      INC(comparisons);
      if (!(a[j - 1] > key)) break;
      a[j] = a[j - 1];
      if (ids) ids[j] = ids[j - 1];
      --j;
      INC(work->shifts);
      INC(shifts);
    }
    a[j] = key;
    if (ids) ids[j] = keyid;
    INC(work->placements);
    if (t) {
      datamunge_algorithms_InsertionSortStep* s = &t->steps[t->step_count];
      s->index = i;
      s->key = key;
      s->key_identity = keyid;
      s->destination = j;
      s->comparisons = comparisons;
      s->shifts = shifts;
      memcpy(t->step_values + t->step_count * n, a, n * sizeof(int));
      memcpy(t->step_identities + t->step_count * n, ids, n * sizeof(size_t));
      ++t->step_count;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_insertion_sort(int* values, size_t n) {
  datamunge_algorithms_InsertionSortWork w = {0, 0, 0};
  return execute(values, n, NULL, &w, NULL);
}

static void* alloc_array(size_t count, size_t size) {
  if (!count) return NULL;
  if (count > SIZE_MAX / size) return NULL;
  return datamunge_alloc(count * size);
}

static datamunge_status alloc_run(const int* values, size_t n, datamunge_algorithms_InsertionSortRun* run) {
  run->size = n;
  if (!n) return DATAMUNGE_OK;
  run->values = (int*)alloc_array(n, sizeof(int));
  run->identities = (size_t*)alloc_array(n, sizeof(size_t));
  if (!run->values || !run->identities) return datamunge_error(DATAMUNGE_NO_MEMORY, "insertion sort: out of memory");
  memcpy(run->values, values, n * sizeof(int));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_insertion_sort_run(const int* values, size_t n,
                                                         datamunge_algorithms_InsertionSortOptions options,
                                                         datamunge_algorithms_InsertionSortRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(admit(n, options, 0));
  st = alloc_run(values, n, out);
  if (st == DATAMUNGE_OK) st = execute(out->values, n, out->identities, &out->work, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_InsertionSortRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_insertion_sort_trace(const int* values, size_t n,
                                                           datamunge_algorithms_InsertionSortOptions options,
                                                           datamunge_algorithms_InsertionSortTrace* out) {
  datamunge_status st;
  const size_t steps = n ? n - 1 : 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(admit(n, options, 1));
  st = alloc_run(values, n, &out->run);
  if (st == DATAMUNGE_OK && n) {
    out->original = (int*)alloc_array(n, sizeof(int));
    if (!out->original) st = datamunge_error(DATAMUNGE_NO_MEMORY, "insertion sort: out of memory");
    else memcpy(out->original, values, n * sizeof(int));
  }
  if (st == DATAMUNGE_OK && steps) {
    out->steps = (datamunge_algorithms_InsertionSortStep*)alloc_array(steps, sizeof(*out->steps));
    out->step_values = steps > SIZE_MAX / n ? NULL : (int*)alloc_array(steps * n, sizeof(int));
    out->step_identities = steps > SIZE_MAX / n ? NULL : (size_t*)alloc_array(steps * n, sizeof(size_t));
    if (!out->steps || !out->step_values || !out->step_identities)
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "insertion sort: out of memory");
  }
  if (st == DATAMUNGE_OK) st = execute(out->run.values, n, out->run.identities, &out->run.work, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_InsertionSortTrace_free(out);
  return st;
}

void datamunge_algorithms_InsertionSortRun_free(datamunge_algorithms_InsertionSortRun* run) {
  if (!run) return;
  datamunge_free(run->values);
  datamunge_free(run->identities);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_InsertionSortTrace_free(datamunge_algorithms_InsertionSortTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_InsertionSortRun_free(&trace->run);
  datamunge_free(trace->original);
  datamunge_free(trace->steps);
  datamunge_free(trace->step_values);
  datamunge_free(trace->step_identities);
  memset(trace, 0, sizeof(*trace));
}
