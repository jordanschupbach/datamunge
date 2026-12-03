/** @file heapsort.c
 *  @brief Iterative heapsort with optional work counters and capture (heapsort.h). */
#include <datamunge/algorithms/heapsort.h>
#include <datamunge/base/alloc.h>
#include <string.h>

/* libstdc++ vector<T>::max_size() bounds of the C++ API: PTRDIFF_MAX / sizeof(T). */
#define SWAPS_MAX ((size_t)PTRDIFF_MAX / 56)
#define STATES_MAX ((size_t)PTRDIFF_MAX / 48)

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort count product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

typedef struct capture {
  datamunge_algorithms_HeapSortTrace* t;
  size_t swap_cap; /* allocated swaps */
  size_t cap;      /* logical cap */
} capture;

static datamunge_status exchange(int64_t* data, size_t left, size_t right, size_t size,
                                 datamunge_algorithms_HeapSortPhase phase, int parking, capture* c) {
  int64_t tmp;
  if (c) {
    datamunge_algorithms_HeapSortTrace* t = c->t;
    datamunge_algorithms_HeapSortSwap* s;
    size_t units = 0;
    DATAMUNGE_TRY(add(t->captured_entries, 1, &units));
    if ((c->cap && units > c->cap) || t->swap_count == SWAPS_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort online event limit");
    if (t->swap_count == c->swap_cap) {
      size_t nc = c->swap_cap ? 2 * c->swap_cap : 64;
      datamunge_algorithms_HeapSortSwap* d =
          (datamunge_algorithms_HeapSortSwap*)datamunge_realloc(t->swaps, nc * sizeof(*d));
      if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "heapsort: out of memory");
      t->swaps = d;
      c->swap_cap = nc;
    }
    s = &t->swaps[t->swap_count++];
    s->phase = phase;
    s->heap_size = size;
    s->left = left;
    s->right = right;
    s->left_before = data[left];
    s->right_before = data[right];
    s->root_parking = parking;
    t->captured_entries = units;
  }
  tmp = data[left];
  data[left] = data[right];
  data[right] = tmp;
  return DATAMUNGE_OK;
}


static datamunge_status sift_down(int64_t* data, size_t root, size_t size, datamunge_algorithms_HeapSortPhase phase,
                                  datamunge_algorithms_HeapSortWork* work, capture* c) {
  if (work) DATAMUNGE_TRY(add(work->sift_calls, 1, &work->sift_calls));
  for (;;) {
    size_t left, right, largest;
    if (work) DATAMUNGE_TRY(add(work->sift_visits, 1, &work->sift_visits));
    if (root >= size / 2) return DATAMUNGE_OK;
    left = 2 * root + 1;
    right = left + 1;
    largest = root;
    if (work) DATAMUNGE_TRY(add(work->key_comparisons, 1, &work->key_comparisons));
    if (data[left] > data[largest]) largest = left;
    if (right < size) {
      if (work) DATAMUNGE_TRY(add(work->key_comparisons, 1, &work->key_comparisons));
      if (data[right] > data[largest]) largest = right;
    }
    if (largest == root) return DATAMUNGE_OK;
    DATAMUNGE_TRY(exchange(data, root, largest, size, phase, 0, c));
    if (work) DATAMUNGE_TRY(add(work->sift_swaps, 1, &work->sift_swaps));
    root = largest;
  }
}

static void snapshot(const int64_t* data, size_t n, size_t size, datamunge_algorithms_HeapSortPhase phase, capture* c) {
  datamunge_algorithms_HeapSortTrace* t;
  datamunge_algorithms_HeapSortSnapshot* s;
  if (!c) return;
  t = c->t;
  s = &t->states[t->state_count];
  s->phase = phase;
  s->heap_size = size;
  s->swaps_done = t->swap_count;
  if (n) memcpy(t->state_values + t->state_count * n, data, n * sizeof(int64_t));
  ++t->state_count;
}

static datamunge_status build(int64_t* data, size_t n, datamunge_algorithms_HeapSortWork* work, capture* c) {
  size_t i;
  for (i = n / 2; i-- > 0;) DATAMUNGE_TRY(sift_down(data, i, n, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_BUILD, work, c));
  return DATAMUNGE_OK;
}

static datamunge_status execute(int64_t* data, size_t n, datamunge_algorithms_HeapSortRun* run, capture* c) {
  size_t end;
  snapshot(data, n, n, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_INPUT, c);
  DATAMUNGE_TRY(build(data, n, run ? &run->build : NULL, c));
  snapshot(data, n, n, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_BUILD, c);
  for (end = n; end > 1;) {
    --end;
    DATAMUNGE_TRY(exchange(data, 0, end, end + 1, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_EXTRACT, 1, c));
    if (run) DATAMUNGE_TRY(add(run->extraction.root_swaps, 1, &run->extraction.root_swaps));
    DATAMUNGE_TRY(sift_down(data, 0, end, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_EXTRACT, run ? &run->extraction : NULL, c));
    snapshot(data, n, end, DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_EXTRACT, c);
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_build_max_heap(int64_t* data, size_t n) { (void)build(data, n, NULL, NULL); }

int datamunge_algorithms_is_max_heap(const int64_t* data, size_t n) {
  size_t i;
  for (i = 0; i < n / 2; ++i) {
    const size_t left = 2 * i + 1, right = left + 1;
    if (data[left] > data[i] || (right < n && data[right] > data[i])) return 0;
  }
  return 1;
}

void datamunge_algorithms_heapsort(int64_t* data, size_t n) { (void)execute(data, n, NULL, NULL); }

static datamunge_status copy_input(const int64_t* data, size_t n, datamunge_algorithms_HeapSortRun* run) {
  if (n) {
    if (n > SIZE_MAX / sizeof(int64_t) || !(run->data = (int64_t*)datamunge_alloc(n * sizeof(int64_t))))
      return datamunge_error(DATAMUNGE_NO_MEMORY, "heapsort: out of memory");
    memcpy(run->data, data, n * sizeof(int64_t));
  }
  run->size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_heapsort_run(const int64_t* data, size_t n,
                                                   datamunge_algorithms_HeapSortOptions options,
                                                   datamunge_algorithms_HeapSortRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (options.max_values && n > options.max_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort complete input limit");
  DATAMUNGE_TRY(copy_input(data, n, out));
  st = execute(out->data, n, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HeapSortRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_heapsort_trace(const int64_t* data, size_t n,
                                                     datamunge_algorithms_HeapSortOptions options,
                                                     datamunge_algorithms_HeapSortTrace* out) {
  size_t states = 0, units = 0, n1 = 0;
  capture c;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (options.max_values && n > options.max_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort complete input limit");
  DATAMUNGE_TRY(add(2, n ? n - 1 : 0, &states));
  DATAMUNGE_TRY(add(n, 1, &n1));
  DATAMUNGE_TRY(multiply(states, n1, &units));
  if ((options.max_trace_entries && units > options.max_trace_entries) || states > STATES_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "heapsort complete snapshot limit");
  out->captured_entries = units;
  out->states = (datamunge_algorithms_HeapSortSnapshot*)datamunge_alloc(states * sizeof(*out->states));
  if (!out->states) return datamunge_error(DATAMUNGE_NO_MEMORY, "heapsort: out of memory");
  if (n) {
    if (states > SIZE_MAX / sizeof(int64_t) / n ||
        !(out->state_values = (int64_t*)datamunge_alloc(states * n * sizeof(int64_t)))) {
      datamunge_algorithms_HeapSortTrace_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "heapsort: out of memory");
    }
  }
  st = copy_input(data, n, &out->run);
  if (st == DATAMUNGE_OK) {
    c.t = out;
    c.swap_cap = 0;
    c.cap = options.max_trace_entries;
    st = execute(out->run.data, n, &out->run, &c);
  }
  if (st != DATAMUNGE_OK) datamunge_algorithms_HeapSortTrace_free(out);
  return st;
}

void datamunge_algorithms_HeapSortRun_free(datamunge_algorithms_HeapSortRun* run) {
  if (!run) return;
  datamunge_free(run->data);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_HeapSortTrace_free(datamunge_algorithms_HeapSortTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HeapSortRun_free(&trace->run);
  datamunge_free(trace->states);
  datamunge_free(trace->state_values);
  datamunge_free(trace->swaps);
  memset(trace, 0, sizeof(*trace));
}
