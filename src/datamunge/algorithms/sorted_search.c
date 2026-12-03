/** @file sorted_search.c
 *  @brief Fibonacci search and Eytzinger layout/search kernels (C port of sorted_search.cpp). */
#include <datamunge/algorithms/sorted_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_FibonacciSearchProbe FibProbe;
typedef datamunge_algorithms_EytzingerProbe EytProbe;
typedef datamunge_algorithms_EytzingerPlacement EytPlacement;

/* Record-count ceilings of the former std::vector histories (max_size() = PTRDIFF_MAX / sizeof). */
#define FIB_MAX_RECORDS ((size_t)PTRDIFF_MAX / sizeof(FibProbe))
#define EYT_MAX_PROBES ((size_t)PTRDIFF_MAX / sizeof(EytProbe))
#define EYT_MAX_PLACEMENTS ((size_t)PTRDIFF_MAX / sizeof(EytPlacement))

void datamunge_algorithms_FibonacciSearchTrace_free(datamunge_algorithms_FibonacciSearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_EytzingerLayoutTrace_free(datamunge_algorithms_EytzingerLayoutTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->layout);
  datamunge_free(trace->placements);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_EytzingerSearchTrace_free(datamunge_algorithms_EytzingerSearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_fibonacci_search_schedule(size_t n,
                                                                datamunge_algorithms_FibonacciSearchSchedule* out) {
  if (n > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fibonacci search positions exceed signed index domain");
  datamunge_algorithms_FibonacciSearchSchedule s = {n, 0, 0, 0, 0};
  if (n) {
    s.middle = 1;
    s.large = 1;
    while (s.large < n) {
      s.small = s.middle;
      s.middle = s.large;
      if (s.small > SIZE_MAX - s.middle)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fibonacci search schedule overflow");
      s.large = s.middle + s.small;
      ++s.growth_steps;
    }
  }
  *out = s;
  return DATAMUNGE_OK;
}

/** @brief min(offset + small, n - 1) without wrapping. */
static size_t candidate(size_t n, ptrdiff_t offset, size_t small) {
  if (offset < 0) return n - 1 < small - 1 ? n - 1 : small - 1;
  const size_t base = (size_t)offset, distance = n - 1 - base;
  return small >= distance ? n - 1 : base + small;
}

/** @brief Fibonacci search state shared by the inspections. */
typedef struct FibState {
  const int* a;
  int key;
  size_t small, middle, large;
  ptrdiff_t offset;
  datamunge_algorithms_FibonacciSearchOutcome* out;
  datamunge_algorithms_FibonacciSearchTrace* trace;
  size_t capacity;
  size_t max_entries;
} FibState;

/** @brief Inspects @p index once; @p match is set on equality. */
static datamunge_status inspect(FibState* st, size_t index, bool final, bool* match) {
  datamunge_algorithms_FibonacciSearchTrace* tr = st->trace;
  if (tr && ((st->max_entries && tr->probe_count >= st->max_entries) || tr->probe_count == FIB_MAX_RECORDS))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fibonacci search capture limit exceeded");
  FibProbe row;
  memset(&row, 0, sizeof row);
  row.small_before = st->small;
  row.middle_before = st->middle;
  row.large_before = st->large;
  row.offset_before = st->offset;
  row.index = index;
  row.value = st->a[index];
  row.final_check = final;
  ++st->out->result.probes;
  *match = false;
  if (final) {
    row.comparisons = 1;
    *match = row.value == st->key;
    row.decision = *match ? 0 : 2;
  } else if (row.value < st->key) {
    row.comparisons = 1;
    row.decision = 1;
    st->large = st->middle;
    st->middle = st->small;
    st->small = st->large - st->middle;
    st->offset = (ptrdiff_t)index;
    ++st->out->transitions;
  } else if (row.value > st->key) {
    row.comparisons = 2;
    row.decision = -1;
    st->large = st->small;
    st->middle = st->middle - st->small;
    st->small = st->large - st->middle;
    ++st->out->transitions;
  } else {
    row.comparisons = 2;
    row.decision = 0;
    *match = true;
  }
  st->out->comparisons += row.comparisons;
  if (*match) {
    st->out->result.found = true;
    st->out->result.index = (ptrdiff_t)index;
  }
  row.small_after = st->small;
  row.middle_after = st->middle;
  row.large_after = st->large;
  row.offset_after = st->offset;
  if (tr) {
    if (tr->probe_count == st->capacity) {
      const size_t c = st->capacity ? 2 * st->capacity : 16;
      FibProbe* p = (FibProbe*)datamunge_realloc(tr->probes, c * sizeof *p);
      if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Fibonacci search: out of memory");
      tr->probes = p;
      st->capacity = c;
    }
    tr->probes[tr->probe_count++] = row;
    ++tr->captured_entries;
  }
  return DATAMUNGE_OK;
}

/** @brief The shared Fibonacci search kernel. */
static datamunge_status fib_run(const int* a, size_t n, int key, datamunge_algorithms_FibonacciSearchTrace* trace,
                                size_t max_entries, datamunge_algorithms_FibonacciSearchOutcome* out) {
  memset(out, 0, sizeof *out);
  out->result = datamunge_algorithms_SearchResult_default();
  DATAMUNGE_TRY(datamunge_algorithms_fibonacci_search_schedule(n, &out->schedule));
  if (!n) return DATAMUNGE_OK;
  FibState st = {a, key, out->schedule.small, out->schedule.middle, out->schedule.large, -1, out, trace, 0,
                 max_entries};
  bool match = false;
  while (st.large > 1) {
    DATAMUNGE_TRY(inspect(&st, candidate(n, st.offset, st.small), false, &match));
    if (match) return DATAMUNGE_OK;
  }
  if (st.middle == 1 && st.offset + 1 < (ptrdiff_t)n) DATAMUNGE_TRY(inspect(&st, (size_t)(st.offset + 1), true, &match));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_search_work(const int* a, size_t n, int key,
                                                            datamunge_algorithms_FibonacciSearchOutcome* out) {
  datamunge_algorithms_FibonacciSearchOutcome r;
  DATAMUNGE_TRY(fib_run(a, n, key, NULL, 0, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fibonacci_search_trace(const int* a, size_t n, int key, size_t max_entries,
                                                             datamunge_algorithms_FibonacciSearchTrace* out) {
  datamunge_algorithms_FibonacciSearchTrace t;
  memset(&t, 0, sizeof t);
  t.key = key;
  const datamunge_status s = fib_run(a, n, key, &t, max_entries, &t.outcome);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_FibonacciSearchTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}

/** @brief Existing child of @p i (right or left), or SIZE_MAX when not stored. */
static size_t child(size_t n, size_t i, bool right) {
  if (right) {
    if (n < 2 || i >= (n - 1) / 2) return SIZE_MAX;
    return 2 * i + 2;
  }
  if (i >= n / 2) return SIZE_MAX;
  return 2 * i + 1;
}

static datamunge_status positions(size_t n) {
  if (n > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eytzinger positions exceed signed index range");
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t have, size_t add, size_t limit, size_t maximum) {
  if (have > maximum || add > maximum - have || (limit && (have > limit || add > limit - have)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Eytzinger optional capture exceeds record limit");
  return DATAMUNGE_OK;
}

/** @brief Assigns the next sorted value at each in-order visit of the complete tree. */
static void fill(const int* sorted, int* out, size_t n, size_t i, size_t* rank, EytPlacement* records) {
  const size_t left = child(n, i, false);
  if (left != SIZE_MAX) fill(sorted, out, n, left, rank, records);
  out[i] = sorted[*rank];
  if (records) {
    records[*rank].sorted_index = *rank;
    records[*rank].layout_index = i;
    records[*rank].value = out[i];
  }
  ++*rank;
  const size_t right = child(n, i, true);
  if (right != SIZE_MAX) fill(sorted, out, n, right, rank, records);
}

datamunge_status datamunge_algorithms_eytzinger_layout(const int* sorted, size_t n, int* out) {
  DATAMUNGE_TRY(positions(n));
  size_t rank = 0;
  if (n) fill(sorted, out, n, 0, &rank, NULL);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_eytzinger_layout_trace(const int* sorted, size_t n, size_t max_entries,
                                                             datamunge_algorithms_EytzingerLayoutTrace* out) {
  DATAMUNGE_TRY(positions(n));
  DATAMUNGE_TRY(admit(0, n, max_entries, EYT_MAX_PLACEMENTS));
  datamunge_algorithms_EytzingerLayoutTrace t;
  memset(&t, 0, sizeof t);
  if (n) {
    t.layout = (int*)datamunge_alloc(n * sizeof(int));
    t.placements = (EytPlacement*)datamunge_alloc(n * sizeof(EytPlacement));
    if (!t.layout || !t.placements) {
      datamunge_algorithms_EytzingerLayoutTrace_free(&t);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "Eytzinger: out of memory");
    }
    size_t rank = 0;
    fill(sorted, t.layout, n, 0, &rank, t.placements);
  }
  t.size = n;
  t.captured_entries = n;
  *out = t;
  return DATAMUNGE_OK;
}

/** @brief The shared equality-first search, optionally recording probes. */
static datamunge_status eyt_search(const int* layout, size_t n, int key, datamunge_algorithms_EytzingerSearchTrace* tr,
                                   size_t limit, datamunge_algorithms_SearchResult* result) {
  DATAMUNGE_TRY(positions(n));
  *result = datamunge_algorithms_SearchResult_default();
  if (!n) return DATAMUNGE_OK;
  size_t i = 0, capacity = 0;
  for (;;) {
    if (tr) DATAMUNGE_TRY(admit(tr->probe_count, 1, limit, EYT_MAX_PROBES));
    const int value = layout[i];
    ++result->probes;
    const int direction = value == key ? 0 : (key < value ? -1 : 1);
    const size_t next = direction ? child(n, i, direction > 0) : SIZE_MAX;
    if (tr) {
      if (tr->probe_count == capacity) {
        const size_t c = capacity ? 2 * capacity : 16;
        EytProbe* p = (EytProbe*)datamunge_realloc(tr->probes, c * sizeof *p);
        if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "Eytzinger: out of memory");
        tr->probes = p;
        capacity = c;
      }
      EytProbe* rec = &tr->probes[tr->probe_count++];
      rec->index = i;
      rec->value = value;
      rec->direction = direction;
      rec->next_index = next != SIZE_MAX ? (ptrdiff_t)next : -1;
    }
    if (!direction) {
      result->found = true;
      result->index = (ptrdiff_t)i;
      return DATAMUNGE_OK;
    }
    if (next == SIZE_MAX) return DATAMUNGE_OK;
    i = next;
  }
}

datamunge_status datamunge_algorithms_eytzinger_search(const int* layout, size_t n, int key,
                                                       datamunge_algorithms_SearchResult* out) {
  datamunge_algorithms_SearchResult r;
  DATAMUNGE_TRY(eyt_search(layout, n, key, NULL, 0, &r));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_eytzinger_search_trace(const int* layout, size_t n, int key, size_t max_entries,
                                                             datamunge_algorithms_EytzingerSearchTrace* out) {
  datamunge_algorithms_EytzingerSearchTrace t;
  memset(&t, 0, sizeof t);
  t.key = key;
  t.layout_size = n;
  const datamunge_status s = eyt_search(layout, n, key, &t, max_entries, &t.result);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_EytzingerSearchTrace_free(&t);
    return s;
  }
  t.captured_entries = t.probe_count;
  *out = t;
  return DATAMUNGE_OK;
}
