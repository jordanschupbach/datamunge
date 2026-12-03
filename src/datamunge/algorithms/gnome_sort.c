/** @file gnome_sort.c
 *  @brief One-pointer gnome loop shared by the plain, counted and traced entry points.
 */
#include <datamunge/algorithms/gnome_sort.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GnomeSortEvent gs_event;

/** @brief Size of the C++ GnomeSortEvent (for vector::max_size()). */
#define GS_CXX_EVENT_SIZE 64

static datamunge_status gs_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "gnome sort: out of memory"); }

static datamunge_status gs_increment(size_t* v) {
  if (*v == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "gnome sort: diagnostic count overflow");
  ++*v;
  return DATAMUNGE_OK;
}

typedef struct gs_events {
  datamunge_algorithms_GnomeSortTrace* trace;
  size_t cap, max_records;
} gs_events;

static datamunge_status gs_append(gs_events* ev, const gs_event* e) {
  if (!ev) return DATAMUNGE_OK;
  datamunge_algorithms_GnomeSortTrace* t = ev->trace;
  if ((ev->max_records && t->event_count >= ev->max_records) || t->event_count == (size_t)PTRDIFF_MAX / GS_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "gnome sort: complete record quota/capacity exceeded");
  if (t->event_count == ev->cap) {
    const size_t next = ev->cap ? ev->cap * 2 : 16;
    gs_event* p = (gs_event*)datamunge_realloc(t->events, next * sizeof(gs_event));
    if (!p) return gs_oom();
    t->events = p;
    ev->cap = next;
  }
  t->events[t->event_count++] = *e;
  return DATAMUNGE_OK;
}

static void gs_plain(int* a, size_t n) {
  size_t i = 0;
  while (i < n) {
    if (i == 0 || a[i - 1] <= a[i]) {
      ++i;
    } else {
      const int x = a[i - 1];
      a[i - 1] = a[i];
      a[i] = x;
      --i;
    }
  }
}

static datamunge_status gs_observe(datamunge_algorithms_GnomeSortRun* r, gs_events* ev) {
  int* a = r->output;
  size_t* id = r->original_indices;
  const size_t n = r->count;
  gs_event e;
  memset(&e, 0, sizeof e);
  DATAMUNGE_TRY(gs_append(ev, &e));
  size_t i = 0;
  while (i < n) {
    memset(&e, 0, sizeof e);
    DATAMUNGE_TRY(gs_increment(&r->work.visits));
    e.kind = DATAMUNGE_ALGORITHMS_GNOME_SORT_STEP;
    e.ordinal = r->work.visits - 1;
    e.index_before = i;
    if (i == 0) {
      DATAMUNGE_TRY(gs_increment(&r->work.boundary_visits));
    } else {
      DATAMUNGE_TRY(gs_increment(&r->work.key_comparisons));
      e.compared = true;
      e.left = a[i - 1];
      e.right = a[i];
      e.left_original_index = id[i - 1];
      e.right_original_index = id[i];
    }
    if (i == 0 || a[i - 1] <= a[i]) {
      ++i;
      DATAMUNGE_TRY(gs_increment(&r->work.forward_steps));
    } else {
      const int x = a[i - 1];
      a[i - 1] = a[i];
      a[i] = x;
      const size_t y = id[i - 1];
      id[i - 1] = id[i];
      id[i] = y;
      DATAMUNGE_TRY(gs_increment(&r->work.swaps));
      DATAMUNGE_TRY(gs_increment(&r->work.backward_steps));
      e.swapped = true;
      --i;
    }
    e.index_after = i;
    DATAMUNGE_TRY(gs_append(ev, &e));
  }
  memset(&e, 0, sizeof e);
  e.kind = DATAMUNGE_ALGORITHMS_GNOME_SORT_STOP;
  e.index_before = e.index_after = n;
  return gs_append(ev, &e);
}

static datamunge_status gs_prepare(const int* a, size_t n, datamunge_algorithms_GnomeSortRun* r) {
  memset(r, 0, sizeof *r);
  if (n > SIZE_MAX / sizeof(size_t)) return gs_oom();
  r->output = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  r->original_indices = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!r->output || !r->original_indices) {
    datamunge_algorithms_GnomeSortRun_free(r);
    return gs_oom();
  }
  r->count = n;
  if (n) memcpy(r->output, a, n * sizeof(int));
  for (size_t i = 0; i < n; ++i) r->original_indices[i] = i;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GnomeSortRun_free(datamunge_algorithms_GnomeSortRun* r) {
  if (!r) return;
  datamunge_free(r->output);
  datamunge_free(r->original_indices);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_GnomeSortTrace_free(datamunge_algorithms_GnomeSortTrace* t) {
  if (!t) return;
  datamunge_algorithms_GnomeSortRun_free(&t->run);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_AdjacentSortInputs_free(datamunge_algorithms_AdjacentSortInputs* a) {
  if (!a) return;
  datamunge_free(a->ascending);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_gnome_sort(int* a, size_t n) { gs_plain(a, n); }

datamunge_status datamunge_algorithms_gnome_sort_run(const int* a, size_t n, datamunge_algorithms_GnomeSortRun* out) {
  datamunge_algorithms_GnomeSortRun r;
  DATAMUNGE_TRY(gs_prepare(a, n, &r));
  const datamunge_status st = gs_observe(&r, NULL);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GnomeSortRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_gnome_sort_trace(const int* a, size_t n, size_t max_records,
                                                       datamunge_algorithms_GnomeSortTrace* out) {
  datamunge_algorithms_GnomeSortTrace t;
  memset(&t, 0, sizeof t);
  DATAMUNGE_TRY(gs_prepare(a, n, &t.run));
  gs_events ev = {&t, 0, max_records};
  const datamunge_status st = gs_observe(&t.run, &ev);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_GnomeSortTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_adjacent_sort_inputs(size_t n, size_t max_values,
                                                           datamunge_algorithms_AdjacentSortInputs* out) {
  if ((n && n - 1 > (size_t)INT_MAX) || n > SIZE_MAX / 4 || n > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "adjacent sort inputs: unrepresentable count");
  const size_t total = 4 * n;
  if (max_values && total > max_values)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "adjacent sort inputs: whole four-array quota exceeded");
  datamunge_algorithms_AdjacentSortInputs r;
  memset(&r, 0, sizeof r);
  int* block = (int*)datamunge_alloc((total ? total : 1) * sizeof(int));
  if (!block) return datamunge_error(DATAMUNGE_NO_MEMORY, "adjacent sort inputs: out of memory");
  r.ascending = block;
  r.descending = block + n;
  r.adjacent_inversion = block + 2 * n;
  r.last_minimum = block + 3 * n;
  r.count = n;
  for (size_t i = 0; i < n; ++i) {
    r.ascending[i] = r.adjacent_inversion[i] = (int)i;
    r.descending[i] = (int)(n - 1 - i);
    r.last_minimum[i] = i + 1 == n ? 0 : (int)(i + 1);
  }
  if (n >= 2) {
    const int x = r.adjacent_inversion[n / 2 - 1];
    r.adjacent_inversion[n / 2 - 1] = r.adjacent_inversion[n / 2];
    r.adjacent_inversion[n / 2] = x;
  }
  *out = r;
  return DATAMUNGE_OK;
}
