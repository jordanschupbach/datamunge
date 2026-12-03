/** @file cheney.c
 *  @brief Checked breadth-first object evacuation, rewritten references and scan/free events.
 */
#include <datamunge/algorithms/cheney.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_CheneyCopy Copy;
typedef datamunge_algorithms_CheneyEvent Event;

void datamunge_algorithms_CheneyCopy_free(Copy* c) {
  if (!c) return;
  datamunge_free(c->to_space_order);
  datamunge_free(c->forwarding);
  datamunge_free(c->heap_ref_offsets);
  datamunge_free(c->heap_refs);
  datamunge_free(c->heap_roots);
  datamunge_free(c->heap_sizes);
  datamunge_free(c->offsets);
  memset(c, 0, sizeof *c);
}

/** @brief Checked counter increment.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cheney: work counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Evacuation state. */
typedef struct State {
  const datamunge_algorithms_ObjectGraph* g; /**< Graph. */
  bool materialize;  /**< Build the heap. */
  size_t capacity;   /**< To-space capacity. */
  Copy* r;           /**< Result being built. */
  Event* events;     /**< Events, or NULL. */
  size_t event_count; /**< Number of events. */
  size_t max_events; /**< Event cap. */
} State;

/** @brief Event budget check.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status check_event(const State* s) {
  if (s->events && s->max_events && s->event_count == s->max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cheney: event budget exhausted");
  return DATAMUNGE_OK;
}

/** @brief Forwards @p old.  @param destination Receives the slot.  @return DATAMUNGE_OK or an error. */
static datamunge_status forward(State* s, int old, datamunge_algorithms_CheneyPhase phase, int source, size_t field,
                                size_t scan, int* destination) {
  DATAMUNGE_TRY(check_event(s));
  Copy* r = s->r;
  const size_t before = r->copy_count, units_before = r->used_units;
  int dest = r->forwarding[old];
  const bool fresh = dest < 0;
  if (fresh) {
    size_t size = 1;
    if (s->materialize) {
      int sz = 0;
      DATAMUNGE_TRY(datamunge_algorithms_object_size(s->g->num_objects, s->g->sizes, s->g->size_count, old, &sz));
      size = (size_t)sz;
    }
    if (size > s->capacity - r->used_units)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cheney: survivor size exceeds to-space capacity");
    dest = (int)r->copy_count;
    r->to_space_order[r->copy_count++] = old;
    if (s->materialize) {
      r->heap_sizes[r->heap_num_objects] = (int)size;
      r->offsets[r->heap_num_objects] = r->used_units;
      ++r->heap_num_objects;
    }
    r->used_units += size;
    r->forwarding[old] = dest;
    DATAMUNGE_TRY(increment(&r->work.copies));
  } else {
    DATAMUNGE_TRY(increment(&r->work.reuses));
  }
  if (phase == DATAMUNGE_ALGORITHMS_CHENEY_ROOT)
    DATAMUNGE_TRY(increment(&r->work.root_probes));
  else
    DATAMUNGE_TRY(increment(&r->work.reference_probes));
  if (s->events) {
    Event* e = &s->events[s->event_count++];
    e->phase = phase;
    e->source = source;
    e->field = field;
    e->target = old;
    e->destination = dest;
    e->copied = fresh;
    e->scan = scan;
    e->free_before = before;
    e->free_after = r->copy_count;
    e->used_before = units_before;
    e->used_after = r->used_units;
  }
  *destination = dest;
  return DATAMUNGE_OK;
}

/** @brief The evacuation proper.  @return DATAMUNGE_OK or an error. */
static datamunge_status run(State* s) {
  const datamunge_algorithms_ObjectGraph* g = s->g;
  Copy* r = s->r;
  const size_t n = (size_t)g->num_objects;
  size_t total_refs = 0;
  for (size_t i = 0; i < g->row_count; ++i) total_refs += g->refs[i].count;
  r->forwarding = (int*)datamunge_calloc(n, sizeof(int));
  r->to_space_order = (int*)datamunge_calloc(n, sizeof(int));
  if (!r->forwarding || !r->to_space_order) return datamunge_error(DATAMUNGE_NO_MEMORY, "cheney: out of memory");
  r->forwarding_count = n;
  for (size_t i = 0; i < n; ++i) r->forwarding[i] = -1;
  if (s->materialize) {
    r->heap_ref_offsets = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
    r->heap_refs = (int*)datamunge_calloc(total_refs, sizeof(int));
    r->heap_roots = (int*)datamunge_calloc(g->root_count, sizeof(int));
    r->heap_sizes = (int*)datamunge_calloc(n, sizeof(int));
    r->offsets = (size_t*)datamunge_calloc(n, sizeof(size_t));
    if (!r->heap_ref_offsets || !r->heap_refs || !r->heap_roots || !r->heap_sizes || !r->offsets)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cheney: out of memory");
  }
  for (size_t field = 0; field < g->root_count; ++field) {
    int dest = 0;
    DATAMUNGE_TRY(forward(s, g->roots[field], DATAMUNGE_ALGORITHMS_CHENEY_ROOT, -1, field, 0, &dest));
    if (s->materialize) r->heap_roots[r->heap_root_count++] = dest;
  }
  size_t refs_written = 0;
  for (size_t scan = 0; scan < r->copy_count; ++scan) {
    const int old = r->to_space_order[scan];
    const size_t free_before = r->copy_count, units_before = r->used_units;
    if (s->materialize) r->heap_ref_offsets[scan] = refs_written;
    const datamunge_algorithms_ObjectGraphRow* row = &g->refs[old];
    for (size_t field = 0; field < row->count; ++field) {
      int dest = 0;
      DATAMUNGE_TRY(forward(s, row->ids[field], DATAMUNGE_ALGORITHMS_CHENEY_REFERENCE, old, field, scan, &dest));
      if (s->materialize) r->heap_refs[refs_written++] = dest;
    }
    if (s->materialize) r->heap_ref_offsets[scan + 1] = refs_written;
    DATAMUNGE_TRY(check_event(s));
    DATAMUNGE_TRY(increment(&r->work.scans));
    if (s->events) {
      Event* e = &s->events[s->event_count++];
      e->phase = DATAMUNGE_ALGORITHMS_CHENEY_SCAN;
      e->source = old;
      e->field = 0;
      e->target = old;
      e->destination = (int)scan;
      e->copied = false;
      e->scan = scan;
      e->free_before = free_before;
      e->free_after = r->copy_count;
      e->used_before = units_before;
      e->used_after = r->used_units;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cheney_run(const datamunge_algorithms_ObjectGraph* graph, bool materialize,
                                                size_t capacity, Event** events, size_t* event_count,
                                                size_t max_events, Copy* out) {
  memset(out, 0, sizeof *out);
  if (events) {
    *events = NULL;
    *event_count = 0;
  }
  Copy r;
  memset(&r, 0, sizeof r);
  DATAMUNGE_TRY(datamunge_algorithms_validate_object_graph(graph, materialize, &r.work.validation));
  State s;
  s.g = graph;
  s.materialize = materialize;
  s.capacity = capacity;
  s.r = &r;
  s.events = NULL;
  s.event_count = 0;
  s.max_events = max_events;
  if (events) {
    /* Every root, every field of a scanned object and every scan emits at most one event. */
    size_t bound = graph->root_count + (size_t)graph->num_objects;
    for (size_t i = 0; i < graph->row_count; ++i) bound += graph->refs[i].count;
    s.events = (Event*)datamunge_calloc(bound, sizeof(Event));
    if (!s.events) return datamunge_error(DATAMUNGE_NO_MEMORY, "cheney: out of memory");
  }
  const datamunge_status st = run(&s);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.events);
    datamunge_algorithms_CheneyCopy_free(&r);
    return st;
  }
  if (events) {
    *events = s.events;
    *event_count = s.event_count;
  }
  *out = r;
  return DATAMUNGE_OK;
}
