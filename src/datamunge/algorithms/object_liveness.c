/** @file object_liveness.c
 *  @brief Complete-guarded mark-on-push traversal with root/pop/reference records (object_liveness.h). */
#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_ObjectLivenessAnalysis Analysis;
typedef datamunge_algorithms_ObjectLivenessTrace Trace;
typedef datamunge_algorithms_ObjectMarkEvent Event;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Object liveness: out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Object liveness: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status admit(Trace* trace, size_t amount, size_t quota) {
  if (!trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(add(trace->captured_entries, amount, &trace->captured_entries));
  if (quota && trace->captured_entries > quota)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Object liveness: capture quota");
  return DATAMUNGE_OK;
}

typedef struct State {
  const datamunge_algorithms_ObjectGraph* graph;
  Analysis* out;
  Trace* trace;
  size_t quota, events_cap;
  int* stack;
  size_t top;
} State;

static datamunge_status record(State* s, Event e) {
  Trace* t = s->trace;
  DATAMUNGE_TRY(admit(t, 1, s->quota));
  if (t->event_count == s->events_cap) {
    const size_t next = s->events_cap ? s->events_cap * 2 : 16;
    void* p = datamunge_realloc(t->events, next * sizeof(Event));
    if (!p) return no_memory();
    t->events = (Event*)p;
    s->events_cap = next;
  }
  t->events[t->event_count++] = e;
  return DATAMUNGE_OK;
}

static datamunge_status visit(State* s, datamunge_algorithms_ObjectMarkEventKind kind, int object, int parent,
                              size_t slot) {
  const size_t before = s->top;
  const bool marked = s->out->marked[object] != 0;
  if (!marked) {
    s->out->marked[object] = 1;
    ++s->out->work.marks;
    s->stack[s->top++] = object;
    ++s->out->work.pushes;
    if (s->top > s->out->work.maximum_stack) s->out->work.maximum_stack = s->top;
  }
  if (s->trace) {
    Event e;
    e.kind = kind;
    e.object = object;
    e.parent = parent;
    e.slot = slot;
    e.already_marked = marked;
    e.pushed = !marked;
    e.stack_before = before;
    e.stack_after = s->top;
    return record(s, e);
  }
  return DATAMUNGE_OK;
}

static datamunge_status traverse(State* s) {
  const datamunge_algorithms_ObjectGraph* g = s->graph;
  Analysis* out = s->out;
  size_t slot;
  for (slot = 0; slot < g->root_count; ++slot) {
    ++out->work.roots;
    DATAMUNGE_TRY(visit(s, DATAMUNGE_ALGORITHMS_OBJECT_MARK_ROOT, g->roots[slot], -1, slot));
  }
  while (s->top) {
    const size_t before = s->top;
    const int object = s->stack[--s->top];
    const datamunge_algorithms_ObjectGraphRow* row = &g->refs[object];
    ++out->work.pops;
    if (s->trace) {
      Event e;
      e.kind = DATAMUNGE_ALGORITHMS_OBJECT_MARK_POP;
      e.object = object;
      e.parent = -1;
      e.slot = SIZE_MAX;
      e.already_marked = true;
      e.pushed = false;
      e.stack_before = before;
      e.stack_after = s->top;
      DATAMUNGE_TRY(record(s, e));
    }
    for (slot = 0; slot < row->count; ++slot) {
      ++out->work.references;
      DATAMUNGE_TRY(visit(s, DATAMUNGE_ALGORITHMS_OBJECT_MARK_REFERENCE, row->ids[slot], object, slot));
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status produce(const datamunge_algorithms_ObjectGraph* g, Analysis* out, Trace* trace,
                                size_t quota) {
  State s;
  size_t n;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(datamunge_algorithms_validate_object_graph(g, false, &out->work.validation));
  n = (size_t)g->num_objects;
  if (trace) {
    size_t a = 0, b = 0, base = 0;
    DATAMUNGE_TRY(add(n, n, &a));
    DATAMUNGE_TRY(add(a, out->work.validation.references, &a));
    DATAMUNGE_TRY(add(g->root_count, g->size_count, &b));
    DATAMUNGE_TRY(add(a, b, &base));
    DATAMUNGE_TRY(admit(trace, base, quota));
  }
  memset(&s, 0, sizeof s);
  s.graph = g;
  s.out = out;
  s.trace = trace;
  s.quota = quota;
  if (n) {
    out->marked = (char*)datamunge_alloc(n);
    s.stack = (int*)datamunge_alloc(n * sizeof(int));
    if (!out->marked || !s.stack) {
      datamunge_free(s.stack);
      datamunge_algorithms_ObjectLivenessAnalysis_free(out);
      return no_memory();
    }
    memset(out->marked, 0, n);
  }
  out->marked_size = n;
  out->work.initialized = n;
  st = traverse(&s);
  datamunge_free(s.stack);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ObjectLivenessAnalysis_free(out);
  return st;
}

void datamunge_algorithms_ObjectLivenessAnalysis_free(Analysis* a) {
  if (!a) return;
  datamunge_free(a->marked);
  a->marked = NULL;
  a->marked_size = 0;
}

void datamunge_algorithms_ObjectLivenessTrace_free(Trace* t) {
  if (!t) return;
  datamunge_free(t->events);
  t->events = NULL;
  t->event_count = 0;
  datamunge_algorithms_ObjectLivenessAnalysis_free(&t->analysis);
}

datamunge_status datamunge_algorithms_object_liveness_analyze(const datamunge_algorithms_ObjectGraph* g, Analysis* out) {
  return produce(g, out, NULL, 0);
}

datamunge_status datamunge_algorithms_object_liveness_trace(const datamunge_algorithms_ObjectGraph* g, size_t max_entries,
                                                            Trace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = produce(g, &out->analysis, out, max_entries);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ObjectLivenessTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_reachable_from_roots(const datamunge_algorithms_ObjectGraph* g, char** marked) {
  Analysis a;
  *marked = NULL;
  DATAMUNGE_TRY(produce(g, &a, NULL, 0));
  *marked = a.marked;
  return DATAMUNGE_OK;
}
