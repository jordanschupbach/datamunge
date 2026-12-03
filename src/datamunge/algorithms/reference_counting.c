/** @file reference_counting.c
 *  @brief Checked count initialization and LIFO reclamation (reference_counting.h). */
#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/algorithms/reference_counting.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_RefCountRun Run;
typedef datamunge_algorithms_RefCountEvent Event;
typedef datamunge_algorithms_RefCountOptions Options;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "reference counting: out of memory"); }

datamunge_algorithms_RefCountOptions datamunge_algorithms_reference_counting_default_options(void) {
  Options o;
  o.max_objects = 1000000;
  o.max_operations = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_RefCountRun_free(Run* r) {
  if (!r) return;
  datamunge_free(r->result.refcount);
  datamunge_free(r->result.freed);
  datamunge_free(r->result.leaked);
  datamunge_free(r->final_counts);
  datamunge_free(r->freed_order);
  datamunge_free(r->events);
  memset(r, 0, sizeof(*r));
}

void datamunge_algorithms_RefCountChain_free(datamunge_algorithms_RefCountChain* c) {
  if (!c) return;
  datamunge_free(c->rows);
  datamunge_free(c->ids);
  memset(c, 0, sizeof(*c));
}

typedef struct State {
  Run* out;
  const Options* o;
  bool capture;
  size_t events_cap;
} State;

static datamunge_status tick(State* s) {
  if (s->out->operations == SIZE_MAX || (s->o->max_operations && s->out->operations >= s->o->max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reference counting: work policy");
  ++s->out->operations;
  return DATAMUNGE_OK;
}

static datamunge_status admit(const State* s) {
  if (s->capture && s->o->max_trace_entries && s->out->event_count >= s->o->max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reference counting: history policy");
  return DATAMUNGE_OK;
}

static datamunge_status record(State* s, datamunge_algorithms_RefCountEventKind kind, int source, int target,
                               int before, int after, size_t pending) {
  Run* r = s->out;
  if (!s->capture) return DATAMUNGE_OK;
  if (r->event_count == s->events_cap) {
    const size_t next = s->events_cap ? s->events_cap * 2 : 16;
    void* p = datamunge_realloc(r->events, next * sizeof(Event));
    if (!p) return no_memory();
    r->events = (Event*)p;
    s->events_cap = next;
  }
  r->events[r->event_count].kind = kind;
  r->events[r->event_count].source = source;
  r->events[r->event_count].target = target;
  r->events[r->event_count].before = before;
  r->events[r->event_count].after = after;
  r->events[r->event_count].pending = pending;
  ++r->event_count;
  return DATAMUNGE_OK;
}

static datamunge_status increment(State* s, int* counts, int source, int target,
                                  datamunge_algorithms_RefCountEventKind kind) {
  int before;
  DATAMUNGE_TRY(tick(s));
  DATAMUNGE_TRY(admit(s));
  before = counts[target];
  if (before == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reference counting: count capacity");
  ++counts[target];
  ++s->out->increments;
  return record(s, kind, source, target, before, counts[target], 0);
}

static datamunge_status solve(const datamunge_algorithms_ObjectGraph* g, State* s, int* counts, int* pending) {
  Run* out = s->out;
  datamunge_algorithms_RefCountResult* r = &out->result;
  const int n = g->num_objects;
  size_t top = 0, k;
  int i;
  char* live = NULL;
  for (k = 0; k < g->root_count; ++k)
    DATAMUNGE_TRY(increment(s, counts, -1, g->roots[k], DATAMUNGE_ALGORITHMS_REFCOUNT_ROOT));
  for (i = 0; i < n; ++i)
    for (k = 0; k < g->refs[i].count; ++k)
      DATAMUNGE_TRY(increment(s, counts, i, g->refs[i].ids[k], DATAMUNGE_ALGORITHMS_REFCOUNT_FIELD));
  if (r->object_count) memcpy(r->refcount, counts, r->object_count * sizeof(int));
  for (i = 0; i < n; ++i) {
    DATAMUNGE_TRY(tick(s));
    if (counts[i] == 0) pending[top++] = i;
  }
  while (top) {
    int object;
    const datamunge_algorithms_ObjectGraphRow* row;
    DATAMUNGE_TRY(tick(s));
    object = pending[--top];
    if (r->freed[object]) continue;
    DATAMUNGE_TRY(admit(s));
    r->freed[object] = 1;
    out->freed_order[out->freed_count++] = object;
    DATAMUNGE_TRY(record(s, DATAMUNGE_ALGORITHMS_REFCOUNT_FREE, object, object, counts[object], counts[object], top));
    row = &g->refs[object];
    for (k = 0; k < row->count; ++k) {
      const int child = row->ids[k];
      int before;
      DATAMUNGE_TRY(tick(s));
      DATAMUNGE_TRY(admit(s));
      before = counts[child];
      if (before <= 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "reference counting: inconsistent release");
      --counts[child];
      ++out->decrements;
      if (counts[child] == 0 && !r->freed[child]) pending[top++] = child;
      DATAMUNGE_TRY(record(s, DATAMUNGE_ALGORITHMS_REFCOUNT_RELEASE, object, child, before, counts[child], top));
    }
  }
  DATAMUNGE_TRY(datamunge_algorithms_reachable_from_roots(g, &live));
  {
    datamunge_status st = DATAMUNGE_OK;
    for (i = 0; i < n; ++i) {
      if ((st = tick(s)) != DATAMUNGE_OK) break;
      if (!live[i] && !r->freed[i]) r->leaked[r->leaked_count++] = i;
    }
    datamunge_free(live);
    return st;
  }
}

datamunge_status datamunge_algorithms_reference_counting_run(const datamunge_algorithms_ObjectGraph* g,
                                                             const Options* options, bool capture, Run* out) {
  datamunge_algorithms_ObjectGraphWork work;
  const Options defaults = datamunge_algorithms_reference_counting_default_options();
  State s;
  size_t n;
  int* pending;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  if (!options) options = &defaults;
  DATAMUNGE_TRY(datamunge_algorithms_validate_object_graph(g, false, &work));
  n = (size_t)g->num_objects;
  if (options->max_objects && n > options->max_objects)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reference counting: input policy");
  if (n) {
    /* each object is pushed at most once: initial zeros are never decremented, later pushes need a
       positive count to reach zero */
    out->final_counts = (int*)datamunge_alloc(n * sizeof(int));
    out->result.refcount = (int*)datamunge_alloc(n * sizeof(int));
    out->result.freed = (char*)datamunge_alloc(n);
    out->result.leaked = (int*)datamunge_alloc(n * sizeof(int));
    out->freed_order = (int*)datamunge_alloc(n * sizeof(int));
    pending = (int*)datamunge_alloc(n * sizeof(int));
    if (!out->final_counts || !out->result.refcount || !out->result.freed || !out->result.leaked ||
        !out->freed_order || !pending) {
      datamunge_free(pending);
      datamunge_algorithms_RefCountRun_free(out);
      return no_memory();
    }
    memset(out->final_counts, 0, n * sizeof(int));
    memset(out->result.freed, 0, n);
  } else {
    pending = NULL;
  }
  out->result.object_count = n;
  memset(&s, 0, sizeof s);
  s.out = out;
  s.o = options;
  s.capture = capture;
  st = solve(g, &s, out->final_counts, pending);
  datamunge_free(pending);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RefCountRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_reference_count_chain(size_t n, bool rooted, size_t max_objects,
                                                            datamunge_algorithms_RefCountChain* out) {
  size_t i;
  memset(out, 0, sizeof(*out));
  if (n > (size_t)INT_MAX || (max_objects && n > max_objects))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reference_count_chain: input policy");
  out->graph.num_objects = (int)n;
  if (!n) return DATAMUNGE_OK;
  out->rows = (datamunge_algorithms_ObjectGraphRow*)datamunge_alloc(n * sizeof(datamunge_algorithms_ObjectGraphRow));
  out->ids = (int*)datamunge_alloc(n * sizeof(int)); /* n - 1 fields + 1 root */
  if (!out->rows || !out->ids) {
    datamunge_algorithms_RefCountChain_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "reference_count_chain: out of memory");
  }
  for (i = 0; i < n; ++i) {
    out->rows[i].ids = i + 1 < n ? out->ids + i : NULL;
    out->rows[i].count = i + 1 < n ? 1 : 0;
    if (i + 1 < n) out->ids[i] = (int)(i + 1);
  }
  out->ids[n - 1] = 0;
  out->graph.refs = out->rows;
  out->graph.row_count = n;
  out->graph.roots = rooted ? out->ids + (n - 1) : NULL;
  out->graph.root_count = rooted ? 1 : 0;
  return DATAMUNGE_OK;
}
