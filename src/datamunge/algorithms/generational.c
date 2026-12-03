/** @file generational.c
 *  @brief Shared checked young traversal, explicit full comparison and remembered-slot collection.
 */
#include <datamunge/algorithms/generational.h>

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_GenerationalWork Work;
typedef datamunge_algorithms_GenerationalEvent Event;
typedef datamunge_algorithms_ObjectGraph Graph;

void datamunge_algorithms_GenerationalRun_free(datamunge_algorithms_GenerationalRun* r) {
  if (!r) return;
  datamunge_free(r->promoted);
  datamunge_free(r->young_freed);
  datamunge_free(r->remembered_set);
  datamunge_free(r->full_reachable);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_YoungCollection_free(datamunge_algorithms_YoungCollection* c) {
  if (!c) return;
  datamunge_free(c->survivors);
  datamunge_free(c->freed);
  memset(c, 0, sizeof *c);
}

void datamunge_algorithms_GenerationalInput_free(datamunge_algorithms_GenerationalInput* g) {
  if (!g) return;
  datamunge_free(g->ref_offsets);
  datamunge_free(g->refs);
  datamunge_free(g->generations);
  memset(g, 0, sizeof *g);
}

void datamunge_algorithms_GenerationalPrepared_free(datamunge_algorithms_GenerationalPrepared* p) {
  if (!p) return;
  datamunge_free(p->young_ids);
  datamunge_free(p->young_index);
  datamunge_free(p->slot_sources);
  datamunge_free(p->slot_fields);
  memset(p, 0, sizeof *p);
}

const char* datamunge_algorithms_generational_event_label(datamunge_algorithms_GenerationalEventKind kind) {
  static const char* const labels[] = {"root",    "old_field", "remember",  "seed",      "mark",
                                       "visit",   "young_field", "promote", "free",      "full_root",
                                       "full_mark", "full_visit", "full_field"};
  return (unsigned)kind < sizeof labels / sizeof *labels ? labels[kind] : "";
}

/** @brief Allocation failure.  @return DATAMUNGE_NO_MEMORY. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "generational: out of memory"); }

/** @brief Checked counter increment.  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status increment(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "generational: counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Growable int vector. */
typedef struct Ints {
  int* data;       /**< Elements. */
  size_t size;     /**< Count. */
  size_t capacity; /**< Capacity. */
} Ints;

/** @brief Appends to @p v.  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status push(Ints* v, int x) {
  if (v->size == v->capacity) {
    const size_t cap = v->capacity ? 2 * v->capacity : 16;
    int* d = (int*)datamunge_realloc(v->data, cap * sizeof(int));
    if (!d) return no_memory();
    v->data = d;
    v->capacity = cap;
  }
  v->data[v->size++] = x;
  return DATAMUNGE_OK;
}

/** @brief Optional event recorder. */
typedef struct Recorder {
  Event* events;   /**< Events. */
  size_t size;     /**< Count. */
  size_t capacity; /**< Capacity. */
  size_t cap;      /**< Quota (0 disables). */
  bool on;         /**< Whether recording. */
} Recorder;

/** @brief Records one event when recording.  @return DATAMUNGE_OK or an error. */
static datamunge_status event(Recorder* t, datamunge_algorithms_GenerationalEventKind kind, int object, int target,
                              bool accepted, size_t stack) {
  if (!t || !t->on) return DATAMUNGE_OK;
  if (t->cap && t->size >= t->cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "generational: actual event cap");
  if (t->size == t->capacity) {
    const size_t cap = t->capacity ? 2 * t->capacity : 64;
    Event* e = (Event*)datamunge_realloc(t->events, cap * sizeof(Event));
    if (!e) return no_memory();
    t->events = e;
    t->capacity = cap;
  }
  Event* e = &t->events[t->size++];
  e->kind = kind;
  e->object = object;
  e->target = target;
  e->accepted = accepted;
  e->stack_size = stack;
  return DATAMUNGE_OK;
}

/** @brief Validates the graph and exact binary ages.  @return DATAMUNGE_OK or an error. */
static datamunge_status validate(const Graph* g, const int* gen, size_t gen_count, Work* work) {
  memset(work, 0, sizeof *work);
  DATAMUNGE_TRY(datamunge_algorithms_validate_object_graph(g, false, &work->validation));
  if (gen_count != (size_t)g->num_objects)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "generational: exact generation length required");
  for (size_t i = 0; i < gen_count; ++i) {
    if (gen[i] != 0 && gen[i] != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "generational: ages must be0 or1");
    DATAMUNGE_TRY(increment(&work->ages_checked));
  }
  return DATAMUNGE_OK;
}

/** @brief Builds ascending young ids and the dense inverse index.  @return DATAMUNGE_OK or NO_MEMORY. */
static datamunge_status tables(const int* gen, size_t n, int** ids, size_t* young_count, int** index) {
  *ids = (int*)datamunge_calloc(n, sizeof(int));
  *index = (int*)datamunge_calloc(n, sizeof(int));
  *young_count = 0;
  if (!*ids || !*index) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    (*index)[i] = -1;
    if (gen[i] == 0) {
      (*index)[i] = (int)*young_count;
      (*ids)[(*young_count)++] = (int)i;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Discovers young roots and old-to-young fields.  @return DATAMUNGE_OK or an error. */
static datamunge_status discover(const Graph* g, const int* index, Work* work, Ints* remembered, Recorder* t,
                                 Ints* seeds) {
  for (size_t k = 0; k < g->root_count; ++k) {
    const int r = g->roots[k];
    DATAMUNGE_TRY(increment(&work->root_checks));
    const bool young = index[r] >= 0;
    DATAMUNGE_TRY(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_ROOT, r, r, young, 0));
    if (young) {
      DATAMUNGE_TRY(push(seeds, r));
      DATAMUNGE_TRY(increment(&work->seed_candidates));
    }
  }
  for (int i = 0; i < g->num_objects; ++i) {
    DATAMUNGE_TRY(increment(&work->discovery_objects));
    if (index[i] < 0) {
      bool any = false;
      const datamunge_algorithms_ObjectGraphRow* row = &g->refs[i];
      for (size_t f = 0; f < row->count; ++f) {
        const int c = row->ids[f];
        DATAMUNGE_TRY(increment(&work->old_fields));
        const bool young = index[c] >= 0;
        DATAMUNGE_TRY(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_OLD_FIELD, i, c, young, 0));
        if (young) {
          DATAMUNGE_TRY(push(seeds, c));
          DATAMUNGE_TRY(increment(&work->seed_candidates));
          any = true;
        }
      }
      if (any) {
        DATAMUNGE_TRY(push(remembered, i));
        DATAMUNGE_TRY(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_REMEMBER, i, -1, true, 0));
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Marks seeds, runs the LIFO young traversal and classifies young ids.
 *  @return DATAMUNGE_OK or an error. */
static datamunge_status young(const Graph* g, const int* ids, size_t young_count, const int* index, const Ints* seeds,
                              Work* work, Recorder* t, Ints* survivors, Ints* freed) {
  datamunge_status s = DATAMUNGE_OK;
  char* marked = (char*)datamunge_calloc(young_count ? young_count : 1, 1);
  Ints stack = {NULL, 0, 0};
  if (!marked) return no_memory();
#define T(expr)                              \
  do {                                       \
    if ((s = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)
  for (size_t k = 0; k < seeds->size; ++k) {
    const int r = seeds->data[k];
    const size_t position = (size_t)index[r];
    T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_SEED, r, r, !marked[position], stack.size));
    if (!marked[position]) {
      marked[position] = 1;
      T(push(&stack, r));
      T(increment(&work->seed_marks));
      if (work->peak_young_stack < stack.size) work->peak_young_stack = stack.size;
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_MARK, r, r, true, stack.size));
    }
  }
  while (stack.size) {
    const int u = stack.data[--stack.size];
    T(increment(&work->young_objects));
    T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_VISIT, u, u, true, stack.size));
    const datamunge_algorithms_ObjectGraphRow* row = &g->refs[u];
    for (size_t f = 0; f < row->count; ++f) {
      const int c = row->ids[f];
      T(increment(&work->young_fields));
      const bool fresh = index[c] >= 0 && !marked[(size_t)index[c]];
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_YOUNG_FIELD, u, c, fresh, stack.size));
      if (fresh) {
        marked[(size_t)index[c]] = 1;
        T(push(&stack, c));
        if (work->peak_young_stack < stack.size) work->peak_young_stack = stack.size;
        T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_MARK, c, c, true, stack.size));
      }
    }
  }
  for (size_t k = 0; k < young_count; ++k) {
    T(increment(&work->classified_young));
    const int id = ids[k];
    if (marked[k]) {
      T(push(survivors, id));
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_PROMOTE, id, id, true, 0));
    } else {
      T(push(freed, id));
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FREE, id, id, false, 0));
    }
  }
done:
  datamunge_free(marked);
  datamunge_free(stack.data);
  return s;
}

/** @brief Full root-reachability comparison.  @return DATAMUNGE_OK or an error. */
static datamunge_status full(const Graph* g, Work* work, Recorder* t, char* marked) {
  datamunge_status s = DATAMUNGE_OK;
  Ints stack = {NULL, 0, 0};
  for (size_t k = 0; k < g->root_count; ++k) {
    const int r = g->roots[k];
    T(increment(&work->full_roots));
    T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_ROOT, r, r, !marked[r], stack.size));
    if (!marked[r]) {
      marked[r] = 1;
      T(push(&stack, r));
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_MARK, r, r, true, stack.size));
    }
  }
  while (stack.size) {
    const int u = stack.data[--stack.size];
    T(increment(&work->full_objects));
    T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_VISIT, u, u, true, stack.size));
    const datamunge_algorithms_ObjectGraphRow* row = &g->refs[u];
    for (size_t f = 0; f < row->count; ++f) {
      const int c = row->ids[f];
      T(increment(&work->full_fields));
      T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_FIELD, u, c, !marked[c], stack.size));
      if (!marked[c]) {
        marked[c] = 1;
        T(push(&stack, c));
        T(event(t, DATAMUNGE_ALGORITHMS_GENERATIONAL_FULL_MARK, c, c, true, stack.size));
      }
    }
  }
done:
  datamunge_free(stack.data);
  return s;
}

/** @brief The validated minor collection proper.  @return DATAMUNGE_OK or an error. */
static datamunge_status run(const Graph* g, const int* gen, size_t n, Work work, Recorder* t,
                            datamunge_algorithms_GenerationalRun* out) {
  datamunge_status s = DATAMUNGE_OK;
  int* ids = NULL;
  int* index = NULL;
  size_t young_count = 0;
  Ints seeds = {NULL, 0, 0}, remembered = {NULL, 0, 0}, survivors = {NULL, 0, 0}, freed = {NULL, 0, 0};
  T(tables(gen, n, &ids, &young_count, &index));
  T(discover(g, index, &work, &remembered, t, &seeds));
  T(young(g, ids, young_count, index, &seeds, &work, t, &survivors, &freed));
  out->num_objects = n;
  out->promoted = (char*)datamunge_calloc(n ? n : 1, 1);
  out->full_reachable = (char*)datamunge_calloc(n ? n : 1, 1);
  if (!out->promoted || !out->full_reachable) T(no_memory());
  work.dense_result_slots = n;
  for (size_t k = 0; k < survivors.size; ++k) out->promoted[survivors.data[k]] = 1;
  out->young_freed = freed.data;
  out->young_freed_count = freed.size;
  freed.data = NULL;
  out->remembered_set = remembered.data;
  out->remembered_count = remembered.size;
  remembered.data = NULL;
  out->minor_scanned = (int)work.young_objects;
  T(full(g, &work, t, out->full_reachable));
  out->full_scanned = 0;
  for (size_t i = 0; i < n; ++i) {
    T(increment(&work.full_result_slots));
    if (out->full_reachable[i]) ++out->full_scanned;
  }
  out->work = work;
done:
  datamunge_free(ids);
  datamunge_free(index);
  datamunge_free(seeds.data);
  datamunge_free(remembered.data);
  datamunge_free(survivors.data);
  datamunge_free(freed.data);
  return s;
}

datamunge_status datamunge_algorithms_minor_gc_run(const Graph* graph, const int* generations, size_t generation_count,
                                                  Event** events, size_t* event_count, size_t max_events,
                                                  datamunge_algorithms_GenerationalRun* out) {
  memset(out, 0, sizeof *out);
  if (events) {
    *events = NULL;
    *event_count = 0;
  }
  Work work;
  DATAMUNGE_TRY(validate(graph, generations, generation_count, &work));
  Recorder rec = {NULL, 0, 0, max_events, events != NULL};
  datamunge_algorithms_GenerationalRun r;
  memset(&r, 0, sizeof r);
  const datamunge_status s = run(graph, generations, generation_count, work, &rec, &r);
  if (s != DATAMUNGE_OK) {
    datamunge_free(rec.events);
    datamunge_algorithms_GenerationalRun_free(&r);
    return s;
  }
  if (events) {
    *events = rec.events;
    *event_count = rec.size;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_generational_chain_example(size_t old_count, size_t unreachable_young,
                                                                size_t max_objects,
                                                                datamunge_algorithms_GenerationalInput* out) {
  memset(out, 0, sizeof *out);
  if (!old_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "generational: old chain must be nonempty");
  const size_t limit = (size_t)INT_MAX;
  if (old_count > limit - 2 || unreachable_young > limit - 2 - old_count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "generational: dense object id capacity");
  const size_t count = old_count + 2 + unreachable_young;
  if (max_objects && count > max_objects)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "generational: complete object quota");
  datamunge_algorithms_GenerationalInput g;
  memset(&g, 0, sizeof g);
  g.num_objects = (int)count;
  g.ref_offsets = (size_t*)datamunge_calloc(count + 1, sizeof(size_t));
  g.refs = (int*)datamunge_calloc(old_count, sizeof(int));
  g.generations = (int*)datamunge_calloc(count, sizeof(int));
  if (!g.ref_offsets || !g.refs || !g.generations) {
    datamunge_algorithms_GenerationalInput_free(&g);
    return no_memory();
  }
  for (size_t i = 0; i < old_count; ++i) {
    g.generations[i] = 1;
    g.refs[i] = (int)(i + 1 < old_count ? i + 1 : old_count + 1);
    g.ref_offsets[i + 1] = i + 1;
  }
  for (size_t i = old_count; i < count; ++i) g.ref_offsets[i + 1] = old_count;
  g.roots[0] = 0;
  g.roots[1] = (int)old_count;
  *out = g;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_generational_prepare(const Graph* graph, const int* generations,
                                                          size_t generation_count,
                                                          datamunge_algorithms_GenerationalPrepared* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_GenerationalPrepared p;
  memset(&p, 0, sizeof p);
  DATAMUNGE_TRY(validate(graph, generations, generation_count, &p.work));
  datamunge_status s = tables(generations, generation_count, &p.young_ids, &p.young_count, &p.young_index);
  size_t capacity = 0;
  for (int i = 0; s == DATAMUNGE_OK && i < graph->num_objects; ++i) {
    if ((s = increment(&p.work.discovery_objects)) != DATAMUNGE_OK) break;
    if (p.young_index[i] >= 0) continue;
    const datamunge_algorithms_ObjectGraphRow* row = &graph->refs[i];
    for (size_t k = 0; k < row->count; ++k) {
      if ((s = increment(&p.work.old_fields)) != DATAMUNGE_OK) break;
      if (p.young_index[row->ids[k]] < 0) continue;
      if (p.slot_count == capacity) {
        const size_t cap = capacity ? 2 * capacity : 16;
        int* src = (int*)datamunge_realloc(p.slot_sources, cap * sizeof(int));
        if (src) p.slot_sources = src;
        size_t* fld = src ? (size_t*)datamunge_realloc(p.slot_fields, cap * sizeof(size_t)) : NULL;
        if (!fld) {
          s = no_memory();
          break;
        }
        p.slot_fields = fld;
        capacity = cap;
      }
      p.slot_sources[p.slot_count] = i;
      p.slot_fields[p.slot_count++] = k;
    }
  }
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_GenerationalPrepared_free(&p);
    return s;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_generational_collect(const Graph* graph, const int* young_ids, size_t young_count,
                                                          const int* young_index, const int* slot_sources,
                                                          const size_t* slot_fields, size_t slot_count,
                                                          datamunge_algorithms_YoungCollection* out) {
  memset(out, 0, sizeof *out);
  datamunge_status s = DATAMUNGE_OK;
  Work work;
  memset(&work, 0, sizeof work);
  Ints seeds = {NULL, 0, 0}, survivors = {NULL, 0, 0}, freed = {NULL, 0, 0};
  for (size_t k = 0; k < graph->root_count; ++k) {
    const int r = graph->roots[k];
    T(increment(&work.root_checks));
    if (young_index[r] >= 0) {
      T(push(&seeds, r));
      T(increment(&work.seed_candidates));
    }
  }
  for (size_t k = 0; k < slot_count; ++k) {
    T(increment(&work.remembered_fields));
    T(push(&seeds, graph->refs[slot_sources[k]].ids[slot_fields[k]]));
    T(increment(&work.seed_candidates));
  }
  T(young(graph, young_ids, young_count, young_index, &seeds, &work, NULL, &survivors, &freed));
  out->survivors = survivors.data;
  out->survivor_count = survivors.size;
  out->freed = freed.data;
  out->freed_count = freed.size;
  survivors.data = freed.data = NULL;
  out->work = work;
done:
  datamunge_free(seeds.data);
  datamunge_free(survivors.data);
  datamunge_free(freed.data);
  return s;
}
