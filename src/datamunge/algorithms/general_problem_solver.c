/** @file general_problem_solver.c
 *  @brief Explicit-stack depth-first planner with a best-depth hash map, events and certificates.
 */
#include <datamunge/algorithms/general_problem_solver.h>
#include <datamunge/base/alloc.h>

#include <stdio.h>
#include <string.h>

typedef datamunge_algorithms_PlanningAction gps_action;
typedef datamunge_algorithms_PlanningEvent gps_event;

/** @brief Size of the C++ PlanningEvent (for vector::max_size()). */
#define GPS_CXX_EVENT_SIZE (sizeof(int) * 2 + 2 * sizeof(uint64_t) + 3 * sizeof(size_t) + 8)

static datamunge_status gps_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "planning: out of memory"); }

static datamunge_status gps_increment(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "planning: actual counter overflow");
  ++*count;
  return DATAMUNGE_OK;
}

/* ---- uint64 -> size_t open-addressing map ---- */

typedef struct gps_map {
  uint64_t* keys;
  size_t* values;
  unsigned char* used;
  size_t cap, size;
} gps_map;

static size_t gps_hash(uint64_t x) {
  x ^= x >> 33;
  x *= 0xff51afd7ed558ccdULL;
  x ^= x >> 33;
  x *= 0xc4ceb9fe1a85ec53ULL;
  x ^= x >> 33;
  return (size_t)x;
}

static void gps_map_free(gps_map* m) {
  datamunge_free(m->keys);
  datamunge_free(m->values);
  datamunge_free(m->used);
  memset(m, 0, sizeof *m);
}

/** @brief Slot of @p key, or of the empty slot where it belongs. */
static size_t gps_map_slot(const gps_map* m, uint64_t key) {
  size_t i = gps_hash(key) & (m->cap - 1);
  while (m->used[i] && m->keys[i] != key) i = (i + 1) & (m->cap - 1);
  return i;
}

static datamunge_status gps_map_grow(gps_map* m) {
  const size_t cap = m->cap ? m->cap * 2 : 64;
  if (cap > SIZE_MAX / sizeof(uint64_t)) return gps_oom();
  gps_map n;
  n.keys = (uint64_t*)datamunge_alloc(cap * sizeof(uint64_t));
  n.values = (size_t*)datamunge_alloc(cap * sizeof(size_t));
  n.used = (unsigned char*)datamunge_calloc(cap, 1);
  n.cap = cap;
  n.size = m->size;
  if (!n.keys || !n.values || !n.used) {
    gps_map_free(&n);
    return gps_oom();
  }
  for (size_t i = 0; i < m->cap; ++i)
    if (m->used[i]) {
      const size_t j = gps_map_slot(&n, m->keys[i]);
      n.used[j] = 1;
      n.keys[j] = m->keys[i];
      n.values[j] = m->values[i];
    }
  gps_map_free(m);
  *m = n;
  return DATAMUNGE_OK;
}

/* ---- search ---- */

typedef struct gps_frame {
  uint64_t state;
  size_t depth;
  size_t next_action;
  bool entered;
  size_t incoming;
} gps_frame;

typedef struct gps_search {
  gps_frame* stack;
  size_t stack_count, stack_cap;
  size_t* path;
  size_t path_count, path_cap;
  datamunge_algorithms_PlanningRun* run;
  datamunge_algorithms_PlanningTrace* trace;
  size_t event_cap, cap;
} gps_search;

static datamunge_status gps_grow(void** p, size_t* cap, size_t need, size_t size) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 16;
  if (next < need) next = need;
  if (next > SIZE_MAX / size) return gps_oom();
  void* q = datamunge_realloc(*p, next * size);
  if (!q) return gps_oom();
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

static gps_event gps_event_at(datamunge_algorithms_PlanningEventKind kind, uint64_t state, size_t depth) {
  gps_event e;
  memset(&e, 0, sizeof e);
  e.kind = kind;
  e.state = e.next_state = state;
  e.depth = depth;
  e.action_index = DATAMUNGE_ALGORITHMS_PLANNING_NO_ACTION;
  return e;
}

static datamunge_status gps_capture(gps_search* s, gps_event e) {
  datamunge_algorithms_PlanningTrace* t = s->trace;
  if (!t) return DATAMUNGE_OK;
  if ((s->cap && t->event_count >= s->cap) || t->event_count == (size_t)PTRDIFF_MAX / GPS_CXX_EVENT_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "planning: actual event cap or capacity");
  DATAMUNGE_TRY(gps_grow((void**)&t->events, &s->event_cap, t->event_count + 1, sizeof(gps_event)));
  t->events[t->event_count++] = e;
  return DATAMUNGE_OK;
}

static datamunge_status gps_failed_child(gps_search* s) {
  const size_t incoming = s->stack[s->stack_count - 1].incoming;
  --s->stack_count;
  if (!s->stack_count) return DATAMUNGE_OK;
  --s->path_count;
  DATAMUNGE_TRY(gps_increment(&s->run->work.backtracks));
  const gps_frame* top = &s->stack[s->stack_count - 1];
  gps_event e = gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_BACKTRACK, top->state, top->depth);
  e.action_index = incoming;
  return gps_capture(s, e);
}

static datamunge_status gps_execute(uint64_t initial, uint64_t goals, const gps_action* actions, size_t count,
                                    size_t max_steps, gps_search* s, gps_map* best) {
  datamunge_algorithms_PlanningRun* out = s->run;
  DATAMUNGE_TRY(gps_grow((void**)&s->stack, &s->stack_cap, 1, sizeof(gps_frame)));
  s->stack[0].state = initial;
  s->stack[0].depth = 0;
  s->stack[0].next_action = 0;
  s->stack[0].entered = false;
  s->stack[0].incoming = DATAMUNGE_ALGORITHMS_PLANNING_NO_ACTION;
  s->stack_count = 1;
  out->work.peak_stack = 1;
  while (s->stack_count) {
    gps_frame* frame = &s->stack[s->stack_count - 1];
    if (!frame->entered) {
      DATAMUNGE_TRY(gps_increment(&out->work.visits));
      DATAMUNGE_TRY(gps_capture(s, gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_VISIT, frame->state, frame->depth)));
      if ((frame->state & goals) == goals) {
        DATAMUNGE_TRY(gps_capture(s, gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_GOAL, frame->state, frame->depth)));
        out->found = true;
        out->final_state = frame->state;
        for (size_t i = s->stack_count - 1; i > 0; --i) {
          gps_event e = gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_FINISH, s->stack[i - 1].state, s->stack[i - 1].depth);
          e.action_index = s->stack[i].incoming;
          DATAMUNGE_TRY(gps_capture(s, e));
        }
        return DATAMUNGE_OK;
      }
      if (frame->depth == max_steps) {
        DATAMUNGE_TRY(gps_increment(&out->work.depth_cutoffs));
        DATAMUNGE_TRY(gps_capture(s, gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_CUTOFF, frame->state, frame->depth)));
        DATAMUNGE_TRY(gps_failed_child(s));
        continue;
      }
      if (best->size + 1 > best->cap / 2) DATAMUNGE_TRY(gps_map_grow(best));
      const size_t slot = gps_map_slot(best, frame->state);
      if (best->used[slot]) {
        const size_t prev = best->values[slot];
        gps_event e = gps_event_at(prev <= frame->depth ? DATAMUNGE_ALGORITHMS_PLANNING_REPEAT
                                                        : DATAMUNGE_ALGORITHMS_PLANNING_REOPEN,
                                   frame->state, frame->depth);
        e.has_previous_depth = true;
        e.previous_depth = prev;
        if (prev <= frame->depth) {
          DATAMUNGE_TRY(gps_increment(&out->work.repeat_prunes));
          DATAMUNGE_TRY(gps_capture(s, e));
          DATAMUNGE_TRY(gps_failed_child(s));
          continue;
        }
        DATAMUNGE_TRY(gps_increment(&out->work.reopenings));
        DATAMUNGE_TRY(gps_capture(s, e));
        best->values[slot] = frame->depth;
      } else {
        best->used[slot] = 1;
        best->keys[slot] = frame->state;
        best->values[slot] = frame->depth;
        ++best->size;
        DATAMUNGE_TRY(gps_increment(&out->work.distinct_states));
      }
      DATAMUNGE_TRY(gps_increment(&out->work.expanded));
      frame->entered = true;
    }
    if (frame->next_action == count) {
      DATAMUNGE_TRY(gps_capture(s, gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_EXHAUSTED, frame->state, frame->depth)));
      DATAMUNGE_TRY(gps_failed_child(s));
      continue;
    }
    const size_t index = frame->next_action++;
    const gps_action* action = &actions[index];
    DATAMUNGE_TRY(gps_increment(&out->work.operator_checks));
    gps_event e = gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_TEST, frame->state, frame->depth);
    e.action_index = index;
    e.applicable = (frame->state & action->require) == action->require;
    DATAMUNGE_TRY(gps_capture(s, e));
    if (!e.applicable) continue;
    DATAMUNGE_TRY(gps_increment(&out->work.applicable));
    e = gps_event_at(DATAMUNGE_ALGORITHMS_PLANNING_APPLY, frame->state, frame->depth);
    e.action_index = index;
    e.next_state = (frame->state & ~action->remove) | action->add;
    DATAMUNGE_TRY(gps_capture(s, e));
    DATAMUNGE_TRY(gps_grow((void**)&s->path, &s->path_cap, s->path_count + 1, sizeof(size_t)));
    s->path[s->path_count++] = index;
    const size_t depth = frame->depth + 1;
    DATAMUNGE_TRY(gps_grow((void**)&s->stack, &s->stack_cap, s->stack_count + 1, sizeof(gps_frame)));
    gps_frame* child = &s->stack[s->stack_count++];
    child->state = e.next_state;
    child->depth = depth;
    child->next_action = 0;
    child->entered = false;
    child->incoming = index;
    if (out->work.peak_stack < s->stack_count) out->work.peak_stack = s->stack_count;
  }
  return DATAMUNGE_OK;
}

static datamunge_status gps_run(uint64_t initial, uint64_t goals, const gps_action* actions, size_t count,
                                size_t max_steps, datamunge_algorithms_PlanningTrace* trace, size_t cap,
                                datamunge_algorithms_PlanningRun* run) {
  gps_search s;
  memset(&s, 0, sizeof s);
  memset(run, 0, sizeof *run);
  s.run = run;
  s.trace = trace;
  s.cap = cap;
  gps_map best;
  memset(&best, 0, sizeof best);
  const datamunge_status st = gps_execute(initial, goals, actions, count, max_steps, &s, &best);
  gps_map_free(&best);
  datamunge_free(s.stack);
  if (st != DATAMUNGE_OK || !run->found) {
    datamunge_free(s.path);
    s.path = NULL;
    s.path_count = 0;
  }
  run->action_indices = s.path;
  run->action_count = s.path_count;
  return st;
}

void datamunge_algorithms_PlanningActions_free(datamunge_algorithms_PlanningActions* a) {
  if (!a) return;
  datamunge_free(a->actions);
  datamunge_free(a->names);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_PlanningRun_free(datamunge_algorithms_PlanningRun* r) {
  if (!r) return;
  datamunge_free(r->action_indices);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_PlanningTrace_free(datamunge_algorithms_PlanningTrace* t) {
  if (!t) return;
  datamunge_algorithms_PlanningRun_free(&t->run);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

void datamunge_algorithms_PlanningCertificate_free(datamunge_algorithms_PlanningCertificate* c) {
  if (!c) return;
  datamunge_free(c->states);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_algorithms_planning_event_name(datamunge_algorithms_PlanningEventKind kind,
                                                          const char** out) {
  switch (kind) {
    case DATAMUNGE_ALGORITHMS_PLANNING_VISIT: *out = "visit"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_GOAL: *out = "goal"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_CUTOFF: *out = "cutoff"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_REPEAT: *out = "repeat"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_REOPEN: *out = "reopen"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_TEST: *out = "test"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_APPLY: *out = "apply"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_BACKTRACK: *out = "backtrack"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_FINISH: *out = "finish"; return DATAMUNGE_OK;
    case DATAMUNGE_ALGORITHMS_PLANNING_EXHAUSTED: *out = "exhausted"; return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "planning: unknown event kind");
}

datamunge_status datamunge_algorithms_general_problem_solver_run(uint64_t initial, uint64_t goals,
                                                                 const gps_action* actions, size_t count,
                                                                 size_t max_steps,
                                                                 datamunge_algorithms_PlanningRun* out) {
  datamunge_algorithms_PlanningRun run;
  const datamunge_status st = gps_run(initial, goals, actions, count, max_steps, NULL, 0, &run);
  if (st != DATAMUNGE_OK) return st;
  *out = run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_general_problem_solver_trace(uint64_t initial, uint64_t goals,
                                                                   const gps_action* actions, size_t count,
                                                                   size_t max_steps, size_t max_events,
                                                                   datamunge_algorithms_PlanningTrace* out) {
  datamunge_algorithms_PlanningTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = gps_run(initial, goals, actions, count, max_steps, &t, max_events, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PlanningTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_check_planning_plan(uint64_t initial, uint64_t goals, const gps_action* actions,
                                                          size_t count, const size_t* indices, size_t index_count,
                                                          size_t max_states,
                                                          datamunge_algorithms_PlanningCertificate* result) {
  for (size_t i = 0; i < index_count; ++i)
    if (indices[i] >= count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "planning: certificate operator index");
  if (index_count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "planning: certificate size overflow");
  const size_t states = index_count + 1;
  if ((max_states && states > max_states) || states > (size_t)PTRDIFF_MAX / sizeof(uint64_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "planning: whole certificate state cap");
  datamunge_algorithms_PlanningCertificate out;
  memset(&out, 0, sizeof out);
  out.applicable = true;
  out.states = (uint64_t*)datamunge_alloc(states * sizeof(uint64_t));
  if (!out.states) return gps_oom();
  out.final_state = initial;
  out.states[out.state_count++] = initial;
  for (size_t i = 0; i < index_count; ++i) {
    const gps_action* op = &actions[indices[i]];
    if ((out.final_state & op->require) != op->require) {
      out.applicable = false;
      break;
    }
    out.final_state &= ~op->remove;
    out.final_state |= op->add;
    out.states[out.state_count++] = out.final_state;
    ++out.applied;
  }
  out.reaches_goals = (out.final_state & goals) == goals;
  *result = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_planning_binary_counter(size_t bits, datamunge_algorithms_PlanningActions* out) {
  if (!bits || bits > 64) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "planning: binary counter needs1..64 bits");
  datamunge_algorithms_PlanningActions a;
  a.count = bits;
  a.actions = (gps_action*)datamunge_alloc(bits * sizeof(gps_action));
  a.names = (char*)datamunge_alloc(bits * 9);
  if (!a.actions || !a.names) {
    datamunge_algorithms_PlanningActions_free(&a);
    return gps_oom();
  }
  for (size_t k = 0; k < bits; ++k) {
    const uint64_t bit = (uint64_t)1 << k;
    const uint64_t lower = bit - 1;
    char* name = a.names + k * 9;
    const int len = snprintf(name, 9, "carry-%u", (unsigned)k);
    a.actions[k].name.data = name;
    a.actions[k].name.size = (size_t)len;
    a.actions[k].require = lower;
    a.actions[k].add = bit;
    a.actions[k].remove = lower;
  }
  *out = a;
  return DATAMUNGE_OK;
}
