/** @file dpll.c
 *  @brief Validated deterministic DPLL with explicit frames and event capture (see dpll.h). */
#include <datamunge/algorithms/dpll.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_CnfClauses cnf;

/** @brief Checked sum. */
static datamunge_status dp_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DPLL count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked increment. */
static datamunge_status dp_inc(size_t* c) { return dp_add(*c, 1, c); }

/** @brief Optional cap. */
static datamunge_status dp_cap(size_t entries, size_t limit) {
  if (limit && entries > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DPLL capture/generator cap exceeded");
  return DATAMUNGE_OK;
}

/** @brief Variable of a validated literal. */
static size_t dp_var(int l) { return (size_t)(l < 0 ? -l : l); }

/** @brief Domain checks; returns 1 + clauses + literals. */
static datamunge_status dp_validate(int n, const cnf* c, size_t* entries) {
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DPLL variable count must be nonnegative");
  size_t e = 0;
  DATAMUNGE_TRY(dp_add(1, c->clause_count, &e));
  for (size_t k = 0; k < c->clause_count; ++k)
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i) {
      const int l = c->literals[i];
      if (l == 0 || l == INT_MIN || l > n || l < -n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DPLL literal outside variable domain");
      DATAMUNGE_TRY(dp_add(e, 1, &e));
    }
  *entries = e;
  return DATAMUNGE_OK;
}

/** @brief Whether @p l is true under @p a. */
static int dp_true(int l, const int* a) { return a[dp_var(l)] == (l > 0 ? 1 : -1); }

/** @brief Kernel state. */
typedef struct dp_state {
  const cnf* c;
  size_t size; /* n+1 */
  datamunge_algorithms_DpllWork* w;
  datamunge_algorithms_DpllTrace* t; /* NULL without history */
  size_t limit;
  size_t event_cap;
  unsigned char* polarity;
  /* frames */
  int* assigns; /* frame_cap*size */
  size_t* node;
  size_t* parent;
  size_t* depth;
  int* incoming;
  int* split;
  unsigned char* false_tried;
  size_t frames, frame_cap;
} dp_state;

/** @brief Clause status: 1 all true, -1 a false clause (*reason), 0 otherwise. */
static datamunge_status dp_status(dp_state* s, const int* a, size_t* reason, int* out) {
  const cnf* c = s->c;
  int all = 1;
  *reason = c->clause_count;
  for (size_t k = 0; k < c->clause_count; ++k) {
    DATAMUNGE_TRY(dp_inc(&s->w->clause_visits));
    int satisfied = 0, unassigned = 0;
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i) {
      DATAMUNGE_TRY(dp_inc(&s->w->literal_visits));
      const int l = c->literals[i];
      if (!a[dp_var(l)]) unassigned = 1;
      else if (dp_true(l, a)) {
        satisfied = 1;
        break;
      }
    }
    if (satisfied) continue;
    if (!unassigned) {
      *reason = k;
      *out = -1;
      return DATAMUNGE_OK;
    }
    all = 0;
  }
  *out = all;
  return DATAMUNGE_OK;
}

/** @brief First unit literal, or 0. */
static datamunge_status dp_unit(dp_state* s, const int* a, size_t* reason, int* out) {
  const cnf* c = s->c;
  *reason = c->clause_count;
  *out = 0;
  for (size_t k = 0; k < c->clause_count; ++k) {
    DATAMUNGE_TRY(dp_inc(&s->w->clause_visits));
    int only = 0, count = 0, satisfied = 0;
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i) {
      DATAMUNGE_TRY(dp_inc(&s->w->literal_visits));
      const int l = c->literals[i];
      if (dp_true(l, a)) {
        satisfied = 1;
        break;
      }
      if (!a[dp_var(l)]) {
        only = l;
        count = count + 1 < 2 ? count + 1 : 2;
      }
    }
    if (!satisfied && count == 1) {
      *reason = k;
      *out = only;
      return DATAMUNGE_OK;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Smallest pure literal, or 0. */
static datamunge_status dp_pure(dp_state* s, const int* a, int* out) {
  const cnf* c = s->c;
  memset(s->polarity, 0, s->size);
  for (size_t k = 0; k < c->clause_count; ++k) {
    DATAMUNGE_TRY(dp_inc(&s->w->clause_visits));
    int satisfied = 0;
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i) {
      DATAMUNGE_TRY(dp_inc(&s->w->literal_visits));
      if (dp_true(c->literals[i], a)) {
        satisfied = 1;
        break;
      }
    }
    if (satisfied) continue;
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i) {
      DATAMUNGE_TRY(dp_inc(&s->w->literal_visits));
      const int l = c->literals[i];
      const size_t v = dp_var(l);
      if (!a[v]) s->polarity[v] |= l > 0 ? 1 : 2;
    }
  }
  *out = 0;
  for (size_t v = 1; v < s->size; ++v)
    if (!a[v]) {
      if (s->polarity[v] == 1) {
        *out = (int)v;
        return DATAMUNGE_OK;
      }
      if (s->polarity[v] == 2) {
        *out = -(int)v;
        return DATAMUNGE_OK;
      }
    }
  return DATAMUNGE_OK;
}

/** @brief Records an event for frame @p f. */
static datamunge_status dp_emit(dp_state* s, size_t f, datamunge_algorithms_DpllEventKind kind, int literal, size_t clause) {
  datamunge_algorithms_DpllTrace* t = s->t;
  if (!t) return DATAMUNGE_OK;
  size_t cost = 0, next = 0;
  DATAMUNGE_TRY(dp_add(1, s->size, &cost));
  DATAMUNGE_TRY(dp_add(t->captured_entries, cost, &next));
  DATAMUNGE_TRY(dp_cap(next, s->limit));
  if (t->event_count == s->event_cap) {
    const size_t cap = s->event_cap ? 2 * s->event_cap : 16;
    datamunge_algorithms_DpllEvent* e = datamunge_realloc(t->events, cap * sizeof *e);
    if (e) t->events = e;
    int* as = e ? datamunge_realloc(t->assignments, cap * s->size * sizeof(int)) : NULL;
    if (as) t->assignments = as;
    if (!e || !as) return DATAMUNGE_NO_MEMORY;
    s->event_cap = cap;
  }
  datamunge_algorithms_DpllEvent* e = &t->events[t->event_count];
  e->kind = kind;
  e->node = s->node[f];
  e->parent = s->parent[f];
  e->depth = s->depth[f];
  e->literal = literal;
  e->clause = clause;
  memcpy(t->assignments + t->event_count * s->size, s->assigns + f * s->size, s->size * sizeof(int));
  ++t->event_count;
  t->captured_entries = next;
  return DATAMUNGE_OK;
}

/** @brief Pushes a frame slot (contents set by the caller). */
static datamunge_status dp_push(dp_state* s) {
  if (s->frames == s->frame_cap) {
    const size_t cap = s->frame_cap ? 2 * s->frame_cap : 8;
    int* as = datamunge_realloc(s->assigns, cap * s->size * sizeof(int));
    if (as) s->assigns = as;
    size_t* nd = as ? datamunge_realloc(s->node, cap * sizeof(size_t)) : NULL;
    if (nd) s->node = nd;
    size_t* pa = nd ? datamunge_realloc(s->parent, cap * sizeof(size_t)) : NULL;
    if (pa) s->parent = pa;
    size_t* dp = pa ? datamunge_realloc(s->depth, cap * sizeof(size_t)) : NULL;
    if (dp) s->depth = dp;
    int* in = dp ? datamunge_realloc(s->incoming, cap * sizeof(int)) : NULL;
    if (in) s->incoming = in;
    int* sp = in ? datamunge_realloc(s->split, cap * sizeof(int)) : NULL;
    if (sp) s->split = sp;
    unsigned char* ft = sp ? datamunge_realloc(s->false_tried, cap) : NULL;
    if (ft) s->false_tried = ft;
    if (!ft) return DATAMUNGE_NO_MEMORY;
    s->frame_cap = cap;
  }
  ++s->frames;
  return DATAMUNGE_OK;
}

/** @brief Enters a child of the top frame with decision @p literal. */
static datamunge_status dp_child(dp_state* s, int literal) {
  const size_t p = s->frames - 1;
  DATAMUNGE_TRY(dp_push(s));
  const size_t c = p + 1;
  memcpy(s->assigns + c * s->size, s->assigns + p * s->size, s->size * sizeof(int));
  s->assigns[c * s->size + dp_var(literal)] = literal > 0 ? 1 : -1;
  s->node[c] = s->w->nodes;
  s->parent[c] = s->node[p];
  DATAMUNGE_TRY(dp_add(s->depth[p], 1, &s->depth[c]));
  s->incoming[c] = literal;
  s->split[c] = 0;
  s->false_tried[c] = 0;
  DATAMUNGE_TRY(dp_inc(&s->w->nodes));
  DATAMUNGE_TRY(dp_inc(&s->w->branches));
  if (s->w->max_depth < s->depth[c]) s->w->max_depth = s->depth[c];
  return dp_emit(s, c, DATAMUNGE_ALGORITHMS_DPLL_ENTER, literal, s->c->clause_count);
}

/** @brief Unwinds failed frames; *resumed tells whether a false child was entered. */
static datamunge_status dp_failed(dp_state* s, int* resumed) {
  for (;;) {
    const int incoming = s->incoming[s->frames - 1];
    --s->frames;
    if (!s->frames) {
      *resumed = 0;
      return DATAMUNGE_OK;
    }
    const size_t p = s->frames - 1;
    DATAMUNGE_TRY(dp_inc(&s->w->backtracks));
    DATAMUNGE_TRY(dp_emit(s, p, DATAMUNGE_ALGORITHMS_DPLL_BACKTRACK, incoming, s->c->clause_count));
    if (!s->false_tried[p]) {
      s->false_tried[p] = 1;
      DATAMUNGE_TRY(dp_child(s, -s->split[p]));
      *resumed = 1;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(dp_emit(s, p, DATAMUNGE_ALGORITHMS_DPLL_EXHAUSTED, 0, s->c->clause_count));
  }
}

/** @brief Copies a clause list. */
static datamunge_status dp_copy(const cnf* c, cnf* out) {
  const size_t total = c->offsets[c->clause_count];
  out->offsets = datamunge_alloc((c->clause_count + 1) * sizeof(size_t));
  out->literals = datamunge_alloc((total ? total : 1) * sizeof(int));
  if (!out->offsets || !out->literals) return DATAMUNGE_NO_MEMORY;
  out->clause_count = c->clause_count;
  for (size_t k = 0; k <= c->clause_count; ++k) out->offsets[k] = c->offsets[k] - c->offsets[0];
  if (total - c->offsets[0]) memcpy(out->literals, c->literals + c->offsets[0], (total - c->offsets[0]) * sizeof(int));
  return DATAMUNGE_OK;
}

/** @brief The search loop. */
static datamunge_status dp_search(dp_state* s, datamunge_algorithms_SatResult* result) {
  const cnf* c = s->c;
  DATAMUNGE_TRY(dp_push(s));
  memset(s->assigns, 0, s->size * sizeof(int));
  s->node[0] = 0;
  s->parent[0] = SIZE_MAX;
  s->depth[0] = 0;
  s->incoming[0] = 0;
  s->split[0] = 0;
  s->false_tried[0] = 0;
  s->w->nodes = 1;
  DATAMUNGE_TRY(dp_emit(s, 0, DATAMUNGE_ALGORITHMS_DPLL_ENTER, 0, c->clause_count));
  for (;;) {
    const size_t f = s->frames - 1;
    int* a = s->assigns + f * s->size;
    size_t reason = c->clause_count;
    int st = 0;
    DATAMUNGE_TRY(dp_status(s, a, &reason, &st));
    if (st == 1) {
      DATAMUNGE_TRY(dp_emit(s, f, DATAMUNGE_ALGORITHMS_DPLL_SATISFIED, 0, c->clause_count));
      result->assignment = datamunge_alloc(s->size * sizeof(int));
      if (!result->assignment) return DATAMUNGE_NO_MEMORY;
      result->satisfiable = true;
      result->assignment_size = s->size;
      memcpy(result->assignment, a, s->size * sizeof(int));
      for (size_t v = 1; v < s->size; ++v)
        if (!result->assignment[v]) result->assignment[v] = 1;
      return DATAMUNGE_OK;
    }
    if (st == -1) {
      DATAMUNGE_TRY(dp_inc(&s->w->conflicts));
      DATAMUNGE_TRY(dp_emit(s, f, DATAMUNGE_ALGORITHMS_DPLL_CONFLICT, 0, reason));
      int resumed = 0;
      DATAMUNGE_TRY(dp_failed(s, &resumed));
      if (!resumed) return DATAMUNGE_OK;
      continue;
    }
    int u = 0;
    DATAMUNGE_TRY(dp_unit(s, a, &reason, &u));
    if (u) {
      a[dp_var(u)] = u > 0 ? 1 : -1;
      DATAMUNGE_TRY(dp_inc(&s->w->unit_steps));
      DATAMUNGE_TRY(dp_emit(s, f, DATAMUNGE_ALGORITHMS_DPLL_UNIT, u, reason));
      continue;
    }
    int p = 0;
    DATAMUNGE_TRY(dp_pure(s, a, &p));
    if (p) {
      a[dp_var(p)] = p > 0 ? 1 : -1;
      DATAMUNGE_TRY(dp_inc(&s->w->pure_steps));
      DATAMUNGE_TRY(dp_emit(s, f, DATAMUNGE_ALGORITHMS_DPLL_PURE, p, c->clause_count));
      continue;
    }
    size_t v = 1;
    while (v < s->size && a[v]) ++v;
    s->split[f] = (int)v;
    DATAMUNGE_TRY(dp_inc(&s->w->decisions));
    DATAMUNGE_TRY(dp_child(s, s->split[f]));
  }
}

/** @brief Shared driver. */
static datamunge_status dp_run(int n, const cnf* c, datamunge_algorithms_DpllTrace* t, size_t limit,
                               datamunge_algorithms_SatResult* result, datamunge_algorithms_DpllWork* work) {
  memset(result, 0, sizeof *result);
  memset(work, 0, sizeof *work);
  size_t input_entries = 0, size = 0;
  DATAMUNGE_TRY(dp_validate(n, c, &input_entries));
  DATAMUNGE_TRY(dp_add((size_t)n, 1, &size));
  if (t) {
    size_t need = 0;
    DATAMUNGE_TRY(dp_add(size, 1, &need));
    DATAMUNGE_TRY(dp_add(input_entries, need, &need));
    DATAMUNGE_TRY(dp_cap(need, limit));
    t->num_vars = n;
    DATAMUNGE_TRY(dp_copy(c, &t->clauses));
    t->captured_entries = input_entries;
  }
  dp_state s;
  memset(&s, 0, sizeof s);
  s.c = c;
  s.size = size;
  s.w = work;
  s.t = t;
  s.limit = limit;
  s.polarity = datamunge_alloc(size);
  datamunge_status st = s.polarity ? dp_search(&s, result) : DATAMUNGE_NO_MEMORY;
  datamunge_free(s.polarity);
  datamunge_free(s.assigns);
  datamunge_free(s.node);
  datamunge_free(s.parent);
  datamunge_free(s.depth);
  datamunge_free(s.incoming);
  datamunge_free(s.split);
  datamunge_free(s.false_tried);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SatResult_free(result);
  return st;
}

void datamunge_algorithms_SatResult_free(datamunge_algorithms_SatResult* result) {
  if (!result) return;
  datamunge_free(result->assignment);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_CnfClauses_free(cnf* clauses) {
  if (!clauses) return;
  datamunge_free(clauses->offsets);
  datamunge_free(clauses->literals);
  memset(clauses, 0, sizeof *clauses);
}

void datamunge_algorithms_DpllTrace_free(datamunge_algorithms_DpllTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_CnfClauses_free(&trace->clauses);
  datamunge_algorithms_SatResult_free(&trace->result);
  datamunge_free(trace->events);
  datamunge_free(trace->assignments);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_dpll_sat(int n, const cnf* c, datamunge_algorithms_SatResult* out) {
  datamunge_algorithms_DpllWork w;
  return dp_run(n, c, NULL, 0, out, &w);
}

datamunge_status datamunge_algorithms_dpll_sat_work(int n, const cnf* c, datamunge_algorithms_SatResult* out,
                                                    datamunge_algorithms_DpllWork* work) {
  return dp_run(n, c, NULL, 0, out, work);
}

datamunge_status datamunge_algorithms_dpll_sat_trace(int n, const cnf* c, size_t limit, datamunge_algorithms_DpllTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status s = dp_run(n, c, out, limit, &out->result, &out->work);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DpllTrace_free(out);
  return s;
}

datamunge_status datamunge_algorithms_cnf_assignment_satisfies(int n, const cnf* c, const int* a, size_t a_size, bool* out) {
  size_t entries = 0;
  DATAMUNGE_TRY(dp_validate(n, c, &entries));
  if (a_size != (size_t)n + 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNF total model size mismatch");
  for (size_t v = 1; v < a_size; ++v)
    if (a[v] != 1 && a[v] != -1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CNF model must be total +/-1");
  for (size_t k = 0; k < c->clause_count; ++k) {
    int sat = 0;
    for (size_t i = c->offsets[k]; i < c->offsets[k + 1]; ++i)
      if (dp_true(c->literals[i], a)) {
        sat = 1;
        break;
      }
    if (!sat) {
      *out = false;
      return DATAMUNGE_OK;
    }
  }
  *out = true;
  return DATAMUNGE_OK;
}

static uint32_t dp_mt32_next(void* engine) {
  return datamunge_random_MersenneTwister32_next((datamunge_random_MersenneTwister32*)engine);
}

datamunge_status datamunge_algorithms_random_3sat_formula(int n, size_t m, datamunge_random_MersenneTwister32* engine,
                                                          size_t max_literals, cnf* out, size_t* draws) {
  return datamunge_algorithms_random_3sat_formula_with(n, m, dp_mt32_next, engine, max_literals, out, draws);
}

datamunge_status datamunge_algorithms_random_3sat_formula_with(int n, size_t m, datamunge_algorithms_Next32 next,
                                                               void* engine, size_t max_literals, cnf* out,
                                                               size_t* draws) {
  memset(out, 0, sizeof *out);
  if (draws) *draws = 0;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random3-SAT requires at least three variables");
  if (m > SIZE_MAX / 3 || m > (size_t)PTRDIFF_MAX / 24)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "random3-SAT literal count overflow");
  DATAMUNGE_TRY(dp_cap(3 * m, max_literals));
  out->offsets = datamunge_alloc((m + 1) * sizeof(size_t));
  out->literals = datamunge_alloc((m ? 3 * m : 1) * sizeof(int));
  if (!out->offsets || !out->literals) {
    datamunge_algorithms_CnfClauses_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  out->clause_count = m;
  size_t used = 0;
  out->offsets[0] = 0;
  for (size_t i = 0; i < m; ++i) {
    int* c = out->literals + 3 * i;
    size_t k = 0;
    while (k < 3) {
      const int v = 1 + (int)(next(engine) % (unsigned)n);
      ++used;
      int duplicate = 0;
      for (size_t j = 0; j < k; ++j)
        if (dp_var(c[j]) == (size_t)v) {
          duplicate = 1;
          break;
        }
      if (!duplicate) {
        const uint32_t sign = next(engine);
        ++used;
        c[k++] = sign & 1 ? v : -v;
      }
    }
    out->offsets[i + 1] = 3 * (i + 1);
  }
  if (draws) *draws = used;
  return DATAMUNGE_OK;
}
