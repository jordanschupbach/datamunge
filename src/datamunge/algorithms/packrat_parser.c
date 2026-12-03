/** @file packrat_parser.c
 *  @brief Validated PEG grammars and the memoizing packrat recognizer. */
#include <datamunge/algorithms/packrat_parser.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct pg_node {
  int op;
  char* text;
  size_t text_size;
  size_t first, count;
  size_t ref; /* rule id for Ref nodes */
} pg_node;

struct datamunge_algorithms_PackratGrammar {
  datamunge_algorithms_PackratOptions options;
  size_t rule_count;
  char** names;
  size_t* name_sizes;
  size_t* roots;
  size_t node_count;
  pg_node* nodes;
  size_t start;
};

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status increment(size_t* value, size_t cap, bool legacy_long) {
  size_t next = 0;
  DATAMUNGE_TRY(add(*value, 1, &next));
  if ((cap && next > cap) || (legacy_long && next > (size_t)LONG_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: actual work quota/count geometry");
  *value = next;
  return DATAMUNGE_OK;
}

/* std::string ordering. */
static int name_cmp(const char* a, size_t an, const char* b, size_t bn) {
  const size_t k = an < bn ? an : bn;
  const int c = k ? memcmp(a, b, k) : 0;
  if (c) return c;
  return an < bn ? -1 : (an > bn ? 1 : 0);
}

static int rule_order(const void* x, const void* y) {
  const datamunge_algorithms_PegRule* a = (const datamunge_algorithms_PegRule*)x;
  const datamunge_algorithms_PegRule* b = (const datamunge_algorithms_PegRule*)y;
  return name_cmp(a->name.data, a->name.size, b->name.data, b->name.size);
}

/* Binary search over the sorted names; returns rule_count when missing. */
static size_t find_rule(const datamunge_algorithms_PackratGrammar* g, const char* name, size_t size) {
  size_t lo = 0, hi = g->rule_count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const int c = name_cmp(g->names[mid], g->name_sizes[mid], name, size);
    if (c == 0) return mid;
    if (c < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  return g->rule_count;
}

static char* dup_bytes(const char* p, size_t n) {
  char* d = (char*)datamunge_alloc(n + 1);
  if (!d) return NULL;
  if (n) memcpy(d, p, n);
  d[n] = '\0';
  return d;
}

datamunge_status datamunge_algorithms_PackratGrammar_create(const datamunge_algorithms_PegRule* rules, size_t rule_count,
                                                            const datamunge_algorithms_PegNode* nodes, size_t node_count,
                                                            datamunge_text start, datamunge_algorithms_PackratOptions o,
                                                            datamunge_algorithms_PackratGrammar** out) {
  datamunge_algorithms_PackratGrammar* g =
      (datamunge_algorithms_PackratGrammar*)datamunge_alloc(sizeof(datamunge_algorithms_PackratGrammar));
  if (!g) return nomem();
  memset(g, 0, sizeof *g);
  g->options = o;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_PegRule* order =
      (datamunge_algorithms_PegRule*)datamunge_alloc((rule_count ? rule_count : 1) * sizeof(datamunge_algorithms_PegRule));
  size_t* stack = NULL;
  g->names = (char**)datamunge_alloc((rule_count ? rule_count : 1) * sizeof(char*));
  g->name_sizes = (size_t*)datamunge_alloc((rule_count ? rule_count : 1) * sizeof(size_t));
  g->roots = (size_t*)datamunge_alloc((rule_count ? rule_count : 1) * sizeof(size_t));
  g->nodes = (pg_node*)datamunge_alloc((node_count ? node_count : 1) * sizeof(pg_node));
  if (!order || !g->names || !g->name_sizes || !g->roots || !g->nodes) {
    st = nomem();
    goto fail;
  }
  memset(g->names, 0, (rule_count ? rule_count : 1) * sizeof(char*));
  memset(g->nodes, 0, (node_count ? node_count : 1) * sizeof(pg_node));
  if (rule_count) memcpy(order, rules, rule_count * sizeof *order);
  qsort(order, rule_count, sizeof *order, rule_order);
  g->rule_count = rule_count;
  for (size_t i = 0; i < rule_count; ++i) {
    const datamunge_algorithms_PegRule* r = &order[i];
    if (i && name_cmp(g->names[i - 1], g->name_sizes[i - 1], r->name.data, r->name.size) == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: duplicate rule name");
      goto fail;
    }
    g->names[i] = dup_bytes(r->name.data, r->name.size);
    if (!g->names[i]) {
      st = nomem();
      goto fail;
    }
    g->name_sizes[i] = r->name.size;
    g->roots[i] = r->root;
  }
  g->start = find_rule(g, start.data, start.size);
  if (!start.size || g->start == rule_count) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: defined nonempty start rule required");
    goto fail;
  }
  for (size_t i = 0; i < rule_count; ++i)
    if (!g->name_sizes[i]) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: nonempty rule names required");
      goto fail;
    }
  g->node_count = node_count;
  for (size_t i = 0; i < node_count; ++i) {
    g->nodes[i].op = nodes[i].op;
    g->nodes[i].text_size = nodes[i].text.size;
    g->nodes[i].first = nodes[i].first_child;
    g->nodes[i].count = nodes[i].child_count;
    g->nodes[i].ref = rule_count;
    g->nodes[i].text = dup_bytes(nodes[i].text.data, nodes[i].text.size);
    if (!g->nodes[i].text) {
      st = nomem();
      goto fail;
    }
  }
  {
    size_t top = 0, cap = rule_count ? rule_count : 1, visited = 0;
    stack = (size_t*)datamunge_alloc(cap * sizeof(size_t));
    if (!stack) {
      st = nomem();
      goto fail;
    }
    for (size_t i = 0; i < rule_count; ++i) stack[top++] = g->roots[i];
    while (top) {
      const size_t id = stack[--top];
      if (id >= node_count) {
        st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "PEG: node index");
        goto fail;
      }
      if ((st = increment(&visited, o.max_grammar_nodes, false)) != DATAMUNGE_OK) goto fail;
      pg_node* node = &g->nodes[id];
      switch (node->op) {
        case DATAMUNGE_ALGORITHMS_PEG_LITERAL:
          if (node->count) {
            st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: literal has no children");
            goto fail;
          }
          break;
        case DATAMUNGE_ALGORITHMS_PEG_REF:
          node->ref = node->text_size ? find_rule(g, node->text, node->text_size) : rule_count;
          if (node->count || !node->text_size || node->ref == rule_count) {
            st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: reference must name a defined rule without children");
            goto fail;
          }
          break;
        case DATAMUNGE_ALGORITHMS_PEG_SEQ:
        case DATAMUNGE_ALGORITHMS_PEG_CHOICE:
          if (node->text_size) {
            st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: structural sequence/choice has no text");
            goto fail;
          }
          break;
        case DATAMUNGE_ALGORITHMS_PEG_STAR:
        case DATAMUNGE_ALGORITHMS_PEG_PLUS:
        case DATAMUNGE_ALGORITHMS_PEG_OPT:
        case DATAMUNGE_ALGORITHMS_PEG_AND:
        case DATAMUNGE_ALGORITHMS_PEG_NOT:
          if (node->text_size || node->count != 1) {
            st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: unary operator needs exactly one child and no text");
            goto fail;
          }
          break;
        default:
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: unknown operator");
          goto fail;
      }
      if (node->count && (node->first > node_count || node->count > node_count - node->first)) {
        st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "PEG: node index");
        goto fail;
      }
      if (top + node->count > cap) {
        size_t c = cap;
        while (c < top + node->count) c *= 2;
        size_t* p = (size_t*)datamunge_realloc(stack, c * sizeof(size_t));
        if (!p) {
          st = nomem();
          goto fail;
        }
        stack = p;
        cap = c;
      }
      for (size_t k = 0; k < node->count; ++k) stack[top++] = node->first + k;
    }
  }
  datamunge_free(stack);
  datamunge_free(order);
  *out = g;
  return DATAMUNGE_OK;
fail:
  datamunge_free(stack);
  datamunge_free(order);
  datamunge_algorithms_PackratGrammar_free(g);
  return st;
}

void datamunge_algorithms_PackratGrammar_free(datamunge_algorithms_PackratGrammar* g) {
  if (!g) return;
  if (g->names)
    for (size_t i = 0; i < g->rule_count; ++i) datamunge_free(g->names[i]);
  if (g->nodes)
    for (size_t i = 0; i < g->node_count; ++i) datamunge_free(g->nodes[i].text);
  datamunge_free(g->names);
  datamunge_free(g->name_sizes);
  datamunge_free(g->roots);
  datamunge_free(g->nodes);
  datamunge_free(g);
}

datamunge_text datamunge_algorithms_PackratGrammar_rule_name(const datamunge_algorithms_PackratGrammar* g, size_t id) {
  return datamunge_text_n(g->names[id], g->name_sizes[id]);
}

/* ------------------------------------------------------------------ parsing */

typedef struct pk_match {
  bool matched;
  size_t end;
} pk_match;

typedef struct pk_memo {
  size_t rule, position;
  bool active;
  pk_match result;
} pk_memo;

typedef struct pk_ctx {
  const datamunge_algorithms_PackratGrammar* g;
  const char* input;
  size_t n;
  datamunge_algorithms_PackratRun* run;
  datamunge_algorithms_PackratTrace* trace;
  size_t depth, events_cap;
  pk_memo* memo;
  size_t memo_size, memo_cap;
  size_t* slots; /* entry index + 1 */
  size_t slots_cap;
} pk_ctx;

static size_t slot_of(const pk_ctx* c, size_t rule, size_t position) {
  uint64_t h = (uint64_t)rule * 0x9E3779B97F4A7C15ULL ^ ((uint64_t)position + 0x632BE59BD9B4E019ULL) * 0xC2B2AE3D27D4EB4FULL;
  h ^= h >> 31;
  size_t k = (size_t)h & (c->slots_cap - 1);
  while (c->slots[k]) {
    const pk_memo* m = &c->memo[c->slots[k] - 1];
    if (m->rule == rule && m->position == position) break;
    k = (k + 1) & (c->slots_cap - 1);
  }
  return k;
}

static datamunge_status memo_insert(pk_ctx* c, size_t rule, size_t position) {
  if (c->memo_size == c->memo_cap) {
    const size_t cap = c->memo_cap ? 2 * c->memo_cap : 64;
    pk_memo* m = (pk_memo*)datamunge_realloc(c->memo, cap * sizeof *m);
    if (!m) return nomem();
    c->memo = m;
    c->memo_cap = cap;
  }
  if (2 * (c->memo_size + 1) > c->slots_cap) {
    const size_t cap = c->slots_cap ? 2 * c->slots_cap : 128;
    size_t* s = (size_t*)datamunge_alloc(cap * sizeof(size_t));
    if (!s) return nomem();
    memset(s, 0, cap * sizeof(size_t));
    datamunge_free(c->slots);
    c->slots = s;
    c->slots_cap = cap;
    for (size_t i = 0; i < c->memo_size; ++i) c->slots[slot_of(c, c->memo[i].rule, c->memo[i].position)] = i + 1;
  }
  pk_memo* e = &c->memo[c->memo_size];
  e->rule = rule;
  e->position = position;
  e->active = true;
  e->result.matched = false;
  e->result.end = 0;
  c->slots[slot_of(c, rule, position)] = ++c->memo_size;
  return DATAMUNGE_OK;
}

static datamunge_status emit(pk_ctx* c, datamunge_algorithms_PackratEventKind kind, size_t rule, int op, size_t position,
                             bool matched, size_t end, size_t alternative, size_t expression) {
  datamunge_algorithms_PackratTrace* t = c->trace;
  if (!t) return DATAMUNGE_OK;
  size_t units = 0, next = 0;
  DATAMUNGE_TRY(add(1, c->g->name_sizes[rule], &units));
  DATAMUNGE_TRY(add(t->captured_entries, units, &next));
  if (c->g->options.max_trace_entries && next > c->g->options.max_trace_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: actual event history quota");
  t->captured_entries = next;
  if (t->events_size == c->events_cap) {
    const size_t cap = c->events_cap ? 2 * c->events_cap : 64;
    datamunge_algorithms_PackratEvent* e = (datamunge_algorithms_PackratEvent*)datamunge_realloc(t->events, cap * sizeof *e);
    if (!e) return nomem();
    t->events = e;
    c->events_cap = cap;
  }
  datamunge_algorithms_PackratEvent* e = &t->events[t->events_size++];
  e->kind = kind;
  e->rule = rule;
  e->op = (datamunge_algorithms_PegOp)op;
  e->position = position;
  e->matched = matched;
  e->end = end;
  e->alternative = alternative;
  e->expression = expression;
  e->depth = c->depth;
  return DATAMUNGE_OK;
}

static datamunge_status enter(pk_ctx* c) {
  size_t next = 0;
  DATAMUNGE_TRY(add(c->depth, 1, &next));
  if (c->g->options.max_recursion_depth && next > c->g->options.max_recursion_depth)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: actual recursion depth quota");
  c->depth = next;
  if (c->run->max_depth < next) c->run->max_depth = next;
  return DATAMUNGE_OK;
}

static datamunge_status parse_expr(pk_ctx* c, size_t node, size_t position, size_t owner, pk_match* out);

static datamunge_status parse_rule(pk_ctx* c, size_t rule, size_t position, pk_match* out) {
  DATAMUNGE_TRY(enter(c));
  const size_t slot = c->slots_cap ? slot_of(c, rule, position) : 0;
  if (c->slots_cap && c->slots[slot]) {
    const pk_memo* m = &c->memo[c->slots[slot] - 1];
    if (m->active) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEG: active-key left recursion unsupported");
    DATAMUNGE_TRY(increment(&c->run->memo_hits, 0, true));
    const pk_match result = m->result;
    DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_MEMO_HIT, rule, DATAMUNGE_ALGORITHMS_PEG_REF, position,
                       result.matched, result.end, 0, 0));
    --c->depth;
    *out = result;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(increment(&c->run->rule_evaluations, c->g->options.max_rule_evaluations, true));
  DATAMUNGE_TRY(memo_insert(c, rule, position));
  DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_RULE_ENTER, rule, DATAMUNGE_ALGORITHMS_PEG_REF, position, false, 0, 0, 0));
  pk_match result = {false, 0};
  DATAMUNGE_TRY(parse_expr(c, c->g->roots[rule], position, rule, &result));
  pk_memo* m = &c->memo[c->slots[slot_of(c, rule, position)] - 1];
  m->active = false;
  m->result = result;
  DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_RULE_EXIT, rule, DATAMUNGE_ALGORITHMS_PEG_REF, position, result.matched,
                     result.end, 0, 0));
  --c->depth;
  *out = result;
  return DATAMUNGE_OK;
}

static datamunge_status repeat(pk_ctx* c, size_t child, size_t p, size_t owner, size_t* end) {
  for (;;) {
    pk_match q = {false, 0};
    DATAMUNGE_TRY(parse_expr(c, child, p, owner, &q));
    if (!q.matched || q.end == p) break;
    p = q.end;
  }
  *end = p;
  return DATAMUNGE_OK;
}

static datamunge_status parse_expr(pk_ctx* c, size_t node, size_t position, size_t owner, pk_match* out) {
  DATAMUNGE_TRY(enter(c));
  DATAMUNGE_TRY(increment(&c->run->expression_evaluations, c->g->options.max_expression_evaluations, false));
  const size_t expression = c->run->expression_evaluations;
  const pg_node* e = &c->g->nodes[node];
  pk_match result = {false, 0};
  size_t alternative = 0;
  switch (e->op) {
    case DATAMUNGE_ALGORITHMS_PEG_LITERAL:
      if (position <= c->n && e->text_size <= c->n - position &&
          (e->text_size == 0 || memcmp(c->input + position, e->text, e->text_size) == 0)) {
        result.matched = true;
        result.end = position + e->text_size;
      }
      break;
    case DATAMUNGE_ALGORITHMS_PEG_REF:
      DATAMUNGE_TRY(parse_rule(c, e->ref, position, &result));
      break;
    case DATAMUNGE_ALGORITHMS_PEG_SEQ: {
      size_t p = position;
      result.matched = true;
      result.end = p;
      for (size_t k = 0; k < e->count; ++k) {
        DATAMUNGE_TRY(parse_expr(c, e->first + k, p, owner, &result));
        if (!result.matched) break;
        p = result.end;
      }
      break;
    }
    case DATAMUNGE_ALGORITHMS_PEG_CHOICE:
      for (size_t i = 0; i < e->count; ++i) {
        alternative = i;
        DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_CHOICE_TRY, owner, DATAMUNGE_ALGORITHMS_PEG_CHOICE, position, false,
                           0, i, expression));
        pk_match candidate = {false, 0};
        DATAMUNGE_TRY(parse_expr(c, e->first + i, position, owner, &candidate));
        if (candidate.matched) {
          result = candidate;
          DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_CHOICE_ACCEPT, owner, DATAMUNGE_ALGORITHMS_PEG_CHOICE, position,
                             true, result.end, i, expression));
          break;
        }
      }
      break;
    case DATAMUNGE_ALGORITHMS_PEG_STAR: {
      size_t p = position;
      DATAMUNGE_TRY(repeat(c, e->first, p, owner, &p));
      result.matched = true;
      result.end = p;
      break;
    }
    case DATAMUNGE_ALGORITHMS_PEG_PLUS: {
      pk_match first = {false, 0};
      DATAMUNGE_TRY(parse_expr(c, e->first, position, owner, &first));
      if (!first.matched) break;
      size_t p = first.end;
      DATAMUNGE_TRY(repeat(c, e->first, p, owner, &p));
      result.matched = true;
      result.end = p;
      break;
    }
    case DATAMUNGE_ALGORITHMS_PEG_OPT: {
      pk_match child = {false, 0};
      DATAMUNGE_TRY(parse_expr(c, e->first, position, owner, &child));
      if (child.matched)
        result = child;
      else {
        result.matched = true;
        result.end = position;
      }
      break;
    }
    case DATAMUNGE_ALGORITHMS_PEG_AND:
    case DATAMUNGE_ALGORITHMS_PEG_NOT: {
      pk_match child = {false, 0};
      DATAMUNGE_TRY(parse_expr(c, e->first, position, owner, &child));
      if (child.matched == (e->op == DATAMUNGE_ALGORITHMS_PEG_AND)) {
        result.matched = true;
        result.end = position;
      }
      break;
    }
    default:
      break;
  }
  DATAMUNGE_TRY(emit(c, DATAMUNGE_ALGORITHMS_PACKRAT_EXPRESSION_RESULT, owner, e->op, position, result.matched, result.end,
                     alternative, expression));
  --c->depth;
  *out = result;
  return DATAMUNGE_OK;
}

static int memo_order(const void* x, const void* y) {
  const pk_memo* a = (const pk_memo*)x;
  const pk_memo* b = (const pk_memo*)y;
  if (a->rule != b->rule) return a->rule < b->rule ? -1 : 1;
  return a->position < b->position ? -1 : (a->position > b->position ? 1 : 0);
}

static datamunge_status execute(pk_ctx* c) {
  const datamunge_algorithms_PackratOptions* o = &c->g->options;
  datamunge_algorithms_PackratTrace* t = c->trace;
  if (o->max_input_bytes && c->n > o->max_input_bytes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: complete input-byte quota");
  if (t) {
    size_t count = 0;
    DATAMUNGE_TRY(add(c->n, 3, &count));
    if (o->max_trace_entries && count > o->max_trace_entries)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: complete input/decision capture quota");
    t->captured_entries = count;
  }
  pk_match result = {false, 0};
  DATAMUNGE_TRY(parse_rule(c, c->g->start, 0, &result));
  c->run->matched_prefix = result.matched;
  c->run->end = result.end;
  c->run->accepted = result.matched && result.end == c->n;
  if (t) {
    qsort(c->memo, c->memo_size, sizeof *c->memo, memo_order);
    if (c->memo_size) {
      t->memo = (datamunge_algorithms_PackratMemoRecord*)datamunge_alloc(c->memo_size * sizeof *t->memo);
      if (!t->memo) return nomem();
    }
    for (size_t i = 0; i < c->memo_size; ++i) {
      size_t units = 0, count = 0;
      DATAMUNGE_TRY(add(1, c->g->name_sizes[c->memo[i].rule], &units));
      DATAMUNGE_TRY(add(t->captured_entries, units, &count));
      if (o->max_trace_entries && count > o->max_trace_entries)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG: final memo history quota");
      t->captured_entries = count;
      datamunge_algorithms_PackratMemoRecord* rec = &t->memo[t->memo_size++];
      rec->rule = c->memo[i].rule;
      rec->position = c->memo[i].position;
      rec->matched = c->memo[i].result.matched;
      rec->end = c->memo[i].result.end;
    }
  }
  c->run->completed = true;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_packrat_parse(const datamunge_algorithms_PackratGrammar* g, datamunge_text input,
                                                    datamunge_algorithms_PackratRun* run,
                                                    datamunge_algorithms_PackratTrace* trace) {
  memset(run, 0, sizeof *run);
  if (trace) memset(trace, 0, sizeof *trace);
  pk_ctx c;
  memset(&c, 0, sizeof c);
  c.g = g;
  c.input = input.data;
  c.n = input.size;
  c.run = run;
  c.trace = trace;
  const datamunge_status st = execute(&c);
  datamunge_free(c.memo);
  datamunge_free(c.slots);
  if (st != DATAMUNGE_OK) {
    run->completed = false;
    datamunge_algorithms_PackratTrace_free(trace);
  }
  return st;
}

void datamunge_algorithms_PackratTrace_free(datamunge_algorithms_PackratTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->events);
  datamunge_free(trace->memo);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_packrat_balanced_input(size_t n, size_t max_bytes, char** out) {
  /* std::string::max_size() of the original is PTRDIFF_MAX - 1. */
  if (n > ((size_t)PTRDIFF_MAX - 1) / 2 || (max_bytes && n > max_bytes / 2))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PEG fixture: complete2n byte quota");
  char* s = (char*)datamunge_alloc(2 * n + 1);
  if (!s) return nomem();
  memset(s, 'a', n);
  memset(s + n, 'b', n);
  s[2 * n] = '\0';
  *out = s;
  return DATAMUNGE_OK;
}
