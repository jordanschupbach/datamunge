/** @file dfa_minimization.c
 *  @brief Moore and Hopcroft DFA minimization (C port of dfa_minimization.hpp).
 *
 *  std::set<int> blocks become ascending int arrays and std::map signature classes a hash table
 *  (see the header for the two Moore comparison counters this changes).
 */
#include <datamunge/algorithms/dfa_minimization.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_CompleteDfa cdfa;
typedef datamunge_algorithms_StateSet sset;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static void* zalloc(size_t count, size_t size) { return datamunge_calloc(count ? count : 1, size); }

/* Whether completion adds a sink (start or any target missing). */
static bool needs_sink(const datamunge_algorithms_DFA* d) {
  bool sink = d->start < 0;
  size_t offset = 0;
  for (size_t r = 0; r < d->row_count && !sink; ++r) {
    for (size_t i = 0; i < d->row_widths[r] && !sink; ++i) sink = d->targets[offset + i] < 0;
    offset += d->row_widths[r];
  }
  return sink;
}

/* Quotient of complete @p d by @p block, renumbered by symbol-order BFS from the start block. */
static datamunge_status build_from_blocks(const cdfa* d, const int* block, int numblocks, cdfa* out) {
  memset(out, 0, sizeof *out);
  const int n = d->num_states, K = d->num_symbols;
  const size_t nb = (size_t)numblocks, k = (size_t)K;
  int* rep = (int*)zalloc(nb, sizeof(int));
  int* bdelta = (int*)zalloc(nb * k, sizeof(int));
  char* bacc = (char*)zalloc(nb, 1);
  int* newid = (int*)zalloc(nb, sizeof(int));
  int* order = (int*)zalloc(nb, sizeof(int));
  datamunge_status st = DATAMUNGE_OK;
  if (!rep || !bdelta || !bacc || !newid || !order) st = oom();
  if (st == DATAMUNGE_OK) {
    for (size_t b = 0; b < nb; ++b) {
      rep[b] = -1;
      newid[b] = -1;
    }
    for (int s = 0; s < n; ++s)
      if (rep[block[s]] < 0) rep[block[s]] = s;
    for (size_t b = 0; b < nb; ++b) {
      bacc[b] = d->accept[rep[b]];
      for (size_t c = 0; c < k; ++c) bdelta[b * k + c] = block[d->targets[(size_t)rep[b] * k + c]];
    }
    const int bstart = block[d->start];
    size_t head = 0, tail = 0;
    newid[bstart] = 0;
    order[tail++] = bstart;
    int cnt = 1;
    while (head < tail) {
      const int b = order[head++];
      for (size_t c = 0; c < k; ++c) {
        const int x = bdelta[(size_t)b * k + c];
        if (newid[x] < 0) {
          newid[x] = cnt++;
          order[tail++] = x;
        }
      }
    }
    out->targets = (int*)zalloc((size_t)cnt * k, sizeof(int));
    out->accept = (char*)zalloc((size_t)cnt, 1);
    if (!out->targets || !out->accept) st = oom();
    else {
      out->num_states = cnt;
      out->num_symbols = K;
      out->start = 0;
      for (int i = 0; i < cnt; ++i) {
        const int b = order[i];
        out->accept[i] = bacc[b];
        for (size_t c = 0; c < k; ++c) out->targets[(size_t)i * k + c] = newid[bdelta[(size_t)b * k + c]];
      }
    }
  }
  datamunge_free(rep);
  datamunge_free(bdelta);
  datamunge_free(bacc);
  datamunge_free(newid);
  datamunge_free(order);
  if (st != DATAMUNGE_OK) datamunge_algorithms_CompleteDfa_free(out);
  return st;
}

/* ------------------------------------------------------------------ Moore */

static datamunge_status m_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Moore: count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status m_product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Moore: geometry overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status m_limit(size_t amount, size_t cap) {
  if (cap && amount > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Moore: policy limit exceeded");
  return DATAMUNGE_OK;
}

static datamunge_status m_capture(datamunge_algorithms_MooreTrace* t, size_t amount,
                                  const datamunge_algorithms_MooreOptions* o) {
  if (!t) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(m_add(t->captured_entries, amount, &next));
  DATAMUNGE_TRY(m_limit(next, o->max_trace_entries));
  t->captured_entries = next;
  return DATAMUNGE_OK;
}

datamunge_algorithms_MooreOptions datamunge_algorithms_MooreOptions_default(void) {
  const datamunge_algorithms_MooreOptions o = {100000, 1000000, 1000000};
  return o;
}

void datamunge_algorithms_MooreRun_free(datamunge_algorithms_MooreRun* r) {
  if (!r) return;
  datamunge_algorithms_CompleteDfa_free(&r->completed);
  datamunge_algorithms_CompleteDfa_free(&r->result);
  datamunge_free(r->partition);
  datamunge_free(r->block_offsets);
  datamunge_free(r->block_states);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_MooreTrace_free(datamunge_algorithms_MooreTrace* t) {
  if (!t) return;
  datamunge_algorithms_MooreRun_free(&t->run);
  datamunge_free(t->initial_partition);
  for (size_t i = 0; i < t->round_count; ++i) {
    datamunge_free(t->rounds[i].before);
    datamunge_free(t->rounds[i].signatures);
    datamunge_free(t->rounds[i].after);
  }
  datamunge_free(t->rounds);
  memset(t, 0, sizeof *t);
}

/* Signature class table: open addressing over distinct signatures stored row by row. */
typedef struct sig_table {
  int* keys;    /* distinct signatures, width ints each, in id order */
  int* slots;   /* id or -1 */
  size_t mask;
  size_t width;
  size_t size;
} sig_table;

static size_t sig_hash(const int* key, size_t width) {
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < width; ++i) {
    h ^= (uint32_t)key[i];
    h *= 1099511628211ULL;
  }
  h ^= h >> 29;
  return (size_t)h;
}

/* Lexicographic equality test counted like the original comparator (component pairs until a difference). */
static datamunge_status sig_equal(const int* a, const int* b, size_t width, datamunge_algorithms_MooreWork* w,
                                  int* equal) {
  DATAMUNGE_TRY(m_add(w->map_comparisons, 1, &w->map_comparisons));
  for (size_t i = 0; i < width; ++i) {
    DATAMUNGE_TRY(m_add(w->signature_components, 1, &w->signature_components));
    if (a[i] != b[i]) {
      *equal = 0;
      return DATAMUNGE_OK;
    }
  }
  *equal = 1;
  return DATAMUNGE_OK;
}

/* Returns the class id of @p key, inserting it as the next id when new. */
static datamunge_status sig_lookup(sig_table* t, const int* key, datamunge_algorithms_MooreWork* w, int* id) {
  size_t i = sig_hash(key, t->width) & t->mask;
  for (;;) {
    const int s = t->slots[i];
    if (s < 0) break;
    int eq = 0;
    DATAMUNGE_TRY(sig_equal(t->keys + (size_t)s * t->width, key, t->width, w, &eq));
    if (eq) {
      *id = s;
      return DATAMUNGE_OK;
    }
    i = (i + 1) & t->mask;
  }
  const int fresh = (int)t->size++;
  memcpy(t->keys + (size_t)fresh * t->width, key, t->width * sizeof(int));
  t->slots[i] = fresh;
  *id = fresh;
  return DATAMUNGE_OK;
}

typedef struct moore_ws {
  int* block;
  int* next;
  int* key;
  sig_table table;
  size_t round_cap;
} moore_ws;

static datamunge_status push_round(datamunge_algorithms_MooreTrace* t, moore_ws* ws,
                                   datamunge_algorithms_MooreRound* r) {
  if (t->round_count == ws->round_cap) {
    const size_t c = ws->round_cap ? 2 * ws->round_cap : 8;
    datamunge_algorithms_MooreRound* d =
        (datamunge_algorithms_MooreRound*)datamunge_realloc(t->rounds, c * sizeof *d);
    if (!d) return oom();
    t->rounds = d;
    ws->round_cap = c;
  }
  t->rounds[t->round_count++] = *r;
  memset(r, 0, sizeof *r);
  return DATAMUNGE_OK;
}

static datamunge_status moore_body(const datamunge_algorithms_DFA* in, const datamunge_algorithms_MooreOptions* o,
                                   datamunge_algorithms_MooreTrace* trace, moore_ws* ws,
                                   datamunge_algorithms_MooreRun* run) {
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(in));
  const bool sink = needs_sink(in);
  if (sink && in->num_states == INT_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Moore: sink state count overflow");
  size_t projected = 0, cells = 0;
  DATAMUNGE_TRY(m_add((size_t)in->num_states, sink ? 1 : 0, &projected));
  const size_t alphabet = (size_t)in->num_symbols;
  DATAMUNGE_TRY(m_limit(projected, o->max_states));
  DATAMUNGE_TRY(m_product(projected, alphabet, &cells));
  DATAMUNGE_TRY(m_limit(cells, o->max_transitions));
  DATAMUNGE_TRY(datamunge_algorithms_complete_dfa(in, &run->completed));
  const cdfa* d = &run->completed;
  const int n = d->num_states;
  const size_t un = (size_t)n, width = alphabet + 1;
  ws->block = (int*)zalloc(un, sizeof(int));
  ws->next = (int*)zalloc(un, sizeof(int));
  ws->key = (int*)zalloc(width, sizeof(int));
  size_t cap = 16;
  while (cap < 2 * un) cap *= 2;
  ws->table.keys = (int*)zalloc(un * width, sizeof(int));
  ws->table.slots = (int*)zalloc(cap, sizeof(int));
  ws->table.mask = cap - 1;
  ws->table.width = width;
  if (!ws->block || !ws->next || !ws->key || !ws->table.keys || !ws->table.slots) return oom();
  size_t ones = 0;
  for (int i = 0; i < n; ++i) {
    ws->block[i] = d->accept[i] ? 1 : 0;
    ones += (size_t)ws->block[i];
  }
  int current = (ones && ones < un) ? 2 : 1;
  if (trace) {
    DATAMUNGE_TRY(m_capture(trace, projected, o));
    if (!(trace->initial_partition = (int*)zalloc(un, sizeof(int)))) return oom();
    memcpy(trace->initial_partition, ws->block, un * sizeof(int));
  }
  datamunge_algorithms_MooreWork* w = &run->work;
  for (;;) {
    datamunge_algorithms_MooreRound record;
    memset(&record, 0, sizeof record);
    if (trace) {
      size_t a = 0, b = 0, c = 0, units = 0;
      DATAMUNGE_TRY(m_product(3, projected, &a));
      DATAMUNGE_TRY(m_add(alphabet, 1, &c));
      DATAMUNGE_TRY(m_product(projected, c, &b));
      DATAMUNGE_TRY(m_add(a, b, &units));
      DATAMUNGE_TRY(m_add(1, units, &units));
      DATAMUNGE_TRY(m_capture(trace, units, o));
      record.before = (int*)zalloc(un, sizeof(int));
      record.signatures = (int*)zalloc(un * width, sizeof(int));
      record.after = (int*)zalloc(un, sizeof(int));
      if (!record.before || !record.signatures || !record.after) {
        datamunge_free(record.before);
        datamunge_free(record.signatures);
        datamunge_free(record.after);
        return oom();
      }
      memcpy(record.before, ws->block, un * sizeof(int));
      record.blocks_before = current;
    }
    for (size_t i = 0; i <= ws->table.mask; ++i) ws->table.slots[i] = -1;
    ws->table.size = 0;
    datamunge_status st = DATAMUNGE_OK;
    for (int state = 0; state < n && st == DATAMUNGE_OK; ++state) {
      if ((st = m_add(w->state_visits, 1, &w->state_visits)) != DATAMUNGE_OK) break;
      ws->key[0] = ws->block[state];
      for (size_t symbol = 0; symbol < alphabet; ++symbol) {
        if ((st = m_add(w->transition_reads, 1, &w->transition_reads)) != DATAMUNGE_OK) break;
        ws->key[symbol + 1] = ws->block[d->targets[(size_t)state * alphabet + symbol]];
      }
      if (st != DATAMUNGE_OK) break;
      if (trace) memcpy(record.signatures + (size_t)state * width, ws->key, width * sizeof(int));
      st = sig_lookup(&ws->table, ws->key, w, &ws->next[state]);
    }
    const int count = (int)ws->table.size;
    const bool stable = count == current;
    if (st == DATAMUNGE_OK) st = m_add(w->rounds, 1, &w->rounds);
    if (st == DATAMUNGE_OK && trace) {
      memcpy(record.after, ws->next, un * sizeof(int));
      record.blocks_after = count;
      record.stable = stable;
      st = push_round(trace, ws, &record);
    }
    if (st != DATAMUNGE_OK) {
      datamunge_free(record.before);
      datamunge_free(record.signatures);
      datamunge_free(record.after);
      return st;
    }
    int* t = ws->block;
    ws->block = ws->next;
    ws->next = t;
    if (stable) break;
    current = count;
  }
  DATAMUNGE_TRY(build_from_blocks(d, ws->block, current, &run->result));
  run->block_count = current;
  run->block_offsets = (size_t*)zalloc((size_t)current + 1, sizeof(size_t));
  run->block_states = (int*)zalloc(un, sizeof(int));
  if (!run->block_offsets || !run->block_states) return oom();
  for (int s = 0; s < n; ++s) ++run->block_offsets[ws->block[s] + 1];
  for (int b = 0; b < current; ++b) run->block_offsets[b + 1] += run->block_offsets[b];
  size_t* fill = (size_t*)zalloc((size_t)current, sizeof(size_t));
  if (!fill) return oom();
  for (int s = 0; s < n; ++s) run->block_states[run->block_offsets[ws->block[s]] + fill[ws->block[s]]++] = s;
  datamunge_free(fill);
  run->partition = ws->block;
  ws->block = NULL;
  return DATAMUNGE_OK;
}

static datamunge_status moore(const datamunge_algorithms_DFA* in, const datamunge_algorithms_MooreOptions* options,
                              datamunge_algorithms_MooreTrace* trace, datamunge_algorithms_MooreRun* out) {
  const datamunge_algorithms_MooreOptions o = options ? *options : datamunge_algorithms_MooreOptions_default();
  moore_ws ws;
  memset(&ws, 0, sizeof ws);
  datamunge_algorithms_MooreRun run;
  memset(&run, 0, sizeof run);
  const datamunge_status st = moore_body(in, &o, trace, &ws, &run);
  datamunge_free(ws.block);
  datamunge_free(ws.next);
  datamunge_free(ws.key);
  datamunge_free(ws.table.keys);
  datamunge_free(ws.table.slots);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MooreRun_free(&run);
    return st;
  }
  *out = run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_moore_minimize_run(const datamunge_algorithms_DFA* dfa,
                                                        const datamunge_algorithms_MooreOptions* options,
                                                        datamunge_algorithms_MooreRun* out) {
  memset(out, 0, sizeof *out);
  return moore(dfa, options, NULL, out);
}

datamunge_status datamunge_algorithms_moore_minimize_trace(const datamunge_algorithms_DFA* dfa,
                                                          const datamunge_algorithms_MooreOptions* options,
                                                          datamunge_algorithms_MooreTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_MooreTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = moore(dfa, options, &t, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MooreTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

static datamunge_status new_dfa(int states, int symbols, cdfa* out) {
  memset(out, 0, sizeof *out);
  out->targets = (int*)zalloc((size_t)states * (size_t)symbols, sizeof(int));
  out->accept = (char*)zalloc((size_t)states, 1);
  if (!out->targets || !out->accept) {
    datamunge_algorithms_CompleteDfa_free(out);
    return oom();
  }
  out->num_states = states;
  out->num_symbols = symbols;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_moore_demo_dfa(cdfa* out) {
  static const int delta[12] = {1, 2, 0, 3, 4, 5, 4, 5, 4, 5, 5, 5};
  static const char accept[6] = {0, 0, 1, 1, 1, 0};
  DATAMUNGE_TRY(new_dfa(6, 2, out));
  memcpy(out->targets, delta, sizeof delta);
  memcpy(out->accept, accept, sizeof accept);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_moore_chain_dfa(int states, cdfa* out) {
  memset(out, 0, sizeof *out);
  if (states < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Moore chain: positive state count required");
  if (states > 100000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Moore chain: state cap exceeded");
  DATAMUNGE_TRY(new_dfa(states, 1, out));
  for (int i = 0; i < states; ++i) out->targets[i] = i + 1 < states - 1 ? i + 1 : states - 1;
  out->accept[states - 1] = 1;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Hopcroft */

static datamunge_status h_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status h_admit(size_t value, size_t cap) {
  if (cap && value > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft policy limit");
  return DATAMUNGE_OK;
}

static datamunge_status h_inc(size_t* v) { return h_add(*v, 1, v); }

static datamunge_status h_capture(datamunge_algorithms_HopcroftTrace* t, size_t amount,
                                  const datamunge_algorithms_HopcroftOptions* o) {
  if (!t) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(h_add(t->captured_entries, amount, &next));
  DATAMUNGE_TRY(h_admit(next, o->max_trace_entries));
  t->captured_entries = next;
  return DATAMUNGE_OK;
}

datamunge_algorithms_HopcroftOptions datamunge_algorithms_HopcroftOptions_default(void) {
  const datamunge_algorithms_HopcroftOptions o = {100000, 1000000, 1000000};
  return o;
}

static void set_free(sset* s) {
  datamunge_free(s->states);
  s->states = NULL;
  s->count = 0;
}

static datamunge_status set_copy(const sset* s, sset* out) {
  out->count = 0;
  out->states = NULL;
  if (!s->count) return DATAMUNGE_OK;
  out->states = (int*)datamunge_alloc(s->count * sizeof(int));
  if (!out->states) return oom();
  memcpy(out->states, s->states, s->count * sizeof(int));
  out->count = s->count;
  return DATAMUNGE_OK;
}

static datamunge_status set_from(const int* v, size_t n, sset* out) {
  const sset s = {(int*)(uintptr_t)v, n};
  return set_copy(&s, out);
}

static bool set_equal(const sset* a, const sset* b) {
  return a->count == b->count && (!a->count || memcmp(a->states, b->states, a->count * sizeof(int)) == 0);
}

void datamunge_algorithms_HopcroftRun_free(datamunge_algorithms_HopcroftRun* r) {
  if (!r) return;
  datamunge_algorithms_CompleteDfa_free(&r->result);
  datamunge_free(r->blocks);
  memset(r, 0, sizeof *r);
}

static void pass_free(datamunge_algorithms_HopcroftPass* p) {
  set_free(&p->splitter);
  set_free(&p->predecessors);
  for (size_t i = 0; i < p->split_count; ++i) {
    set_free(&p->splits[i].parent);
    set_free(&p->splits[i].inside);
    set_free(&p->splits[i].outside);
  }
  datamunge_free(p->splits);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_HopcroftTrace_free(datamunge_algorithms_HopcroftTrace* t) {
  if (!t) return;
  datamunge_algorithms_HopcroftRun_free(&t->run);
  for (size_t i = 0; i < t->initial_block_count; ++i) set_free(&t->initial_blocks[i]);
  datamunge_free(t->initial_blocks);
  for (size_t i = 0; i < t->pass_count; ++i) pass_free(&t->passes[i]);
  datamunge_free(t->passes);
  memset(t, 0, sizeof *t);
}

/* Growable list of sets. */
typedef struct set_list {
  sset* v;
  size_t size, cap;
} set_list;

static void list_free(set_list* l) {
  for (size_t i = 0; i < l->size; ++i) set_free(&l->v[i]);
  datamunge_free(l->v);
  memset(l, 0, sizeof *l);
}

/* Appends @p s, taking ownership (freed on failure). */
static datamunge_status list_push(set_list* l, sset* s) {
  if (l->size == l->cap) {
    const size_t c = l->cap ? 2 * l->cap : 8;
    sset* d = (sset*)datamunge_realloc(l->v, c * sizeof *d);
    if (!d) {
      set_free(s);
      return oom();
    }
    l->v = d;
    l->cap = c;
  }
  l->v[l->size++] = *s;
  s->states = NULL;
  s->count = 0;
  return DATAMUNGE_OK;
}

static int cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

typedef struct hop_ws {
  size_t* offsets; /* (c * n + t) inverse-list offsets */
  int* sources;
  set_list P, W, newP;
  sset A;
  char* inX;
  int* X;
  int* inter;
  int* diff;
  size_t pass_cap;
  datamunge_algorithms_HopcroftPass pass;
  size_t split_cap;
} hop_ws;

static datamunge_status push_split(hop_ws* ws, const sset* Y, const int* inter, size_t ni, const int* diff, size_t nd,
                                   datamunge_algorithms_HopcroftSchedule schedule) {
  datamunge_algorithms_HopcroftPass* p = &ws->pass;
  if (p->split_count == ws->split_cap) {
    const size_t c = ws->split_cap ? 2 * ws->split_cap : 4;
    datamunge_algorithms_HopcroftSplit* d =
        (datamunge_algorithms_HopcroftSplit*)datamunge_realloc(p->splits, c * sizeof *d);
    if (!d) return oom();
    p->splits = d;
    ws->split_cap = c;
  }
  datamunge_algorithms_HopcroftSplit* s = &p->splits[p->split_count];
  memset(s, 0, sizeof *s);
  ++p->split_count;
  s->schedule = schedule;
  DATAMUNGE_TRY(set_copy(Y, &s->parent));
  DATAMUNGE_TRY(set_from(inter, ni, &s->inside));
  return set_from(diff, nd, &s->outside);
}

static datamunge_status push_pass(datamunge_algorithms_HopcroftTrace* t, hop_ws* ws) {
  if (t->pass_count == ws->pass_cap) {
    const size_t c = ws->pass_cap ? 2 * ws->pass_cap : 16;
    datamunge_algorithms_HopcroftPass* d =
        (datamunge_algorithms_HopcroftPass*)datamunge_realloc(t->passes, c * sizeof *d);
    if (!d) return oom();
    t->passes = d;
    ws->pass_cap = c;
  }
  t->passes[t->pass_count++] = ws->pass;
  memset(&ws->pass, 0, sizeof ws->pass);
  ws->split_cap = 0;
  return DATAMUNGE_OK;
}

/* Splits every block of P by the marked preimage X. */
static datamunge_status refine(hop_ws* ws, datamunge_algorithms_HopcroftWork* w,
                               datamunge_algorithms_HopcroftTrace* trace,
                               const datamunge_algorithms_HopcroftOptions* o) {
  set_list* P = &ws->P;
  set_list* W = &ws->W;
  set_list* newP = &ws->newP;
  newP->size = 0;
  for (size_t b = 0; b < P->size; ++b) {
    sset* Y = &P->v[b];
    DATAMUNGE_TRY(h_inc(&w->partition_blocks));
    size_t ni = 0, nd = 0;
    for (size_t i = 0; i < Y->count; ++i) {
      const int y = Y->states[i];
      if (ws->inX[y]) ws->inter[ni++] = y;
      else ws->diff[nd++] = y;
      DATAMUNGE_TRY(h_inc(&w->partition_states));
    }
    if (ni && nd) {
      DATAMUNGE_TRY(h_inc(&w->splits));
      sset in, out;
      DATAMUNGE_TRY(set_from(ws->inter, ni, &in));
      DATAMUNGE_TRY(list_push(newP, &in));
      DATAMUNGE_TRY(set_from(ws->diff, nd, &out));
      DATAMUNGE_TRY(list_push(newP, &out));
      size_t wit = 0;
      for (; wit < W->size; ++wit) {
        DATAMUNGE_TRY(h_inc(&w->worklist_candidates));
        if (set_equal(&W->v[wit], Y)) break;
      }
      const bool pending = wit != W->size;
      const datamunge_algorithms_HopcroftSchedule schedule =
          pending ? DATAMUNGE_ALGORITHMS_HOPCROFT_BOTH
                  : (ni <= nd ? DATAMUNGE_ALGORITHMS_HOPCROFT_INSIDE : DATAMUNGE_ALGORITHMS_HOPCROFT_OUTSIDE);
      if (trace) {
        size_t units = 0;
        DATAMUNGE_TRY(h_add(ni, nd, &units));
        DATAMUNGE_TRY(h_add(Y->count, units, &units));
        DATAMUNGE_TRY(h_add(1, units, &units));
        DATAMUNGE_TRY(h_capture(trace, units, o));
        DATAMUNGE_TRY(push_split(ws, Y, ws->inter, ni, ws->diff, nd, schedule));
      }
      if (pending) {
        sset rep, extra;
        DATAMUNGE_TRY(set_from(ws->inter, ni, &rep));
        set_free(&W->v[wit]);
        W->v[wit] = rep;
        DATAMUNGE_TRY(set_from(ws->diff, nd, &extra));
        DATAMUNGE_TRY(list_push(W, &extra));
      } else {
        sset smaller;
        if (ni <= nd) DATAMUNGE_TRY(set_from(ws->inter, ni, &smaller));
        else DATAMUNGE_TRY(set_from(ws->diff, nd, &smaller));
        DATAMUNGE_TRY(list_push(W, &smaller));
      }
      set_free(Y);
    } else {
      DATAMUNGE_TRY(list_push(newP, Y));
    }
  }
  /* newP becomes P; the old P's sets were all moved or freed */
  const set_list t = *P;
  *P = *newP;
  *newP = t;
  newP->size = 0;
  return DATAMUNGE_OK;
}

static datamunge_status hopcroft_body(const datamunge_algorithms_DFA* in,
                                      const datamunge_algorithms_HopcroftOptions* o,
                                      datamunge_algorithms_HopcroftTrace* trace, hop_ws* ws, cdfa* completed,
                                      datamunge_algorithms_HopcroftRun* run) {
  DATAMUNGE_TRY(datamunge_algorithms_validate_dfa(in));
  const bool sink = needs_sink(in);
  if (sink && in->num_states == INT_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Hopcroft sink count");
  size_t projected = 0;
  DATAMUNGE_TRY(h_add((size_t)in->num_states, sink ? 1 : 0, &projected));
  const size_t alphabet = (size_t)in->num_symbols;
  if (alphabet && projected > SIZE_MAX / alphabet)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft transition count");
  DATAMUNGE_TRY(h_admit(projected, o->max_states));
  DATAMUNGE_TRY(h_admit(projected * alphabet, o->max_transitions));
  DATAMUNGE_TRY(datamunge_algorithms_complete_dfa(in, completed));
  const cdfa* d = completed;
  const int n = d->num_states, K = d->num_symbols;
  const size_t un = (size_t)n, k = (size_t)K;
  run->completed_states = projected;
  datamunge_algorithms_HopcroftWork* w = &run->work;
  ws->offsets = (size_t*)zalloc(k * un + 1, sizeof(size_t));
  ws->sources = (int*)zalloc(un * k, sizeof(int));
  ws->inX = (char*)zalloc(un, 1);
  ws->X = (int*)zalloc(un, sizeof(int));
  ws->inter = (int*)zalloc(un, sizeof(int));
  ws->diff = (int*)zalloc(un, sizeof(int));
  if (!ws->offsets || !ws->sources || !ws->inX || !ws->X || !ws->inter || !ws->diff) return oom();
  for (size_t s = 0; s < un; ++s)
    for (size_t c = 0; c < k; ++c) ++ws->offsets[c * un + (size_t)d->targets[s * k + c] + 1];
  for (size_t i = 0; i < k * un; ++i) ws->offsets[i + 1] += ws->offsets[i];
  {
    size_t* fill = (size_t*)zalloc(k * un, sizeof(size_t));
    if (!fill) return oom();
    for (size_t s = 0; s < un; ++s)
      for (size_t c = 0; c < k; ++c) {
        const size_t list = c * un + (size_t)d->targets[s * k + c];
        ws->sources[ws->offsets[list] + fill[list]++] = (int)s;
        const datamunge_status st = h_inc(&w->prepared_transitions);
        if (st != DATAMUNGE_OK) {
          datamunge_free(fill);
          return st;
        }
      }
    datamunge_free(fill);
  }
  {
    size_t nf = 0, nn = 0;
    for (int s = 0; s < n; ++s) {
      if (d->accept[s]) ws->inter[nf++] = s;
      else ws->diff[nn++] = s;
    }
    sset s1, s2;
    if (nf) {
      DATAMUNGE_TRY(set_from(ws->inter, nf, &s1));
      DATAMUNGE_TRY(list_push(&ws->P, &s1));
      DATAMUNGE_TRY(set_from(ws->inter, nf, &s2));
      DATAMUNGE_TRY(list_push(&ws->W, &s2));
    }
    if (nn) {
      DATAMUNGE_TRY(set_from(ws->diff, nn, &s1));
      DATAMUNGE_TRY(list_push(&ws->P, &s1));
      DATAMUNGE_TRY(set_from(ws->diff, nn, &s2));
      DATAMUNGE_TRY(list_push(&ws->W, &s2));
    }
  }
  if (trace) {
    size_t units = 0;
    DATAMUNGE_TRY(h_add(projected, ws->P.size, &units));
    DATAMUNGE_TRY(h_capture(trace, units, o));
    trace->initial_blocks = (sset*)zalloc(ws->P.size, sizeof(sset));
    if (!trace->initial_blocks) return oom();
    for (size_t b = 0; b < ws->P.size; ++b) {
      DATAMUNGE_TRY(set_copy(&ws->P.v[b], &trace->initial_blocks[b]));
      ++trace->initial_block_count;
    }
  }
  while (ws->W.size) {
    ws->A = ws->W.v[--ws->W.size];
    DATAMUNGE_TRY(h_inc(&w->splitter_pops));
    for (int c = 0; c < K; ++c) {
      DATAMUNGE_TRY(h_inc(&w->symbol_passes));
      size_t nx = 0;
      for (size_t i = 0; i < ws->A.count; ++i) {
        const size_t t = (size_t)ws->A.states[i], list = (size_t)c * un + t;
        DATAMUNGE_TRY(h_inc(&w->predecessor_targets));
        for (size_t e = ws->offsets[list]; e < ws->offsets[list + 1]; ++e) {
          const int s = ws->sources[e];
          if (!ws->inX[s]) {
            ws->inX[s] = 1;
            ws->X[nx++] = s;
          }
          DATAMUNGE_TRY(h_inc(&w->predecessor_edges));
        }
      }
      qsort(ws->X, nx, sizeof(int), cmp_int);
      datamunge_status st = DATAMUNGE_OK;
      if (trace) {
        size_t units = 0;
        st = h_add(ws->A.count, nx, &units);
        if (st == DATAMUNGE_OK) st = h_add(1, units, &units);
        if (st == DATAMUNGE_OK) st = h_capture(trace, units, o);
        if (st == DATAMUNGE_OK) {
          ws->pass.pop_index = w->splitter_pops;
          ws->pass.symbol = c;
          st = set_copy(&ws->A, &ws->pass.splitter);
        }
        if (st == DATAMUNGE_OK) st = set_from(ws->X, nx, &ws->pass.predecessors);
      }
      if (st == DATAMUNGE_OK && nx) st = refine(ws, w, trace, o);
      for (size_t i = 0; i < nx; ++i) ws->inX[ws->X[i]] = 0;
      if (st == DATAMUNGE_OK && trace) st = push_pass(trace, ws);
      if (st != DATAMUNGE_OK) return st;
    }
    set_free(&ws->A);
  }
  run->blocks = (int*)zalloc(un, sizeof(int));
  if (!run->blocks) return oom();
  for (size_t b = 0; b < ws->P.size; ++b)
    for (size_t i = 0; i < ws->P.v[b].count; ++i) run->blocks[ws->P.v[b].states[i]] = (int)b;
  return build_from_blocks(d, run->blocks, (int)ws->P.size, &run->result);
}

static datamunge_status hopcroft(const datamunge_algorithms_DFA* in,
                                 const datamunge_algorithms_HopcroftOptions* options,
                                 datamunge_algorithms_HopcroftTrace* trace, datamunge_algorithms_HopcroftRun* out) {
  const datamunge_algorithms_HopcroftOptions o =
      options ? *options : datamunge_algorithms_HopcroftOptions_default();
  hop_ws ws;
  memset(&ws, 0, sizeof ws);
  cdfa completed;
  memset(&completed, 0, sizeof completed);
  datamunge_algorithms_HopcroftRun run;
  memset(&run, 0, sizeof run);
  const datamunge_status st = hopcroft_body(in, &o, trace, &ws, &completed, &run);
  datamunge_algorithms_CompleteDfa_free(&completed);
  datamunge_free(ws.offsets);
  datamunge_free(ws.sources);
  datamunge_free(ws.inX);
  datamunge_free(ws.X);
  datamunge_free(ws.inter);
  datamunge_free(ws.diff);
  list_free(&ws.P);
  list_free(&ws.W);
  list_free(&ws.newP);
  set_free(&ws.A);
  pass_free(&ws.pass);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HopcroftRun_free(&run);
    return st;
  }
  *out = run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopcroft_minimize_run(const datamunge_algorithms_DFA* dfa,
                                                           const datamunge_algorithms_HopcroftOptions* options,
                                                           datamunge_algorithms_HopcroftRun* out) {
  memset(out, 0, sizeof *out);
  return hopcroft(dfa, options, NULL, out);
}

datamunge_status datamunge_algorithms_hopcroft_minimize_trace(const datamunge_algorithms_DFA* dfa,
                                                             const datamunge_algorithms_HopcroftOptions* options,
                                                             datamunge_algorithms_HopcroftTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_HopcroftTrace t;
  memset(&t, 0, sizeof t);
  const datamunge_status st = hopcroft(dfa, options, &t, &t.run);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HopcroftTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
