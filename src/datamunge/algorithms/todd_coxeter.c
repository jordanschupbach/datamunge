/** @file todd_coxeter.c
 *  @brief Coset enumeration with union-find coincidences (C port of todd_coxeter.cpp).
 *
 *  A resource limit is not an error: it sets E.limit and unwinds with a non-OK status (without a
 *  library error message) to the main loop, which then finalizes an unresolved run. */
#include <datamunge/algorithms/todd_coxeter.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_ToddOptions datamunge_algorithms_ToddOptions_default(void) {
  datamunge_algorithms_ToddOptions o = {200000, 2000000, 20000000, 1000000, 1000000};
  return o;
}

void datamunge_algorithms_ToddRun_free(datamunge_algorithms_ToddRun* run) {
  size_t k;
  if (!run) return;
  for (k = 0; k < run->step_count; ++k) datamunge_free(run->steps[k].word);
  datamunge_free(run->steps);
  datamunge_free(run->table);
  datamunge_free(run->representatives);
  datamunge_free(run->live);
  datamunge_free(run->compact_table);
  memset(run, 0, sizeof *run);
}

typedef struct Pair {
  int x, y;
} Pair;

typedef struct E {
  int columns;
  const datamunge_algorithms_ToddOptions* o;
  datamunge_algorithms_ToddRun* r;
  int capture;
  int* parent;
  size_t row_cap, step_cap;
  size_t alive, revision, retained;
  const char* limit;
} E;

#define LIMIT(e, reason)            \
  do {                              \
    (e)->limit = (reason);          \
    return DATAMUNGE_LENGTH_ERROR;  \
  } while (0)

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Todd: out of memory"); }

static datamunge_status tick(E* e) {
  if (e->r->operations == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd counter capacity");
  if (e->o->max_operations && e->r->operations >= e->o->max_operations) LIMIT(e, "operation limit");
  ++e->r->operations;
  return DATAMUNGE_OK;
}

static datamunge_status record(E* e, const char* action, int a, int b, int symbol, const int* word, size_t wn) {
  datamunge_algorithms_ToddRun* r = e->r;
  datamunge_algorithms_ToddStep* s;
  size_t mh = e->o->max_history_values;
  if (!e->capture) return DATAMUNGE_OK;
  if (wn == SIZE_MAX || e->retained > SIZE_MAX - wn - 1 || (mh && (e->retained > mh || wn + 1 > mh - e->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd history");
  e->retained += wn + 1;
  if (r->step_count == e->step_cap) {
    size_t cap = e->step_cap ? 2 * e->step_cap : 64;
    datamunge_algorithms_ToddStep* g = (datamunge_algorithms_ToddStep*)datamunge_realloc(r->steps, cap * sizeof *g);
    if (!g) return oom();
    r->steps = g;
    e->step_cap = cap;
  }
  s = &r->steps[r->step_count];
  s->word = NULL;
  if (wn) {
    s->word = (int*)datamunge_alloc(wn * sizeof(int));
    if (!s->word) return oom();
    memcpy(s->word, word, wn * sizeof(int));
  }
  ++r->step_count;
  s->action = action;
  s->coset = a;
  s->other = b;
  s->symbol = symbol;
  s->defined = r->rows;
  s->live = e->alive;
  s->word_size = wn;
  return DATAMUNGE_OK;
}

static datamunge_status rep(E* e, int a, int* out) {
  DATAMUNGE_TRY(tick(e));
  while (e->parent[a] != a) {
    DATAMUNGE_TRY(tick(e));
    e->parent[a] = e->parent[e->parent[a]];
    a = e->parent[a];
  }
  *out = a;
  return DATAMUNGE_OK;
}

static int final_rep(const E* e, int a) {
  while (e->parent[a] != a) a = e->parent[a];
  return a;
}

#define CELL(e, row, sym) ((e)->r->table[(size_t)(row) * (size_t)(e)->columns + (size_t)(sym)])

static datamunge_status define(E* e, int* out) {
  datamunge_algorithms_ToddRun* r = e->r;
  size_t n = r->rows, cols = (size_t)e->columns, k;
  DATAMUNGE_TRY(tick(e));
  if (n >= e->o->max_cosets) LIMIT(e, "coset limit");
  if (n >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd int rows");
  if (cols && n + 1 > SIZE_MAX / cols) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd table capacity");
  if (e->o->max_table_cells && (n + 1) * cols > e->o->max_table_cells) LIMIT(e, "table limit");
  if (n == e->row_cap) {
    size_t cap = e->row_cap ? 2 * e->row_cap : 16;
    int* p = (int*)datamunge_realloc(e->parent, cap * sizeof(int));
    if (!p) return oom();
    e->parent = p;
    if (cols) {
      int* t = (int*)datamunge_realloc(r->table, cap * cols * sizeof(int));
      if (!t) return oom();
      r->table = t;
    }
    e->row_cap = cap;
  }
  for (k = 0; k < cols; ++k) r->table[n * cols + k] = -1;
  e->parent[n] = (int)n;
  r->rows = n + 1;
  ++e->alive;
  ++e->revision;
  ++r->definitions;
  DATAMUNGE_TRY(record(e, "define", (int)n, -1, -1, NULL, 0));
  *out = (int)n;
  return DATAMUNGE_OK;
}

static datamunge_status merge(E* e, int a, int b) {
  Pair* queue;
  size_t qn = 1, qcap = 16;
  datamunge_status st = DATAMUNGE_OK;
  queue = (Pair*)datamunge_alloc(qcap * sizeof(Pair));
  if (!queue) return oom();
  queue[0].x = a;
  queue[0].y = b;
  while (qn) {
    int x, y, symbol;
    if ((st = tick(e)) != DATAMUNGE_OK) break;
    x = queue[qn - 1].x;
    y = queue[qn - 1].y;
    --qn;
    if ((st = rep(e, x, &x)) != DATAMUNGE_OK) break;
    if ((st = rep(e, y, &y)) != DATAMUNGE_OK) break;
    if (x == y) continue;
    if (x > y) {
      int t = x;
      x = y;
      y = t;
    }
    e->parent[y] = x;
    --e->alive;
    ++e->revision;
    ++e->r->coincidences;
    if ((st = record(e, "merge", x, y, -1, NULL, 0)) != DATAMUNGE_OK) break;
    for (symbol = 0; symbol < e->columns; ++symbol) {
      int from, to;
      if ((st = tick(e)) != DATAMUNGE_OK) goto out;
      from = CELL(e, y, symbol);
      to = CELL(e, x, symbol);
      if (from < 0) continue;
      if (to < 0) {
        int v;
        if ((st = rep(e, from, &v)) != DATAMUNGE_OK) goto out;
        CELL(e, x, symbol) = v;
        ++e->revision;
        if ((st = record(e, "link", x, v, symbol, NULL, 0)) != DATAMUNGE_OK) goto out;
      } else {
        int u, v;
        if ((st = rep(e, to, &u)) != DATAMUNGE_OK) goto out;
        if ((st = rep(e, from, &v)) != DATAMUNGE_OK) goto out;
        if (u != v) {
          if (qn == qcap) {
            Pair* g = (Pair*)datamunge_realloc(queue, 2 * qcap * sizeof(Pair));
            if (!g) {
              st = oom();
              goto out;
            }
            queue = g;
            qcap *= 2;
          }
          queue[qn].x = u;
          queue[qn].y = v;
          ++qn;
        }
      }
    }
  }
out:
  datamunge_free(queue);
  return st;
}

static datamunge_status link_cosets(E* e, int a, int symbol, int b) {
  DATAMUNGE_TRY(tick(e));
  DATAMUNGE_TRY(rep(e, a, &a));
  DATAMUNGE_TRY(rep(e, b, &b));
  if (CELL(e, a, symbol) >= 0) DATAMUNGE_TRY(merge(e, CELL(e, a, symbol), b));
  DATAMUNGE_TRY(rep(e, a, &a));
  DATAMUNGE_TRY(rep(e, b, &b));
  if (CELL(e, b, symbol ^ 1) >= 0) DATAMUNGE_TRY(merge(e, CELL(e, b, symbol ^ 1), a));
  DATAMUNGE_TRY(rep(e, a, &a));
  DATAMUNGE_TRY(rep(e, b, &b));
  if (CELL(e, a, symbol) != b || CELL(e, b, symbol ^ 1) != a) {
    CELL(e, a, symbol) = b;
    CELL(e, b, symbol ^ 1) = a;
    ++e->revision;
    DATAMUNGE_TRY(record(e, "link", a, b, symbol, NULL, 0));
  }
  return DATAMUNGE_OK;
}

static datamunge_status image(E* e, int a, int symbol, int* out) {
  int v;
  DATAMUNGE_TRY(rep(e, a, &a));
  v = CELL(e, a, symbol);
  if (v < 0) {
    *out = -1;
    return DATAMUNGE_OK;
  }
  return rep(e, v, out);
}

static datamunge_status scan(E* e, int start, const int* word, size_t wn, const char* kind) {
  int f, b;
  size_t i = 0, j = wn;
  DATAMUNGE_TRY(tick(e));
  ++e->r->word_scans;
  DATAMUNGE_TRY(rep(e, start, &start));
  DATAMUNGE_TRY(record(e, kind, start, -1, -1, word, wn));
  if (!wn) return DATAMUNGE_OK;
  f = start;
  b = start;
  for (;;) {
    int fresh;
    DATAMUNGE_TRY(tick(e));
    while (i < j) {
      int next;
      DATAMUNGE_TRY(image(e, f, word[i], &next));
      if (next < 0) break;
      f = next;
      ++i;
      ++e->r->symbol_visits;
    }
    if (i == j) {
      int s;
      DATAMUNGE_TRY(rep(e, start, &s));
      return merge(e, f, s);
    }
    while (j > i) {
      int next;
      DATAMUNGE_TRY(image(e, b, word[j - 1] ^ 1, &next));
      if (next < 0) break;
      b = next;
      --j;
      ++e->r->symbol_visits;
    }
    if (i == j) return merge(e, f, b);
    if (j - i == 1) return link_cosets(e, f, word[i], b);
    DATAMUNGE_TRY(define(e, &fresh));
    DATAMUNGE_TRY(link_cosets(e, f, word[i], fresh));
    DATAMUNGE_TRY(rep(e, f, &f));
    DATAMUNGE_TRY(rep(e, b, &b));
  }
}

static datamunge_status finalize(E* e) {
  datamunge_algorithms_ToddRun* r = e->r;
  size_t n = r->rows, cols = (size_t)e->columns, i, k;
  int* compact;
  r->representatives = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  r->live = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  compact = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
  if (!r->representatives || !r->live || !compact) {
    datamunge_free(compact);
    return oom();
  }
  for (i = 0; i < n; ++i) {
    compact[i] = -1;
    r->representatives[i] = final_rep(e, (int)i);
    if (r->representatives[i] == (int)i) {
      compact[i] = (int)r->live_count;
      r->live[r->live_count++] = (int)i;
    }
  }
  for (i = 0; i < n * cols; ++i)
    if (r->table[i] >= 0) r->table[i] = final_rep(e, r->table[i]);
  if (r->closed) {
    r->index = (long long)r->live_count;
    r->compact_table = (int*)datamunge_alloc((r->live_count * cols != 0 ? r->live_count * cols : 1) * sizeof(int));
    if (!r->compact_table) {
      datamunge_free(compact);
      return oom();
    }
    for (i = 0; i < r->live_count; ++i)
      for (k = 0; k < cols; ++k) {
        int v = r->table[(size_t)r->live[i] * cols + k];
        if (v < 0) {
          datamunge_free(compact);
          return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Todd closed row has gap");
        }
        r->compact_table[i * cols + k] = compact[v];
      }
  }
  datamunge_free(compact);
  return DATAMUNGE_OK;
}

/* Converts signed words to internal symbols, checking totals word by word. */
static datamunge_status symbols(datamunge_algorithms_ToddWords words, int ngen, size_t* total,
                                const datamunge_algorithms_ToddOptions* o, int** out) {
  size_t w, i, all = 0, pos = 0;
  int* conv;
  *out = NULL;
  for (w = 0; w < words.count; ++w) all += words.sizes[w] > SIZE_MAX - all ? 0 : words.sizes[w];
  conv = (int*)datamunge_alloc((all ? all : 1) * sizeof(int));
  if (!conv) return oom();
  for (w = 0; w < words.count; ++w) {
    if (words.sizes[w] > SIZE_MAX - *total) {
      datamunge_free(conv);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd words capacity");
    }
    *total += words.sizes[w];
    if (o->max_word_symbols && *total > o->max_word_symbols) {
      datamunge_free(conv);
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd complete words");
    }
    for (i = 0; i < words.sizes[w]; ++i) {
      int v = words.words[w][i];
      long long magnitude = v < 0 ? -(long long)v : v;
      if (!magnitude || magnitude > ngen) {
        datamunge_free(conv);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Todd signed generator");
      }
      conv[pos++] = 2 * (int)(magnitude - 1) + (v < 0);
    }
  }
  *out = conv;
  return DATAMUNGE_OK;
}

static datamunge_status execute(int ngen, datamunge_algorithms_ToddWords relators, datamunge_algorithms_ToddWords subgroup,
                                const datamunge_algorithms_ToddOptions* options, int capture,
                                datamunge_algorithms_ToddRun* out) {
  datamunge_algorithms_ToddOptions o = options ? *options : datamunge_algorithms_ToddOptions_default();
  datamunge_algorithms_ToddRun r;
  datamunge_status st;
  size_t total = 0, w, *rel_off = NULL, *sub_off = NULL;
  int *rel = NULL, *sub = NULL, dummy;
  E e;
  memset(out, 0, sizeof *out);
  if (ngen < 0 || ngen > INT_MAX / 2 || !o.max_cosets)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Todd generator/coset controls");
  if (o.max_cosets > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd int coset capacity");
  DATAMUNGE_TRY(symbols(relators, ngen, &total, &o, &rel));
  if ((st = symbols(subgroup, ngen, &total, &o, &sub)) != DATAMUNGE_OK) {
    datamunge_free(rel);
    return st;
  }
  rel_off = (size_t*)datamunge_alloc((relators.count + 1) * sizeof(size_t));
  sub_off = (size_t*)datamunge_alloc((subgroup.count + 1) * sizeof(size_t));
  memset(&r, 0, sizeof r);
  memset(&e, 0, sizeof e);
  if (!rel_off || !sub_off) {
    st = oom();
    goto fail;
  }
  rel_off[0] = 0;
  for (w = 0; w < relators.count; ++w) rel_off[w + 1] = rel_off[w] + relators.sizes[w];
  sub_off[0] = 0;
  for (w = 0; w < subgroup.count; ++w) sub_off[w + 1] = sub_off[w] + subgroup.sizes[w];
  r.index = -1;
  r.columns = (size_t)(2 * ngen);
  e.columns = 2 * ngen;
  e.o = &o;
  e.r = &r;
  e.capture = capture;
#define STEP(expr)                    \
  do {                                \
    if ((st = (expr)) != DATAMUNGE_OK) \
      goto stopped;                   \
  } while (0)
  STEP(define(&e, &dummy));
  for (;;) {
    size_t before = e.revision, c;
    for (w = 0; w < subgroup.count; ++w) STEP(scan(&e, 0, sub + sub_off[w], subgroup.sizes[w], "subgroup"));
    for (c = 0; c < r.rows; ++c) {
      int x, rc;
      STEP(rep(&e, (int)c, &rc));
      if (rc != (int)c) continue;
      for (w = 0; w < relators.count; ++w) STEP(scan(&e, (int)c, rel + rel_off[w], relators.sizes[w], "relator"));
      STEP(rep(&e, (int)c, &rc));
      if (rc != (int)c) continue;
      for (x = 0; x < e.columns; ++x) {
        int im;
        STEP(rep(&e, (int)c, &rc));
        if (rc != (int)c) break;
        STEP(image(&e, (int)c, x, &im));
        if (im < 0) {
          int fresh;
          STEP(define(&e, &fresh));
          STEP(link_cosets(&e, (int)c, x, fresh));
          for (w = 0; w < relators.count; ++w)
            STEP(scan(&e, (int)c, rel + rel_off[w], relators.sizes[w], "relator"));
        }
      }
    }
    if (e.revision == before) {
      r.closed = true;
      r.stop = "complete";
      break;
    }
  }
#undef STEP
  st = DATAMUNGE_OK;
stopped:
  if (st != DATAMUNGE_OK) {
    if (!e.limit) goto fail;
    r.stop = e.limit;
  }
  if ((st = finalize(&e)) != DATAMUNGE_OK) goto fail;
  datamunge_free(e.parent);
  datamunge_free(rel);
  datamunge_free(sub);
  datamunge_free(rel_off);
  datamunge_free(sub_off);
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_free(e.parent);
  datamunge_free(rel);
  datamunge_free(sub);
  datamunge_free(rel_off);
  datamunge_free(sub_off);
  datamunge_algorithms_ToddRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_todd_coxeter_run(int ngen, datamunge_algorithms_ToddWords relators,
                                                       datamunge_algorithms_ToddWords subgroup,
                                                       const datamunge_algorithms_ToddOptions* options,
                                                       datamunge_algorithms_ToddRun* out) {
  return execute(ngen, relators, subgroup, options, 0, out);
}

datamunge_status datamunge_algorithms_todd_coxeter_trace(int ngen, datamunge_algorithms_ToddWords relators,
                                                         datamunge_algorithms_ToddWords subgroup,
                                                         const datamunge_algorithms_ToddOptions* options,
                                                         datamunge_algorithms_ToddRun* out) {
  return execute(ngen, relators, subgroup, options, 1, out);
}

datamunge_status datamunge_algorithms_todd_coxeter_index(int ngen, datamunge_algorithms_ToddWords relators,
                                                         datamunge_algorithms_ToddWords subgroup, long long max_cosets,
                                                         long long* out) {
  datamunge_algorithms_ToddOptions o = datamunge_algorithms_ToddOptions_default();
  datamunge_algorithms_ToddRun r;
  if (max_cosets <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Todd positive coset cap");
  if (max_cosets > INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Todd int coset cap");
  o.max_cosets = (size_t)max_cosets;
  DATAMUNGE_TRY(datamunge_algorithms_todd_coxeter_run(ngen, relators, subgroup, &o, &r));
  *out = r.index;
  datamunge_algorithms_ToddRun_free(&r);
  return DATAMUNGE_OK;
}
