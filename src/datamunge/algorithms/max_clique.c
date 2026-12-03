/* Canonical colouring-bound maximum clique search with optional capture. */
#include <datamunge/algorithms/max_clique.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_MaxCliqueAnalysis Analysis;
typedef datamunge_algorithms_MaxCliqueTrace Trace;
typedef datamunge_algorithms_MaxCliqueGraph Graph;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t* a, size_t b) {
  if (b > SIZE_MAX - *a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "maximum-clique count geometry"), DATAMUNGE_LENGTH_ERROR;
  *a += b;
  return DATAMUNGE_OK;
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

static int* dup_ints(const int* p, size_t n) {
  if (n > SIZE_MAX / sizeof(int)) return NULL;
  int* out = (int*)datamunge_alloc(n ? n * sizeof(int) : 1);
  if (out && n) memcpy(out, p, n * sizeof(int));
  return out;
}

typedef struct model {
  char* matrix; /* n x n */
  size_t n;
  size_t entries;
  size_t edges;
} model;

static datamunge_status build_model(int n, size_t rows, const size_t* offsets, const int* neighbours, model* m) {
  memset(m, 0, sizeof *m);
  if (n < 0 || rows != (size_t)n)
    return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "maximum-clique row count"), DATAMUNGE_INVALID_ARGUMENT;
  m->entries = (size_t)n;
  for (size_t u = 0; u < rows; ++u) {
    DATAMUNGE_TRY(add(&m->entries, offsets[u + 1] - offsets[u]));
    for (size_t k = offsets[u]; k < offsets[u + 1]; ++k)
      if (neighbours[k] < 0 || neighbours[k] >= n)
        return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "maximum-clique neighbour"), DATAMUNGE_INVALID_ARGUMENT;
  }
  const size_t size = (size_t)n;
  if (size && size > SIZE_MAX / size)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "maximum-clique matrix geometry"), DATAMUNGE_LENGTH_ERROR;
  m->n = size;
  m->matrix = (char*)datamunge_calloc(size ? size * size : 1, 1);
  if (!m->matrix) return no_memory();
  for (size_t u = 0; u < size; ++u)
    for (size_t k = offsets[u]; k < offsets[u + 1]; ++k) {
      const size_t v = (size_t)neighbours[k];
      if (u != v && !m->matrix[u * size + v]) {
        m->matrix[u * size + v] = m->matrix[v * size + u] = 1;
        ++m->edges;
      }
    }
  return DATAMUNGE_OK;
}

typedef struct frame {
  int* candidates;
  size_t ncand;
  int* order;
  int* colours;
  size_t norder;
  size_t next, id;
  bool entered, owns_vertex;
} frame;

static void frame_free(frame* f) {
  datamunge_free(f->candidates);
  datamunge_free(f->order);
  datamunge_free(f->colours);
  memset(f, 0, sizeof *f);
}

typedef struct search {
  const model* g;
  Analysis* out;
  Trace* trace;
  size_t limit;
  frame* stack;
  size_t depth, stack_cap;
  int* active;
  size_t nactive;
  int* best;
  size_t nbest;
  size_t check_cap, node_cap, decision_cap;
} search;

static datamunge_status admit(search* s, size_t count) {
  if (!s->trace) return DATAMUNGE_OK;
  size_t next = s->trace->captured_entries;
  DATAMUNGE_TRY(add(&next, count));
  if (s->limit && next > s->limit)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "maximum-clique complete capture"), DATAMUNGE_LENGTH_ERROR;
  s->trace->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status colour(search* s, frame* f) {
  const size_t m = f->ncand, n = s->g->n;
  /* Classes as linked member lists: head/tail per class, nxt per candidate slot. */
  size_t* head = (size_t*)datamunge_alloc(3 * m * sizeof(size_t));
  f->order = (int*)datamunge_alloc(m * sizeof(int));
  f->colours = (int*)datamunge_alloc(m * sizeof(int));
  if (!head || !f->order || !f->colours) {
    datamunge_free(head);
    return no_memory();
  }
  size_t *tail = head + m, *nxt = tail + m, classes = 0;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < m && !st; ++k) {
    const int vertex = f->candidates[k];
    size_t c = 0;
    for (; c < classes; ++c) {
      bool conflict = false;
      for (size_t at = head[c]; at != SIZE_MAX; at = nxt[at]) {
        const int against = f->candidates[at];
        conflict = s->g->matrix[(size_t)vertex * n + (size_t)against] != 0;
        if ((st = add(&s->out->work.colour_checks, 1))) break;
        if (s->trace) {
          if ((st = admit(s, 1))) break;
          Trace* t = s->trace;
          if ((st = reserve((void**)&t->colour_checks, &s->check_cap, t->colour_check_count + 1,
                            sizeof *t->colour_checks)))
            break;
          datamunge_algorithms_MaxCliqueColourCheck e = {f->id, vertex, against, c + 1, conflict};
          t->colour_checks[t->colour_check_count++] = e;
        }
        if (conflict) break;
      }
      if (st || !conflict) break;
    }
    if (st) break;
    nxt[k] = SIZE_MAX;
    if (c == classes) {
      ++classes;
      head[c] = k;
    } else {
      nxt[tail[c]] = k;
    }
    tail[c] = k;
  }
  if (!st) {
    size_t w = 0;
    for (size_t c = 0; c < classes; ++c)
      for (size_t at = head[c]; at != SIZE_MAX; at = nxt[at]) {
        f->order[w] = f->candidates[at];
        f->colours[w++] = (int)(c + 1);
      }
    f->norder = w;
    f->next = w;
  }
  datamunge_free(head);
  return st;
}

static datamunge_status event(search* s, unsigned kind, const frame* f, int vertex, size_t bound, size_t before) {
  if (!s->trace) return DATAMUNGE_OK;
  DATAMUNGE_TRY(admit(s, 1));
  Trace* t = s->trace;
  DATAMUNGE_TRY(reserve((void**)&t->decisions, &s->decision_cap, t->decision_count + 1, sizeof *t->decisions));
  datamunge_algorithms_MaxCliqueDecision d = {kind, f->id, vertex, s->nactive, bound, before, s->nbest};
  t->decisions[t->decision_count++] = d;
  return DATAMUNGE_OK;
}

static void pop(search* s) {
  frame* f = &s->stack[--s->depth];
  const bool owns = f->owns_vertex;
  frame_free(f);
  if (owns) --s->nactive;
}

static datamunge_status record_node(search* s, const frame* f, size_t before) {
  size_t count = 1;
  DATAMUNGE_TRY(add(&count, s->nactive));
  DATAMUNGE_TRY(add(&count, f->ncand));
  DATAMUNGE_TRY(add(&count, f->norder));
  DATAMUNGE_TRY(add(&count, f->norder));
  DATAMUNGE_TRY(admit(s, count));
  Trace* t = s->trace;
  DATAMUNGE_TRY(reserve((void**)&t->nodes, &s->node_cap, t->node_count + 1, sizeof *t->nodes));
  datamunge_algorithms_MaxCliqueNode* node = &t->nodes[t->node_count++];
  memset(node, 0, sizeof *node);
  node->id = f->id;
  node->best_before = before;
  node->clique = dup_ints(s->active, s->nactive);
  node->candidates = dup_ints(f->candidates, f->ncand);
  node->order = dup_ints(f->order, f->norder);
  node->colours = dup_ints(f->colours, f->norder);
  if (!node->clique || !node->candidates || !node->order || !node->colours) return no_memory();
  node->clique_size = s->nactive;
  node->candidate_count = f->ncand;
  node->order_size = f->norder;
  return DATAMUNGE_OK;
}

static int cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

static datamunge_status run(search* s, size_t max_nodes) {
  const size_t n = s->g->n;
  Analysis* out = s->out;
  DATAMUNGE_TRY(reserve((void**)&s->stack, &s->stack_cap, 1, sizeof *s->stack));
  memset(&s->stack[0], 0, sizeof s->stack[0]);
  s->depth = 1;
  s->stack[0].candidates = (int*)datamunge_alloc(n ? n * sizeof(int) : 1);
  if (!s->stack[0].candidates) return no_memory();
  for (size_t v = 0; v < n; ++v) s->stack[0].candidates[v] = (int)v;
  s->stack[0].ncand = n;
  while (s->depth) {
    frame* f = &s->stack[s->depth - 1];
    if (!f->entered) {
      if (max_nodes && out->work.nodes >= max_nodes) {
        out->complete = false;
        break;
      }
      f->entered = true;
      f->id = out->work.nodes;
      DATAMUNGE_TRY(add(&out->work.nodes, 1));
      if (out->work.max_depth < s->depth) out->work.max_depth = s->depth;
      const size_t before = s->nbest;
      if (f->ncand) DATAMUNGE_TRY(colour(s, f));
      if (f->id == 0) out->upper_bound = f->norder ? (size_t)f->colours[f->norder - 1] : 0;
      if (s->trace) DATAMUNGE_TRY(record_node(s, f, before));
      if (!f->ncand) {
        if (s->nactive > s->nbest) {
          memcpy(s->best, s->active, s->nactive * sizeof(int));
          s->nbest = s->nactive;
          DATAMUNGE_TRY(add(&out->work.improvements, 1));
        }
        DATAMUNGE_TRY(event(s, 0, f, -1, s->nactive, before));
        pop(s);
        continue;
      }
    }
    if (!f->next) {
      pop(s);
      continue;
    }
    const size_t i = f->next - 1;
    const size_t bound = s->nactive + (size_t)f->colours[i];
    const int vertex = f->order[i];
    if (bound <= s->nbest) {
      DATAMUNGE_TRY(add(&out->work.prunes, 1));
      DATAMUNGE_TRY(event(s, 2, f, vertex, bound, s->nbest));
      pop(s);
      continue;
    }
    DATAMUNGE_TRY(event(s, 1, f, vertex, bound, s->nbest));
    --f->next;
    DATAMUNGE_TRY(add(&out->work.branches, 1));
    frame child;
    memset(&child, 0, sizeof child);
    child.owns_vertex = true;
    child.candidates = (int*)datamunge_alloc(i ? i * sizeof(int) : 1);
    if (!child.candidates) return no_memory();
    for (size_t j = 0; j < i; ++j) {
      datamunge_status st = add(&out->work.candidate_checks, 1);
      if (st) {
        frame_free(&child);
        return st;
      }
      if (s->g->matrix[(size_t)vertex * n + (size_t)f->order[j]]) child.candidates[child.ncand++] = f->order[j];
    }
    s->active[s->nactive++] = vertex;
    datamunge_status st = reserve((void**)&s->stack, &s->stack_cap, s->depth + 1, sizeof *s->stack);
    if (st) {
      frame_free(&child);
      return st;
    }
    s->stack[s->depth++] = child;
  }
  return DATAMUNGE_OK;
}

static datamunge_status produce(int n, const size_t* offsets, const int* neighbours, const model* g, size_t max_nodes,
                                Trace* trace, size_t limit, Analysis* out) {
  out->complete = true;
  out->edges = g->edges;
  search s;
  memset(&s, 0, sizeof s);
  s.g = g;
  s.out = out;
  s.trace = trace;
  s.limit = limit;
  if (trace) {
    DATAMUNGE_TRY(admit(&s, g->entries));
    trace->n = n;
    Graph* in = &trace->input;
    const size_t rows = g->n, total = rows ? offsets[rows] - offsets[0] : 0;
    in->offsets = (size_t*)datamunge_alloc((rows + 1) * sizeof(size_t));
    in->neighbours = dup_ints(rows ? neighbours + offsets[0] : NULL, total);
    if (!in->offsets || !in->neighbours) return no_memory();
    for (size_t u = 0; u <= rows; ++u) in->offsets[u] = rows ? offsets[u] - offsets[0] : 0;
    in->rows = rows;
    in->neighbour_count = total;
  }
  s.active = (int*)datamunge_alloc((g->n + 1) * sizeof(int));
  s.best = (int*)datamunge_alloc((g->n + 1) * sizeof(int));
  datamunge_status st = (s.active && s.best) ? run(&s, max_nodes) : no_memory();
  while (s.depth) frame_free(&s.stack[--s.depth]);
  datamunge_free(s.stack);
  datamunge_free(s.active);
  if (!st) {
    qsort(s.best, s.nbest, sizeof(int), cmp_int);
    out->clique = s.best;
    out->clique_size = s.nbest;
    if (out->complete) out->upper_bound = s.nbest;
  } else {
    datamunge_free(s.best);
  }
  return st;
}

void datamunge_algorithms_MaxCliqueGraph_free(Graph* p) {
  if (!p) return;
  datamunge_free(p->offsets);
  datamunge_free(p->neighbours);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MaxCliqueAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_free(p->clique);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MaxCliqueTrace_free(Trace* p) {
  if (!p) return;
  datamunge_algorithms_MaxCliqueGraph_free(&p->input);
  datamunge_algorithms_MaxCliqueAnalysis_free(&p->analysis);
  for (size_t k = 0; k < p->node_count; ++k) {
    datamunge_free(p->nodes[k].clique);
    datamunge_free(p->nodes[k].candidates);
    datamunge_free(p->nodes[k].order);
    datamunge_free(p->nodes[k].colours);
  }
  datamunge_free(p->nodes);
  datamunge_free(p->colour_checks);
  datamunge_free(p->decisions);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MaxCliqueDensityStudy_free(datamunge_algorithms_MaxCliqueDensityStudy* p) {
  if (!p) return;
  for (size_t k = 0; k < p->row_count; ++k) {
    datamunge_algorithms_MaxCliqueGraph_free(&p->rows[k].graph);
    datamunge_algorithms_MaxCliqueAnalysis_free(&p->rows[k].analysis);
  }
  datamunge_free(p->rows);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_max_clique_analyze(int n, size_t rows, const size_t* offsets,
                                                         const int* neighbours, size_t max_nodes, Analysis* out) {
  memset(out, 0, sizeof *out);
  model g;
  datamunge_status st = build_model(n, rows, offsets, neighbours, &g);
  if (!st) st = produce(n, offsets, neighbours, &g, max_nodes, NULL, 0, out);
  datamunge_free(g.matrix);
  if (st) datamunge_algorithms_MaxCliqueAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_max_clique_trace(int n, size_t rows, const size_t* offsets, const int* neighbours,
                                                       size_t max_nodes, size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  model g;
  datamunge_status st = build_model(n, rows, offsets, neighbours, &g);
  if (!st) st = produce(n, offsets, neighbours, &g, max_nodes, out, max_entries, &out->analysis);
  datamunge_free(g.matrix);
  if (st) datamunge_algorithms_MaxCliqueTrace_free(out);
  return st;
}

/* Sorted neighbour lists of a dense n x n matrix. */
static datamunge_status lists_from_matrix(const char* matrix, size_t n, Graph* out) {
  out->offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!out->offsets) return no_memory();
  size_t total = 0;
  for (size_t k = 0; k < n * n; ++k) total += matrix[k] != 0;
  out->neighbours = (int*)datamunge_alloc(total ? total * sizeof(int) : 1);
  if (!out->neighbours) return no_memory();
  size_t w = 0;
  for (size_t i = 0; i < n; ++i) {
    out->offsets[i] = w;
    for (size_t j = 0; j < n; ++j)
      if (matrix[i * n + j]) out->neighbours[w++] = (int)j;
  }
  out->offsets[n] = w;
  out->rows = n;
  out->neighbour_count = w;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_max_clique_normalize(int n, size_t rows, const size_t* offsets,
                                                           const int* neighbours, Graph* out) {
  memset(out, 0, sizeof *out);
  model g;
  datamunge_status st = build_model(n, rows, offsets, neighbours, &g);
  if (!st) st = lists_from_matrix(g.matrix, g.n, out);
  datamunge_free(g.matrix);
  if (st) datamunge_algorithms_MaxCliqueGraph_free(out);
  return st;
}

datamunge_status datamunge_algorithms_max_clique_demo_graph(Graph* out) {
  static const size_t offsets[9] = {0, 3, 6, 10, 13, 16, 18, 20, 21};
  static const int neighbours[21] = {1, 2, 3, 0, 2, 3, 0, 1, 3, 4, 0, 1, 2, 2, 5, 6, 4, 6, 4, 5, 6};
  memset(out, 0, sizeof *out);
  out->offsets = (size_t*)datamunge_alloc(sizeof offsets);
  out->neighbours = dup_ints(neighbours, 21);
  if (!out->offsets || !out->neighbours) {
    datamunge_algorithms_MaxCliqueGraph_free(out);
    return no_memory();
  }
  memcpy(out->offsets, offsets, sizeof offsets);
  out->rows = 8;
  out->neighbour_count = 21;
  return DATAMUNGE_OK;
}

static datamunge_status density(datamunge_algorithms_MaxCliqueDensityStudy* out) {
  out->rows = (datamunge_algorithms_MaxCliqueDensityRow*)datamunge_calloc(9, sizeof *out->rows);
  if (!out->rows) return no_memory();
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, 31);
  char matrix[40 * 40];
  for (int pct = 10; pct <= 90; pct += 10) {
    datamunge_algorithms_MaxCliqueDensityRow* row = &out->rows[out->row_count++];
    row->percent = pct;
    memset(matrix, 0, sizeof matrix);
    for (int u = 0; u < 40; ++u)
      for (int v = u + 1; v < 40; ++v)
        if ((int)(datamunge_random_MersenneTwister64_next(&rng) % 100) < pct) matrix[u * 40 + v] = matrix[v * 40 + u] = 1;
    /* Each list received its lower neighbours (earlier loops) then its higher ones: ascending. */
    DATAMUNGE_TRY(lists_from_matrix(matrix, 40, &row->graph));
    DATAMUNGE_TRY(datamunge_algorithms_max_clique_analyze(40, 40, row->graph.offsets, row->graph.neighbours, 0,
                                                          &row->analysis));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_max_clique_density_study(datamunge_algorithms_MaxCliqueDensityStudy* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = density(out);
  if (st) datamunge_algorithms_MaxCliqueDensityStudy_free(out);
  return st;
}
