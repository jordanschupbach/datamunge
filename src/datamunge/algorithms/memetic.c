/* Canonical memetic max-cut producer with optional complete capture. */
#include <datamunge/algorithms/memetic.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_MemeticGraph Graph;
typedef datamunge_algorithms_MemeticEdge Edge;
typedef datamunge_algorithms_MemeticAnalysis Analysis;
typedef datamunge_algorithms_MemeticTrace Trace;
typedef datamunge_algorithms_MemeticWork Work;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t* a, size_t b) {
  if (b > SIZE_MAX - *a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "memetic count geometry"), DATAMUNGE_LENGTH_ERROR;
  *a += b;
  return DATAMUNGE_OK;
}

static datamunge_status multiply(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "memetic allocation geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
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

static void* dup_bytes(const void* p, size_t bytes) {
  void* out = datamunge_alloc(bytes ? bytes : 1);
  if (out && bytes) memcpy(out, p, bytes);
  return out;
}

/* ------------------------------------------------------------------ validation */

typedef struct triple {
  int u, v;
  double w;
} triple;

static int cmp_triple(const void* pa, const void* pb) {
  const triple* a = (const triple*)pa;
  const triple* b = (const triple*)pb;
  if (a->u != b->u) return a->u < b->u ? -1 : 1;
  if (a->v != b->v) return a->v < b->v ? -1 : 1;
  return (a->w > b->w) - (a->w < b->w); /* -0.0 and 0.0 are one key */
}

/* Number of entries equal to key in the sorted array. */
static size_t equal_count(const triple* t, size_t m, triple key) {
  size_t lo = 0, hi = m;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (cmp_triple(&t[mid], &key) < 0) lo = mid + 1;
    else hi = mid;
  }
  size_t count = 0;
  while (lo + count < m && cmp_triple(&t[lo + count], &key) == 0) ++count;
  return count;
}

static datamunge_status validate(int n, const Graph* g, size_t* listed_out) {
  if (n < 0 || g->rows != (size_t)n)
    return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic graph rows"), DATAMUNGE_INVALID_ARGUMENT;
  size_t listed = 0;
  long double absolute = 0;
  for (size_t u = 0; u < g->rows; ++u) {
    DATAMUNGE_TRY(add(&listed, g->offsets[u + 1] - g->offsets[u]));
    for (size_t k = g->offsets[u]; k < g->offsets[u + 1]; ++k) {
      const Edge e = g->edges[k];
      if (e.v < 0 || e.v >= n || (int)u == e.v || !isfinite(e.w))
        return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic graph edge"), DATAMUNGE_INVALID_ARGUMENT;
      if ((int)u < e.v) absolute += fabsl((long double)e.w);
    }
  }
  if (listed > SIZE_MAX / sizeof(triple)) return no_memory();
  triple* t = (triple*)datamunge_alloc(listed ? listed * sizeof(triple) : 1);
  if (!t) return no_memory();
  size_t m = 0;
  for (size_t u = 0; u < g->rows; ++u)
    for (size_t k = g->offsets[u]; k < g->offsets[u + 1]; ++k) {
      triple x = {(int)u, g->edges[k].v, g->edges[k].w};
      t[m++] = x;
    }
  qsort(t, m, sizeof(triple), cmp_triple);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < m && !st;) {
    size_t run = 1;
    while (i + run < m && cmp_triple(&t[i + run], &t[i]) == 0) ++run;
    const triple reverse = {t[i].v, t[i].u, t[i].w};
    if (equal_count(t, m, reverse) != run)
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic reverse weight multiplicity");
    i += run;
  }
  datamunge_free(t);
  DATAMUNGE_TRY(st);
  if (absolute > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "memetic absolute weight range");
  *listed_out = listed;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_memetic_validate(int n, const Graph* graph) {
  size_t listed = 0;
  return validate(n, graph, &listed);
}

static datamunge_status objective(const Graph* g, const int* side, Work* work, double* out) {
  double value = 0;
  for (size_t u = 0; u < g->rows; ++u)
    for (size_t k = g->offsets[u]; k < g->offsets[u + 1]; ++k) {
      if (work) DATAMUNGE_TRY(add(&work->fitness_references, 1));
      const Edge e = g->edges[k];
      if (u < (size_t)e.v && side[u] != side[e.v]) value += e.w;
    }
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "memetic computed objective");
  *out = value;
  return DATAMUNGE_OK;
}

static uint64_t xorshift(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

/* ------------------------------------------------------------------ producer */

typedef struct producer {
  int n;
  size_t vertices, count, bits;
  const Graph* g;
  size_t max_checks;
  Trace* trace;
  size_t limit;
  Analysis* out;
  uint64_t state;
  int* best_side;
  bool has_best, best_refined;
  double best_value;
  size_t draw_cap, step_cap, individual_cap, generation_cap;
} producer;

static datamunge_status admit(producer* p, size_t count) {
  Trace* t = p->trace;
  if (!t) return DATAMUNGE_OK;
  size_t next = t->captured_entries;
  DATAMUNGE_TRY(add(&next, count));
  if (p->limit && next > p->limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "memetic complete capture");
  t->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status draw(producer* p, unsigned kind, int generation, size_t individual, size_t slot, size_t bound,
                             uint64_t* raw_out) {
  const uint64_t before = p->state, raw = xorshift(&p->state);
  DATAMUNGE_TRY(add(&p->out->work.rng_draws, 1));
  Trace* t = p->trace;
  if (t) {
    DATAMUNGE_TRY(admit(p, 1));
    DATAMUNGE_TRY(reserve((void**)&t->draws, &p->draw_cap, t->draw_count + 1, sizeof *t->draws));
    datamunge_algorithms_MemeticDraw d = {kind,
                                          generation,
                                          individual,
                                          slot,
                                          before,
                                          raw,
                                          bound,
                                          bound ? (size_t)(raw % bound) : 0,
                                          kind == 3 ? (double)(raw >> 11) * (1.0 / 9007199254740992.0) : 0};
    t->draws[t->draw_count++] = d;
  }
  *raw_out = raw;
  return DATAMUNGE_OK;
}

static datamunge_status local(producer* p, int* side, int generation, size_t individual, bool* completed) {
  Work* work = &p->out->work;
  const Graph* g = p->g;
  bool improved = true;
  *completed = false;
  while (improved) {
    improved = false;
    const size_t sweep = work->local_sweeps;
    DATAMUNGE_TRY(add(&work->local_sweeps, 1));
    for (int u = 0; u < p->n; ++u) {
      if (p->max_checks && work->local_checks >= p->max_checks) return DATAMUNGE_OK;
      double delta = 0;
      for (size_t k = g->offsets[u]; k < g->offsets[u + 1]; ++k) {
        DATAMUNGE_TRY(add(&work->delta_references, 1));
        const Edge e = g->edges[k];
        delta += side[e.v] != side[u] ? -e.w : e.w;
      }
      if (!isfinite(delta)) return datamunge_error(DATAMUNGE_OVERFLOW, "memetic computed delta");
      const int before = side[u];
      const bool flip = delta > 1e-12;
      if (flip) {
        side[u] ^= 1;
        improved = true;
        DATAMUNGE_TRY(add(&work->flips, 1));
      }
      DATAMUNGE_TRY(add(&work->local_checks, 1));
      Trace* t = p->trace;
      if (t) {
        DATAMUNGE_TRY(admit(p, 1));
        DATAMUNGE_TRY(reserve((void**)&t->local_steps, &p->step_cap, t->local_step_count + 1, sizeof *t->local_steps));
        datamunge_algorithms_MemeticLocalStep s = {generation, individual, sweep, u, before, delta, flip, side[u]};
        t->local_steps[t->local_step_count++] = s;
      }
    }
  }
  *completed = true;
  return DATAMUNGE_OK;
}

static datamunge_status individual(producer* p, int* side, int generation, size_t slot, int parent_a, int parent_b,
                                   size_t first_draw, double* value, bool* refined) {
  Work* work = &p->out->work;
  Trace* t = p->trace;
  datamunge_algorithms_MemeticIndividual* rec = NULL;
  if (t) {
    size_t twice = 0, count = 1;
    DATAMUNGE_TRY(multiply(2, p->vertices, &twice));
    DATAMUNGE_TRY(add(&count, twice));
    DATAMUNGE_TRY(admit(p, count));
    DATAMUNGE_TRY(
        reserve((void**)&t->individuals, &p->individual_cap, t->individual_count + 1, sizeof *t->individuals));
    rec = &t->individuals[t->individual_count++];
    memset(rec, 0, sizeof *rec);
    rec->generation = generation;
    rec->slot = slot;
    rec->parent_a = parent_a;
    rec->parent_b = parent_b;
    rec->before_local = (int*)dup_bytes(side, p->vertices * sizeof(int));
    if (!rec->before_local) return no_memory();
    rec->first_draw = first_draw;
    rec->past_draw = work->rng_draws;
    rec->first_local = work->local_checks;
  }
  DATAMUNGE_TRY(local(p, side, generation, slot, refined));
  DATAMUNGE_TRY(objective(p->g, side, work, value));
  DATAMUNGE_TRY(add(&work->individuals, 1));
  if (!p->has_best || *value > p->best_value) {
    p->has_best = true;
    p->best_value = *value;
    if (p->vertices) memcpy(p->best_side, side, p->vertices * sizeof(int));
    p->best_refined = *refined;
    DATAMUNGE_TRY(add(&work->improvements, 1));
  }
  if (rec) {
    rec->after_local = (int*)dup_bytes(side, p->vertices * sizeof(int));
    if (!rec->after_local) return no_memory();
    rec->fitness = *value;
    rec->refined = *refined;
    rec->past_local = work->local_checks;
  }
  return DATAMUNGE_OK;
}

static datamunge_status best_index(producer* p, const double* fit, size_t* out) {
  size_t b = 0;
  for (size_t q = 1; q < p->count; ++q) {
    DATAMUNGE_TRY(add(&p->out->work.best_comparisons, 1));
    if (fit[q] > fit[b]) b = q;
  }
  *out = b;
  return DATAMUNGE_OK;
}

static int cmp_rows(const int* base, size_t width, size_t a, size_t b) {
  const int* x = base + a * width;
  const int* y = base + b * width;
  for (size_t k = 0; k < width; ++k)
    if (x[k] != y[k]) return x[k] < y[k] ? -1 : 1;
  return 0;
}

/* Bottom-up merge sort of row indices by lexicographic row content. */
static void sort_rows(const int* base, size_t width, size_t* order, size_t* tmp, size_t count) {
  for (size_t run = 1; run < count; run *= 2) {
    for (size_t lo = 0; lo < count; lo += 2 * run) {
      const size_t mid = lo + run < count ? lo + run : count, hi = lo + 2 * run < count ? lo + 2 * run : count;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = cmp_rows(base, width, order[j], order[i]) < 0 ? order[j++] : order[i++];
      while (i < mid) tmp[k++] = order[i++];
      while (j < hi) tmp[k++] = order[j++];
    }
    memcpy(order, tmp, count * sizeof(size_t));
  }
}

static datamunge_status snapshot(producer* p, int index, const int* pop, const double* fit, size_t best_member) {
  Trace* t = p->trace;
  if (!t) return DATAMUNGE_OK;
  size_t count = 1;
  DATAMUNGE_TRY(add(&count, p->bits));
  DATAMUNGE_TRY(add(&count, p->count));
  DATAMUNGE_TRY(admit(p, count));
  DATAMUNGE_TRY(reserve((void**)&t->generations, &p->generation_cap, t->generation_count + 1, sizeof *t->generations));
  datamunge_algorithms_MemeticGeneration* gen = &t->generations[t->generation_count++];
  memset(gen, 0, sizeof *gen);
  gen->index = index;
  gen->members = p->count;
  gen->population = (int*)dup_bytes(pop, p->bits * sizeof(int));
  gen->fitness = (double*)dup_bytes(fit, p->count * sizeof(double));
  int* normalized = (int*)dup_bytes(pop, p->bits * sizeof(int));
  size_t* order = (size_t*)datamunge_alloc(2 * p->count * sizeof(size_t));
  if (!gen->population || !gen->fitness || !normalized || !order) {
    datamunge_free(normalized);
    datamunge_free(order);
    return no_memory();
  }
  long double total = 0;
  for (size_t i = 0; i < p->count; ++i) {
    total += fit[i];
    int* side = normalized + i * p->vertices;
    if (p->vertices && side[0])
      for (size_t k = 0; k < p->vertices; ++k) side[k] ^= 1;
    order[i] = i;
  }
  sort_rows(normalized, p->vertices, order, order + p->count, p->count);
  size_t distinct = 0;
  for (size_t i = 0; i < p->count; ++i)
    if (!i || cmp_rows(normalized, p->vertices, order[i - 1], order[i]) != 0) ++distinct;
  datamunge_free(normalized);
  datamunge_free(order);
  gen->best_index = best_member;
  gen->best_value = fit[best_member];
  gen->mean_fitness = (double)(total / p->count);
  gen->distinct_cuts = distinct;
  return DATAMUNGE_OK;
}

typedef struct arrays {
  int* pop;
  int* next;
  double* fit;
  double* next_fit;
} arrays;

static datamunge_status tournament(producer* p, int generation, size_t slot, size_t parent, const double* fit,
                                   size_t* out) {
  uint64_t raw = 0;
  DATAMUNGE_TRY(draw(p, 1, generation, slot, 3 * parent, p->count, &raw));
  size_t b = (size_t)(raw % p->count);
  for (size_t t = 1; t < 3; ++t) {
    DATAMUNGE_TRY(draw(p, 1, generation, slot, 3 * parent + t, p->count, &raw));
    const size_t c = (size_t)(raw % p->count);
    if (fit[c] > fit[b]) b = c;
  }
  *out = b;
  return DATAMUNGE_OK;
}

static datamunge_status evolve(producer* p, int generations, arrays* a) {
  Analysis* out = p->out;
  const size_t V = p->vertices, count = p->count;
  for (size_t q = 0; q < count; ++q) {
    const size_t first = out->work.rng_draws;
    for (size_t u = 0; u < V; ++u) {
      uint64_t raw = 0;
      DATAMUNGE_TRY(draw(p, 0, -1, q, u, 2, &raw));
      a->pop[q * V + u] = (int)(raw & 1);
    }
    bool refined = false;
    DATAMUNGE_TRY(individual(p, a->pop + q * V, -1, q, -1, -1, first, &a->fit[q], &refined));
    if (!refined) {
      out->complete = false;
      return DATAMUNGE_OK;
    }
  }
  out->initialized = true;
  size_t elite = 0;
  DATAMUNGE_TRY(best_index(p, a->fit, &elite));
  DATAMUNGE_TRY(snapshot(p, 0, a->pop, a->fit, elite));
  for (int generation = 0; generation < generations; ++generation) {
    if (V) memcpy(a->next, a->pop + elite * V, V * sizeof(int));
    a->next_fit[0] = a->fit[elite];
    for (size_t q = 1; q < count; ++q) {
      const size_t first = out->work.rng_draws;
      size_t pa = 0, pb = 0;
      DATAMUNGE_TRY(tournament(p, generation, q, 0, a->fit, &pa));
      DATAMUNGE_TRY(tournament(p, generation, q, 1, a->fit, &pb));
      int* child = a->next + q * V;
      for (size_t u = 0; u < V; ++u) {
        uint64_t raw = 0;
        DATAMUNGE_TRY(draw(p, 2, generation, q, u, 2, &raw));
        child[u] = (raw & 1) ? a->pop[pa * V + u] : a->pop[pb * V + u];
      }
      for (size_t u = 0; u < V; ++u) {
        uint64_t raw = 0;
        DATAMUNGE_TRY(draw(p, 3, generation, q, u, 0, &raw));
        if ((double)(raw >> 11) * (1.0 / 9007199254740992.0) < 1.0 / p->n) child[u] ^= 1;
      }
      bool refined = false;
      double value = 0;
      DATAMUNGE_TRY(individual(p, child, generation, q, (int)pa, (int)pb, first, &value, &refined));
      if (!refined) {
        out->complete = false;
        return DATAMUNGE_OK;
      }
      a->next_fit[q] = value;
    }
    int* ti = a->pop;
    a->pop = a->next;
    a->next = ti;
    double* tf = a->fit;
    a->fit = a->next_fit;
    a->next_fit = tf;
    out->generations_completed = generation + 1;
    DATAMUNGE_TRY(best_index(p, a->fit, &elite));
    DATAMUNGE_TRY(snapshot(p, generation + 1, a->pop, a->fit, elite));
  }
  return DATAMUNGE_OK;
}

static datamunge_status copy_graph(const Graph* g, Graph* out) {
  const size_t rows = g->rows, total = rows ? g->offsets[rows] - g->offsets[0] : 0;
  out->offsets = (size_t*)datamunge_alloc((rows + 1) * sizeof(size_t));
  out->edges = (Edge*)dup_bytes(rows ? g->edges + g->offsets[0] : NULL, total * sizeof(Edge));
  if (!out->offsets || !out->edges) return no_memory();
  for (size_t u = 0; u <= rows; ++u) out->offsets[u] = rows ? g->offsets[u] - g->offsets[0] : 0;
  out->rows = rows;
  return DATAMUNGE_OK;
}

static datamunge_status produce(int n, const Graph* g, size_t listed, int population, int generations, uint64_t seed,
                                size_t max_checks, Trace* trace, size_t limit, Analysis* out) {
  if (population <= 0 || generations < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic population/generations");
  producer p;
  memset(&p, 0, sizeof p);
  p.n = n;
  p.vertices = (size_t)n;
  p.count = (size_t)population;
  DATAMUNGE_TRY(multiply(p.count, p.vertices, &p.bits));
  if (p.bits > SIZE_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "memetic population bytes");
  p.g = g;
  p.max_checks = max_checks;
  p.trace = trace;
  p.limit = limit;
  p.out = out;
  p.state = seed ? seed : 0x2545F4914F6CDD1DULL;
  out->complete = true;
  if (trace) {
    size_t a = 5, twice = 0, twice_listed = 0;
    DATAMUNGE_TRY(multiply(2, p.vertices, &twice));
    DATAMUNGE_TRY(add(&a, twice));
    DATAMUNGE_TRY(multiply(2, listed, &twice_listed));
    DATAMUNGE_TRY(add(&a, twice_listed));
    DATAMUNGE_TRY(admit(&p, a));
    trace->n = n;
    DATAMUNGE_TRY(copy_graph(g, &trace->graph));
    trace->population_size = population;
    trace->requested_generations = generations;
    trace->seed = seed;
    trace->max_local_checks = max_checks;
  }
  arrays a;
  a.pop = (int*)datamunge_calloc(p.bits ? p.bits : 1, sizeof(int));
  a.next = (int*)datamunge_calloc(p.bits ? p.bits : 1, sizeof(int));
  a.fit = (double*)datamunge_calloc(p.count, sizeof(double));
  a.next_fit = (double*)datamunge_calloc(p.count, sizeof(double));
  p.best_side = (int*)datamunge_alloc(p.vertices ? p.vertices * sizeof(int) : 1);
  datamunge_status st = (a.pop && a.next && a.fit && a.next_fit && p.best_side) ? evolve(&p, generations, &a)
                                                                                 : no_memory();
  datamunge_free(a.pop);
  datamunge_free(a.next);
  datamunge_free(a.fit);
  datamunge_free(a.next_fit);
  if (!st && p.has_best) {
    out->result.value = p.best_value;
    out->result.side = p.best_side;
    out->result.side_count = p.vertices;
    out->locally_refined = p.best_refined;
    if (!p.vertices) {
      datamunge_free(p.best_side);
      out->result.side = NULL;
    }
  } else {
    datamunge_free(p.best_side);
  }
  return st;
}

/* ------------------------------------------------------------------ public */

void datamunge_algorithms_MemeticGraph_free(Graph* p) {
  if (!p) return;
  datamunge_free(p->offsets);
  datamunge_free(p->edges);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MemeticMaxCutResult_free(datamunge_algorithms_MemeticMaxCutResult* p) {
  if (!p) return;
  datamunge_free(p->side);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MemeticAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_algorithms_MemeticMaxCutResult_free(&p->result);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MemeticTrace_free(Trace* p) {
  if (!p) return;
  datamunge_algorithms_MemeticGraph_free(&p->graph);
  datamunge_algorithms_MemeticAnalysis_free(&p->analysis);
  for (size_t k = 0; k < p->individual_count; ++k) {
    datamunge_free(p->individuals[k].before_local);
    datamunge_free(p->individuals[k].after_local);
  }
  for (size_t k = 0; k < p->generation_count; ++k) {
    datamunge_free(p->generations[k].population);
    datamunge_free(p->generations[k].fitness);
  }
  datamunge_free(p->draws);
  datamunge_free(p->local_steps);
  datamunge_free(p->individuals);
  datamunge_free(p->generations);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_memetic_max_cut_analyze(int n, const Graph* graph, int pop_size, int generations,
                                                              uint64_t seed, size_t max_local_checks, Analysis* out) {
  memset(out, 0, sizeof *out);
  size_t listed = 0;
  DATAMUNGE_TRY(validate(n, graph, &listed));
  datamunge_status st = produce(n, graph, listed, pop_size, generations, seed, max_local_checks, NULL, 0, out);
  if (st) datamunge_algorithms_MemeticAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_memetic_max_cut_trace(int n, const Graph* graph, int pop_size, int generations,
                                                            uint64_t seed, size_t max_local_checks, size_t max_entries,
                                                            Trace* out) {
  memset(out, 0, sizeof *out);
  size_t listed = 0;
  DATAMUNGE_TRY(validate(n, graph, &listed));
  datamunge_status st =
      produce(n, graph, listed, pop_size, generations, seed, max_local_checks, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_MemeticTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_memetic_cut_value(int n, const Graph* graph, const int* side, size_t side_count,
                                                        double* out) {
  size_t listed = 0;
  DATAMUNGE_TRY(validate(n, graph, &listed));
  if (side_count != (size_t)n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic side length");
  for (size_t k = 0; k < side_count; ++k)
    if (side[k] != 0 && side[k] != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "memetic binary side");
  return objective(graph, side, NULL, out);
}

static datamunge_status exact(int n, const Graph* graph, size_t max_vertices,
                              datamunge_algorithms_MemeticMaxCutResult* out) {
  size_t listed = 0;
  DATAMUNGE_TRY(validate(n, graph, &listed));
  if (n > 63 || (max_vertices && (size_t)n > max_vertices))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "memetic exact enumeration vertex cap");
  const size_t V = (size_t)n;
  int* side = (int*)datamunge_calloc(V ? V : 1, sizeof(int));
  out->side = (int*)datamunge_calloc(V ? V : 1, sizeof(int));
  if (!side || !out->side) {
    datamunge_free(side);
    return no_memory();
  }
  out->side_count = V;
  out->value = -INFINITY;
  const uint64_t assignments = (uint64_t)1 << (n ? n - 1 : 0);
  datamunge_status st = DATAMUNGE_OK;
  for (uint64_t mask = 0; mask < assignments && !st; ++mask) {
    for (int i = 1; i < n; ++i) side[i] = (int)((mask >> (i - 1)) & 1);
    double value = 0;
    if ((st = objective(graph, side, NULL, &value))) break;
    if (value > out->value) {
      out->value = value;
      if (V) memcpy(out->side, side, V * sizeof(int));
    }
  }
  datamunge_free(side);
  if (!V && !st) {
    datamunge_free(out->side);
    out->side = NULL;
  }
  return st;
}

datamunge_status datamunge_algorithms_memetic_max_cut_exact(int n, const Graph* graph, size_t max_vertices,
                                                            datamunge_algorithms_MemeticMaxCutResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = exact(n, graph, max_vertices, out);
  if (st) datamunge_algorithms_MemeticMaxCutResult_free(out);
  return st;
}

datamunge_status datamunge_algorithms_memetic_demo_graph(Graph* out) {
  memset(out, 0, sizeof *out);
  /* Decide every edge first, then lay the lists out in the original push order. */
  char present[16][16];
  double weight[16][16];
  memset(present, 0, sizeof present);
  uint64_t state = 999;
  for (int u = 0; u < 16; ++u)
    for (int v = u + 1; v < 16; ++v)
      if (xorshift(&state) % 2) {
        const double w = (double)(1 + xorshift(&state) % 9);
        present[u][v] = present[v][u] = 1;
        weight[u][v] = weight[v][u] = w;
      }
  /* Row u receives (from earlier rows) its lower neighbours ascending, then its higher ones. */
  size_t total = 0;
  for (int u = 0; u < 16; ++u)
    for (int v = 0; v < 16; ++v) total += present[u][v] != 0;
  out->offsets = (size_t*)datamunge_alloc(17 * sizeof(size_t));
  out->edges = (Edge*)datamunge_alloc(total ? total * sizeof(Edge) : 1);
  if (!out->offsets || !out->edges) {
    datamunge_algorithms_MemeticGraph_free(out);
    return no_memory();
  }
  size_t w = 0;
  for (int u = 0; u < 16; ++u) {
    out->offsets[u] = w;
    for (int v = 0; v < 16; ++v)
      if (present[u][v]) {
        Edge e = {v, weight[u][v]};
        out->edges[w++] = e;
      }
  }
  out->offsets[16] = w;
  out->rows = 16;
  return DATAMUNGE_OK;
}
