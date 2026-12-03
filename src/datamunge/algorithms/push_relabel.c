/** @file push_relabel.c
 *  @brief FIFO preflow push-relabel with independent residual pairs (see push_relabel.h). */
#include <datamunge/algorithms/push_relabel.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief One residual arc. */
typedef struct Arc {
  size_t to;       /**< Target. */
  size_t reverse;  /**< Paired index in the target's list. */
  size_t input;    /**< Input edge id. */
  double capacity; /**< Residual capacity. */
  bool forward;    /**< Original direction. */
} Arc;

/** @brief Producer state. */
typedef struct Producer {
  size_t n;                                       /**< Vertices. */
  Arc* arcs;                                      /**< All arcs, grouped by tail. */
  size_t* begin;                                  /**< First arc of each vertex (n + 1). */
  const datamunge_algorithms_PushRelabelOptions* options; /**< Limits. */
  bool capture;                                   /**< Whether events are recorded. */
  datamunge_algorithms_PushRelabelTrace* out;     /**< Output. */
  size_t event_cap;                               /**< Event capacity. */
} Producer;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status tick(Producer* p, size_t* counter) {
  datamunge_algorithms_PushRelabelWork* w = &p->out->work;
  if (w->operations == SIZE_MAX || (p->options->max_operations && w->operations >= p->options->max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "preflow work cap");
  ++w->operations;
  ++*counter;
  return DATAMUNGE_OK;
}

static datamunge_status retain(Producer* p, size_t amount) {
  const size_t cap = p->options->max_trace_entries;
  size_t* c = &p->out->captured_entries;
  if (amount > SIZE_MAX - *c || (cap && (*c > cap || amount > cap - *c)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "preflow history cap");
  *c += amount;
  return DATAMUNGE_OK;
}

static datamunge_status update(double before, double amount, bool add, double* out) {
  const double after = add ? before + amount : before - amount;
  if (!isfinite(after)) return datamunge_error(DATAMUNGE_OVERFLOW, "preflow nonfinite update");
  if (add ? !(after > before) : !(after < before))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "preflow nonrepresentable progress");
  *out = after;
  return DATAMUNGE_OK;
}

static datamunge_status record(Producer* p, const datamunge_algorithms_PreflowEvent* e) {
  datamunge_algorithms_PushRelabelTrace* out = p->out;
  if (out->event_count == p->event_cap) {
    const size_t grown = p->event_cap ? 2 * p->event_cap : 16;
    if (grown > SIZE_MAX / sizeof *e) return oom();
    void* q = datamunge_realloc(out->events, grown * sizeof *e);
    if (!q) return oom();
    out->events = (datamunge_algorithms_PreflowEvent*)q;
    p->event_cap = grown;
  }
  out->events[out->event_count++] = *e;
  return DATAMUNGE_OK;
}

static datamunge_status push(Producer* p, size_t u, size_t index, double amount, bool initial) {
  Arc* a = &p->arcs[p->begin[u] + index];
  Arc* back = &p->arcs[p->begin[a->to] + a->reverse];
  const size_t v = a->to;
  size_t* height = p->out->heights;
  double* excess = p->out->excess;
  DATAMUNGE_TRY(tick(p, &p->out->work.pushes));
  if (p->capture) DATAMUNGE_TRY(retain(p, 1));
  double cap = 0, reverse = 0, eu = 0, ev = 0;
  DATAMUNGE_TRY(update(a->capacity, amount, false, &cap));
  DATAMUNGE_TRY(update(back->capacity, amount, true, &reverse));
  DATAMUNGE_TRY(update(excess[u], amount, false, &eu));
  DATAMUNGE_TRY(update(excess[v], amount, true, &ev));
  datamunge_algorithms_PreflowEvent e;
  memset(&e, 0, sizeof e);
  e.kind = DATAMUNGE_ALGORITHMS_PREFLOW_PUSH;
  e.preflow = initial;
  e.from = u;
  e.to = v;
  e.input = a->input;
  e.forward = a->forward;
  e.height_before = height[u];
  e.height_after = height[u];
  e.target_height = height[v];
  e.amount = amount;
  e.residual_before = a->capacity;
  e.residual_after = cap;
  e.reverse_before = back->capacity;
  e.reverse_after = reverse;
  e.from_excess_before = excess[u];
  e.from_excess_after = eu;
  e.to_excess_before = excess[v];
  e.to_excess_after = ev;
  a->capacity = cap;
  back->capacity = reverse;
  excess[u] = eu;
  excess[v] = ev;
  if (p->capture) DATAMUNGE_TRY(record(p, &e));
  return DATAMUNGE_OK;
}

static void* alloc_n(size_t count, size_t elem) {
  if (count > SIZE_MAX / elem) return NULL;
  return datamunge_alloc(count ? count * elem : 1);
}

static datamunge_status produce(size_t n, const datamunge_algorithms_FlowEdge* edges, size_t m, size_t source,
                                size_t sink, const datamunge_algorithms_PushRelabelOptions* options, bool capture,
                                datamunge_algorithms_PushRelabelTrace* out, size_t** scratch) {
  if (source >= n || sink >= n || source == sink) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "preflow terminals");
  if (n > SIZE_MAX / 2 || m > SIZE_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "preflow residual geometry");
  for (size_t i = 0; i < m; ++i)
    if (edges[i].from >= n || edges[i].to >= n || edges[i].capacity < 0 || !isfinite(edges[i].capacity))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "preflow invalid edge");
  Producer p;
  memset(&p, 0, sizeof p);
  p.n = n;
  p.options = options;
  p.capture = capture;
  p.out = out;
  /* scratch[0] = begin (n + 1), [1] = fill, [2] = current, [3] = queue, [4] = queued/seen flags. */
  p.begin = scratch[0] = (size_t*)alloc_n(n + 1, sizeof(size_t));
  size_t* fill = scratch[1] = (size_t*)alloc_n(n, sizeof(size_t));
  size_t* current = scratch[2] = (size_t*)alloc_n(n, sizeof(size_t));
  size_t* queue = scratch[3] = (size_t*)alloc_n(n, sizeof(size_t));
  size_t* flags = scratch[4] = (size_t*)alloc_n(n, sizeof(size_t));
  p.arcs = (Arc*)(void*)(scratch[5] = (size_t*)alloc_n(2 * m, sizeof(Arc)));
  out->heights = (size_t*)alloc_n(n, sizeof(size_t));
  out->excess = (double*)alloc_n(n, sizeof(double));
  out->result.edge_flow = (double*)alloc_n(m, sizeof(double));
  out->result.min_cut_source_side = (size_t*)alloc_n(n, sizeof(size_t));
  if (!p.begin || !fill || !current || !queue || !flags || !p.arcs || !out->heights || !out->excess ||
      !out->result.edge_flow || !out->result.min_cut_source_side)
    return oom();
  for (size_t v = 0; v <= n; ++v) p.begin[v] = 0;
  for (size_t i = 0; i < m; ++i) {
    ++p.begin[edges[i].from + 1];
    ++p.begin[edges[i].to + 1];
  }
  for (size_t v = 0; v < n; ++v) p.begin[v + 1] += p.begin[v];
  for (size_t v = 0; v < n; ++v) fill[v] = 0;
  for (size_t i = 0; i < m; ++i) {
    const size_t u = edges[i].from, v = edges[i].to;
    const size_t forward = fill[u], reverse = fill[v] + (u == v ? 1 : 0);
    Arc* fa = &p.arcs[p.begin[u] + fill[u]++];
    fa->to = v;
    fa->reverse = reverse;
    fa->input = i;
    fa->capacity = edges[i].capacity;
    fa->forward = true;
    Arc* ra = &p.arcs[p.begin[v] + fill[v]++];
    ra->to = u;
    ra->reverse = forward;
    ra->input = i;
    ra->capacity = 0;
    ra->forward = false;
  }
  out->vertex_count = n;
  size_t* height = out->heights;
  double* excess = out->excess;
  for (size_t v = 0; v < n; ++v) {
    height[v] = 0;
    excess[v] = 0;
    current[v] = 0;
    flags[v] = 0;
  }
  height[source] = n;
  if (capture) {
    if (m > SIZE_MAX - 1 - 2 * n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "preflow history geometry");
    DATAMUNGE_TRY(retain(&p, 1 + m + 2 * n));
    out->initial_heights = (size_t*)alloc_n(n, sizeof(size_t));
    out->initial_excess = (double*)alloc_n(n, sizeof(double));
    if (!out->initial_heights || !out->initial_excess) return oom();
    memcpy(out->initial_heights, height, n * sizeof(size_t));
    memcpy(out->initial_excess, excess, n * sizeof(double));
  }
  datamunge_algorithms_PushRelabelWork* work = &out->work;
  const size_t source_degree = p.begin[source + 1] - p.begin[source];
  for (size_t i = 0; i < source_degree; ++i) {
    DATAMUNGE_TRY(tick(&p, &work->arc_inspections));
    const Arc* a = &p.arcs[p.begin[source] + i];
    if (a->to != source && a->capacity > 0) DATAMUNGE_TRY(push(&p, source, i, a->capacity, true));
  }
  /* FIFO ring buffer; a vertex is queued at most once at a time, so n slots suffice. */
  size_t head = 0, count = 0;
  for (size_t v = 0; v < n; ++v)
    if (v != source && v != sink && excess[v] > 0) {
      queue[(head + count++) % n] = v;
      flags[v] = 1;
    }
  while (count) {
    DATAMUNGE_TRY(tick(&p, &work->queue_pops));
    const size_t u = queue[head];
    head = (head + 1) % n;
    --count;
    flags[u] = 0;
    const size_t degree = p.begin[u + 1] - p.begin[u];
    while (excess[u] > 0) {
      if (current[u] == degree) {
        size_t minimum = SIZE_MAX;
        for (size_t k = 0; k < degree; ++k) {
          DATAMUNGE_TRY(tick(&p, &work->arc_inspections));
          const Arc* a = &p.arcs[p.begin[u] + k];
          if (a->capacity > 0 && height[a->to] < minimum) minimum = height[a->to];
        }
        if (minimum == SIZE_MAX || minimum + 1 <= height[u])
          return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "preflow relabel invariant");
        DATAMUNGE_TRY(tick(&p, &work->relabels));
        if (capture) {
          DATAMUNGE_TRY(retain(&p, 1));
          datamunge_algorithms_PreflowEvent e;
          memset(&e, 0, sizeof e);
          e.kind = DATAMUNGE_ALGORITHMS_PREFLOW_RELABEL;
          e.from = u;
          e.to = u;
          e.input = SIZE_MAX;
          e.height_before = height[u];
          e.height_after = minimum + 1;
          e.target_height = height[u];
          e.from_excess_before = e.from_excess_after = e.to_excess_before = e.to_excess_after = excess[u];
          DATAMUNGE_TRY(record(&p, &e));
        }
        height[u] = minimum + 1;
        current[u] = 0;
        continue;
      }
      DATAMUNGE_TRY(tick(&p, &work->arc_inspections));
      const Arc* a = &p.arcs[p.begin[u] + current[u]];
      if (a->capacity > 0 && height[a->to] != SIZE_MAX && height[u] == height[a->to] + 1) {
        const size_t v = a->to;
        const double amount = a->capacity < excess[u] ? a->capacity : excess[u];
        DATAMUNGE_TRY(push(&p, u, current[u], amount, false));
        if (v != source && v != sink && !flags[v] && excess[v] > 0) {
          queue[(head + count++) % n] = v;
          flags[v] = 1;
        }
      } else
        ++current[u];
    }
  }
  out->result.max_flow = excess[sink];
  out->result.edge_count = m;
  for (size_t i = 0; i < m; ++i) out->result.edge_flow[i] = 0;
  for (size_t k = 0; k < 2 * m; ++k) {
    const Arc* a = &p.arcs[k];
    if (a->forward) out->result.edge_flow[a->input] = p.arcs[p.begin[a->to] + a->reverse].capacity;
  }
  for (size_t v = 0; v < n; ++v) flags[v] = 0;
  head = 0;
  count = 0;
  queue[count++] = source;
  flags[source] = 1;
  while (count) {
    const size_t u = queue[head++];
    --count;
    for (size_t k = p.begin[u]; k < p.begin[u + 1]; ++k) {
      DATAMUNGE_TRY(tick(&p, &work->arc_inspections));
      const Arc* a = &p.arcs[k];
      if (a->capacity > 0 && !flags[a->to]) {
        flags[a->to] = 1;
        queue[head + count++] = a->to;
      }
    }
  }
  for (size_t v = 0; v < n; ++v)
    if (flags[v]) out->result.min_cut_source_side[out->result.min_cut_size++] = v;
  return DATAMUNGE_OK;
}

datamunge_algorithms_PushRelabelOptions datamunge_algorithms_PushRelabelOptions_default(void) {
  datamunge_algorithms_PushRelabelOptions o;
  o.max_operations = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_PushRelabelTrace_free(datamunge_algorithms_PushRelabelTrace* t) {
  if (!t) return;
  datamunge_free(t->result.edge_flow);
  datamunge_free(t->result.min_cut_source_side);
  datamunge_free(t->heights);
  datamunge_free(t->excess);
  datamunge_free(t->initial_heights);
  datamunge_free(t->initial_excess);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_push_relabel_run(size_t n, const datamunge_algorithms_FlowEdge* edges,
                                                       size_t edge_count, size_t source, size_t sink,
                                                       const datamunge_algorithms_PushRelabelOptions* options,
                                                       bool capture, datamunge_algorithms_PushRelabelTrace* out) {
  const datamunge_algorithms_PushRelabelOptions defaults = datamunge_algorithms_PushRelabelOptions_default();
  datamunge_algorithms_PushRelabelTrace t;
  memset(&t, 0, sizeof t);
  size_t* scratch[6] = {NULL, NULL, NULL, NULL, NULL, NULL};
  const datamunge_status st =
      produce(n, edges, edge_count, source, sink, options ? options : &defaults, capture, &t, scratch);
  for (int i = 0; i < 6; ++i) datamunge_free(scratch[i]);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_PushRelabelTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}
