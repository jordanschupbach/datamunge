/** @file reverse_delete.c
 *  @brief One reverse-delete connectivity producer, retaining original edge identities. */
#include <datamunge/algorithms/reverse_delete.h>

#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_ReverseDeleteOptions datamunge_algorithms_ReverseDeleteOptions_default(void) {
  datamunge_algorithms_ReverseDeleteOptions o;
  o.max_vertices = 1000000;
  o.max_edges = 1000000;
  o.max_edge_visits = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_ReverseDeleteRun_free(datamunge_algorithms_ReverseDeleteRun* run) {
  if (!run) return;
  datamunge_free(run->forest.edges);
  datamunge_free(run->order);
  datamunge_free(run->kept);
  for (size_t i = 0; i < run->step_count; ++i) datamunge_free(run->steps[i].kept);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

/* Descending weight, then ascending id (a strict total order on finite weights). */
static int rd_before(const datamunge_algorithms_WeightedEdge* e, size_t i, size_t j) {
  const double a = e[i].weight, b = e[j].weight;
  return a > b || (a == b && i < j);
}

static void rd_sort(size_t* v, size_t* tmp, size_t n, const datamunge_algorithms_WeightedEdge* e) {
  if (n < 2) return;
  const size_t h = n / 2;
  rd_sort(v, tmp, h, e);
  rd_sort(v + h, tmp, n - h, e);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = rd_before(e, v[j], v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

typedef struct rd_sets {
  size_t* parent;
  size_t* size;
  size_t components;
} rd_sets;

static size_t rd_root(rd_sets* s, size_t x) {
  while (s->parent[x] != x) {
    s->parent[x] = s->parent[s->parent[x]];
    x = s->parent[x];
  }
  return x;
}

static void rd_join(rd_sets* s, size_t a, size_t b) {
  a = rd_root(s, a);
  b = rd_root(s, b);
  if (a == b) return;
  if (s->size[a] < s->size[b]) {
    const size_t t = a;
    a = b;
    b = t;
  }
  s->parent[b] = a;
  s->size[a] += s->size[b];
  --s->components;
}

static datamunge_status rd_components(size_t n, const datamunge_algorithms_WeightedEdge* edges, size_t m,
                                      const datamunge_algorithms_ReverseDeleteOptions* o,
                                      datamunge_algorithms_ReverseDeleteRun* out, rd_sets* sets, size_t skip,
                                      size_t* count) {
  for (size_t i = 0; i < n; ++i) {
    sets->parent[i] = i;
    sets->size[i] = 1;
  }
  sets->components = n;
  if (out->connectivity_passes == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete: pass capacity");
  ++out->connectivity_passes;
  for (size_t k = 0; k < m; ++k) {
    const size_t id = out->order[k];
    if (out->edge_visits == SIZE_MAX || (o->max_edge_visits && out->edge_visits >= o->max_edge_visits))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete: work policy");
    ++out->edge_visits;
    if (out->kept[id] && id != skip) {
      if (out->union_attempts == SIZE_MAX)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete: union capacity");
      ++out->union_attempts;
      rd_join(sets, edges[id].u, edges[id].v);
    }
  }
  *count = sets->components;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_reverse_delete_run(size_t n, const datamunge_algorithms_WeightedEdge* edges,
                                                         size_t m,
                                                         const datamunge_algorithms_ReverseDeleteOptions* options,
                                                         int capture, datamunge_algorithms_ReverseDeleteRun* out) {
  memset(out, 0, sizeof *out);
  const datamunge_algorithms_ReverseDeleteOptions o =
      options ? *options : datamunge_algorithms_ReverseDeleteOptions_default();
  if ((o.max_vertices && n > o.max_vertices) || (o.max_edges && m > o.max_edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete: input policy");
  for (size_t i = 0; i < m; ++i)
    if (edges[i].u >= n || edges[i].v >= n || !isfinite(edges[i].weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reverse delete: invalid edge");
  datamunge_status st = DATAMUNGE_OK;
  rd_sets sets = {NULL, NULL, 0};
  size_t* tmp = NULL;
  size_t steps_cap = 0;
  out->edge_count = m;
  out->order = (size_t*)datamunge_calloc(m ? m : 1, sizeof(size_t));
  out->kept = (char*)datamunge_alloc(m ? m : 1);
  tmp = (size_t*)datamunge_calloc(m ? m : 1, sizeof(size_t));
  sets.parent = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  sets.size = (size_t*)datamunge_calloc(n ? n : 1, sizeof(size_t));
  if (!out->order || !out->kept || !tmp || !sets.parent || !sets.size) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "reverse delete: out of memory");
    goto done;
  }
  for (size_t i = 0; i < m; ++i) out->order[i] = i;
  rd_sort(out->order, tmp, m, edges);
  memset(out->kept, 1, m);
  size_t retained = 0;
  st = rd_components(n, edges, m, &o, out, &sets, m, &out->initial_components);
  if (st != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < m; ++k) {
    const size_t id = out->order[k];
    if (capture) {
      if (m == SIZE_MAX || m + 1 > SIZE_MAX - retained ||
          (o.max_trace_entries && (retained > o.max_trace_entries || m + 1 > o.max_trace_entries - retained))) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete: history policy");
        goto done;
      }
      retained += m + 1;
    }
    size_t count = 0;
    st = rd_components(n, edges, m, &o, out, &sets, id, &count);
    if (st != DATAMUNGE_OK) goto done;
    const bool removed = count == out->initial_components;
    if (removed) out->kept[id] = 0;
    if (capture) {
      if (out->step_count == steps_cap) {
        const size_t cap = steps_cap ? steps_cap * 2 : 8;
        datamunge_algorithms_ReverseDeleteStep* grown = (datamunge_algorithms_ReverseDeleteStep*)datamunge_realloc(
            out->steps, cap * sizeof *grown);
        if (!grown) {
          st = datamunge_error(DATAMUNGE_NO_MEMORY, "reverse delete: out of memory");
          goto done;
        }
        out->steps = grown;
        steps_cap = cap;
      }
      char* mask = (char*)datamunge_alloc(m);
      if (!mask) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "reverse delete: out of memory");
        goto done;
      }
      memcpy(mask, out->kept, m);
      datamunge_algorithms_ReverseDeleteStep* s = &out->steps[out->step_count++];
      s->edge_index = id;
      s->components_without = count;
      s->removed = removed;
      s->kept = mask;
    }
  }
  {
    size_t kept_count = 0;
    for (size_t i = 0; i < m; ++i) kept_count += out->kept[i] ? 1 : 0;
    out->forest.edges = (datamunge_algorithms_WeightedEdge*)datamunge_calloc(kept_count ? kept_count : 1,
                                                                            sizeof(datamunge_algorithms_WeightedEdge));
    if (!out->forest.edges) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "reverse delete: out of memory");
      goto done;
    }
    long double total = 0;
    for (size_t k = 0; k < m; ++k) {
      const size_t id = out->order[k];
      if (out->kept[id]) {
        out->forest.edges[out->forest.edge_count++] = edges[id];
        total += edges[id].weight;
      }
    }
    if (!isfinite(total) || fabsl(total) > DBL_MAX) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "reverse delete: total weight");
      goto done;
    }
    out->forest.total_weight = (double)total;
    out->forest.is_connected = n <= 1 || out->initial_components == 1;
  }
done:
  datamunge_free(tmp);
  datamunge_free(sets.parent);
  datamunge_free(sets.size);
  if (st != DATAMUNGE_OK) datamunge_algorithms_ReverseDeleteRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_reverse_delete_cycle(size_t n, datamunge_algorithms_WeightedEdge** out) {
  *out = NULL;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reverse delete cycle: need three vertices");
  if (n > 100000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "reverse delete cycle: vertex policy");
  datamunge_algorithms_WeightedEdge* e =
      (datamunge_algorithms_WeightedEdge*)datamunge_calloc(n, sizeof(datamunge_algorithms_WeightedEdge));
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "reverse delete cycle: out of memory");
  for (size_t i = 0; i + 1 < n; ++i) {
    e[i].u = i;
    e[i].v = i + 1;
    e[i].weight = (double)(i + 1);
  }
  e[n - 1].u = n - 1;
  e[n - 1].v = 0;
  e[n - 1].weight = (double)n;
  *out = e;
  return DATAMUNGE_OK;
}
