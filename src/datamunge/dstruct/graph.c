/** @file graph.c
 *  @brief Integer-id graphs of graph.h (literal ports of the dstruct graph templates). */
#include <datamunge/base/alloc.h>
#include <datamunge/dstruct/graph.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ shared helpers */

static datamunge_status gr_no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "graph: out of memory"); }

/** Growable list of vertex ids. */
typedef struct gr_list {
  size_t* ids;
  size_t size, cap;
} gr_list;

static datamunge_status gr_list_push(gr_list* l, size_t id) {
  if (l->size == l->cap) {
    const size_t cap = l->cap ? 2 * l->cap : 4;
    size_t* ids = (size_t*)datamunge_realloc(l->ids, cap * sizeof *ids);
    if (!ids) return gr_no_memory();
    l->ids = ids;
    l->cap = cap;
  }
  l->ids[l->size++] = id;
  return DATAMUNGE_OK;
}

static size_t gr_list_find(const gr_list* l, size_t id) {
  for (size_t i = 0; i < l->size; ++i)
    if (l->ids[i] == id) return i;
  return SIZE_MAX;
}

static void gr_list_erase_at(gr_list* l, size_t i) {
  memmove(l->ids + i, l->ids + i + 1, (l->size - i - 1) * sizeof *l->ids);
  --l->size;
}

static int gr_list_erase_first(gr_list* l, size_t id) {
  const size_t i = gr_list_find(l, id);
  if (i == SIZE_MAX) return 0;
  gr_list_erase_at(l, i);
  return 1;
}

static datamunge_status gr_list_copy(gr_list* dst, const gr_list* src) {
  dst->ids = NULL;
  dst->size = dst->cap = 0;
  if (!src->size) return DATAMUNGE_OK;
  dst->ids = (size_t*)datamunge_alloc(src->size * sizeof *dst->ids);
  if (!dst->ids) return gr_no_memory();
  memcpy(dst->ids, src->ids, src->size * sizeof *dst->ids);
  dst->size = dst->cap = src->size;
  return DATAMUNGE_OK;
}

/** Array of adjacency lists (one per vertex). */
typedef struct gr_lists {
  gr_list* lists;
  size_t size, cap;
} gr_lists;

static datamunge_status gr_lists_append(gr_lists* a) {
  if (a->size == a->cap) {
    const size_t cap = a->cap ? 2 * a->cap : 8;
    gr_list* lists = (gr_list*)datamunge_realloc(a->lists, cap * sizeof *lists);
    if (!lists) return gr_no_memory();
    a->lists = lists;
    a->cap = cap;
  }
  memset(&a->lists[a->size++], 0, sizeof(gr_list));
  return DATAMUNGE_OK;
}

static void gr_lists_release(gr_lists* a) {
  for (size_t i = 0; i < a->size; ++i) datamunge_free(a->lists[i].ids);
  datamunge_free(a->lists);
  a->lists = NULL;
  a->size = a->cap = 0;
}

static void gr_lists_clear(gr_lists* a) {
  for (size_t i = 0; i < a->size; ++i) datamunge_free(a->lists[i].ids);
  a->size = 0;
}

static datamunge_status gr_lists_copy(gr_lists* dst, const gr_lists* src) {
  memset(dst, 0, sizeof *dst);
  if (!src->size) return DATAMUNGE_OK;
  dst->lists = (gr_list*)datamunge_calloc(src->size, sizeof *dst->lists);
  if (!dst->lists) return gr_no_memory();
  dst->cap = src->size;
  for (size_t i = 0; i < src->size; ++i) {
    DATAMUNGE_TRY(gr_list_copy(&dst->lists[i], &src->lists[i]));
    dst->size = i + 1;
  }
  return DATAMUNGE_OK;
}

/* Removes list v and renumbers ids above v in every remaining list. */
static void gr_lists_remove(gr_lists* a, size_t v) {
  datamunge_free(a->lists[v].ids);
  memmove(a->lists + v, a->lists + v + 1, (a->size - v - 1) * sizeof *a->lists);
  --a->size;
  for (size_t i = 0; i < a->size; ++i)
    for (size_t k = 0; k < a->lists[i].size; ++k)
      if (a->lists[i].ids[k] > v) --a->lists[i].ids[k];
}

static datamunge_status gr_check(size_t v, size_t n, const char* type) {
  return v < n ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_OUT_OF_RANGE, "%s vertex not found", type);
}

/* Breadth-first order over adjacency lists. */
static datamunge_status gr_bfs(const gr_lists* adj, size_t start, size_t* order, size_t* count) {
  const size_t n = adj->size;
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  if (!visited) return gr_no_memory();
  size_t head = 0, tail = 0;
  order[tail++] = start; /* order doubles as the queue */
  visited[start] = 1;
  while (head < tail) {
    const size_t current = order[head++];
    const gr_list* l = &adj->lists[current];
    for (size_t k = 0; k < l->size; ++k) {
      const size_t nb = l->ids[k];
      if (visited[nb]) continue;
      visited[nb] = 1;
      order[tail++] = nb;
    }
  }
  *count = tail;
  datamunge_free(visited);
  return DATAMUNGE_OK;
}

/* Depth-first preorder: pop, skip visited, push unvisited neighbors in reverse. */
static datamunge_status gr_dfs(const gr_lists* adj, size_t start, size_t* order, size_t* count) {
  const size_t n = adj->size;
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  gr_list stack = {NULL, 0, 0};
  datamunge_status status = visited ? gr_list_push(&stack, start) : gr_no_memory();
  size_t produced = 0;
  while (status == DATAMUNGE_OK && stack.size) {
    const size_t current = stack.ids[--stack.size];
    if (visited[current]) continue;
    visited[current] = 1;
    order[produced++] = current;
    const gr_list* l = &adj->lists[current];
    for (size_t k = l->size; k-- > 0 && status == DATAMUNGE_OK;)
      if (!visited[l->ids[k]]) status = gr_list_push(&stack, l->ids[k]);
  }
  *count = produced;
  datamunge_free(stack.ids);
  datamunge_free(visited);
  return status;
}

static datamunge_status gr_contains_path(const gr_lists* adj, size_t src, size_t dst, int* result) {
  *result = 0;
  if (src == dst) {
    *result = 1;
    return DATAMUNGE_OK;
  }
  size_t* order = (size_t*)datamunge_alloc((adj->size + 1) * sizeof *order);
  if (!order) return gr_no_memory();
  size_t count = 0;
  const datamunge_status status = gr_bfs(adj, src, order, &count);
  for (size_t i = 0; status == DATAMUNGE_OK && i < count; ++i)
    if (order[i] == dst) *result = 1;
  datamunge_free(order);
  return status;
}

/* Undirected cycle search from start (mark at push; skip the edge back to the parent once). */
static int gr_undirected_cycle_from(const gr_lists* adj, size_t start, unsigned char* visited, gr_list* stack,
                                    datamunge_status* status) {
  stack->size = 0;
  if ((*status = gr_list_push(stack, start)) != DATAMUNGE_OK) return 0;
  if ((*status = gr_list_push(stack, start)) != DATAMUNGE_OK) return 0;
  visited[start] = 1;
  while (stack->size) {
    const size_t parent = stack->ids[--stack->size];
    const size_t current = stack->ids[--stack->size];
    int skipped_parent_edge = 0;
    const gr_list* l = &adj->lists[current];
    for (size_t k = 0; k < l->size; ++k) {
      const size_t nb = l->ids[k];
      if (!skipped_parent_edge && nb == parent && current != start) {
        skipped_parent_edge = 1;
        continue;
      }
      if (visited[nb]) return 1;
      visited[nb] = 1;
      if ((*status = gr_list_push(stack, nb)) != DATAMUNGE_OK) return 0;
      if ((*status = gr_list_push(stack, current)) != DATAMUNGE_OK) return 0;
    }
  }
  return 0;
}

/* ------------------------------------------------------------------ DirectedGraph */

struct datamunge_dstruct_DirectedGraph {
  gr_lists out, in;
  size_t edges;
};

#define DG "DirectedGraph"

datamunge_status datamunge_dstruct_DirectedGraph_create(datamunge_dstruct_DirectedGraph** out) {
  *out = (datamunge_dstruct_DirectedGraph*)datamunge_calloc(1, sizeof **out);
  return *out ? DATAMUNGE_OK : gr_no_memory();
}

void datamunge_dstruct_DirectedGraph_free(datamunge_dstruct_DirectedGraph* g) {
  if (!g) return;
  gr_lists_release(&g->out);
  gr_lists_release(&g->in);
  datamunge_free(g);
}

datamunge_status datamunge_dstruct_DirectedGraph_copy(const datamunge_dstruct_DirectedGraph* g,
                                                      datamunge_dstruct_DirectedGraph** out) {
  DATAMUNGE_TRY(datamunge_dstruct_DirectedGraph_create(out));
  datamunge_status status = gr_lists_copy(&(*out)->out, &g->out);
  if (status == DATAMUNGE_OK) status = gr_lists_copy(&(*out)->in, &g->in);
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_DirectedGraph_free(*out);
    *out = NULL;
    return status;
  }
  (*out)->edges = g->edges;
  return DATAMUNGE_OK;
}

size_t datamunge_dstruct_DirectedGraph_vertex_count(const datamunge_dstruct_DirectedGraph* g) { return g->out.size; }
size_t datamunge_dstruct_DirectedGraph_edge_count(const datamunge_dstruct_DirectedGraph* g) { return g->edges; }

void datamunge_dstruct_DirectedGraph_clear(datamunge_dstruct_DirectedGraph* g) {
  gr_lists_clear(&g->out);
  gr_lists_clear(&g->in);
  g->edges = 0;
}

datamunge_status datamunge_dstruct_DirectedGraph_add_vertex(datamunge_dstruct_DirectedGraph* g, size_t* id) {
  DATAMUNGE_TRY(gr_lists_append(&g->out));
  const datamunge_status status = gr_lists_append(&g->in);
  if (status != DATAMUNGE_OK) {
    --g->out.size;
    return status;
  }
  *id = g->out.size - 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DirectedGraph_remove_vertex(datamunge_dstruct_DirectedGraph* g, size_t v) {
  DATAMUNGE_TRY(gr_check(v, g->out.size, DG));
  const gr_list* outgoing = &g->out.lists[v];
  for (size_t k = 0; k < outgoing->size; ++k) {
    gr_list_erase_first(&g->in.lists[outgoing->ids[k]], v);
    --g->edges;
  }
  const gr_list* incoming = &g->in.lists[v];
  for (size_t k = 0; k < incoming->size; ++k) {
    if (incoming->ids[k] == v) continue;
    gr_list_erase_first(&g->out.lists[incoming->ids[k]], v);
    --g->edges;
  }
  gr_lists_remove(&g->out, v);
  gr_lists_remove(&g->in, v);
  return DATAMUNGE_OK;
}

int datamunge_dstruct_DirectedGraph_has_edge(const datamunge_dstruct_DirectedGraph* g, size_t src, size_t dst) {
  return src < g->out.size && gr_list_find(&g->out.lists[src], dst) != SIZE_MAX;
}

datamunge_status datamunge_dstruct_DirectedGraph_add_edge(datamunge_dstruct_DirectedGraph* g, size_t src, size_t dst,
                                                          int* added) {
  *added = 0;
  DATAMUNGE_TRY(gr_check(src, g->out.size, DG));
  DATAMUNGE_TRY(gr_check(dst, g->out.size, DG));
  if (datamunge_dstruct_DirectedGraph_has_edge(g, src, dst)) return DATAMUNGE_OK;
  DATAMUNGE_TRY(gr_list_push(&g->out.lists[src], dst));
  const datamunge_status status = gr_list_push(&g->in.lists[dst], src);
  if (status != DATAMUNGE_OK) {
    --g->out.lists[src].size;
    return status;
  }
  ++g->edges;
  *added = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DirectedGraph_remove_edge(datamunge_dstruct_DirectedGraph* g, size_t src, size_t dst,
                                                             int* removed) {
  *removed = 0;
  if (!datamunge_dstruct_DirectedGraph_has_edge(g, src, dst)) return DATAMUNGE_OK;
  gr_list_erase_first(&g->out.lists[src], dst);
  gr_list_erase_first(&g->in.lists[dst], src);
  --g->edges;
  *removed = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DirectedGraph_outgoing(const datamunge_dstruct_DirectedGraph* g, size_t v,
                                                          const size_t** ids, size_t* count) {
  DATAMUNGE_TRY(gr_check(v, g->out.size, DG));
  *ids = g->out.lists[v].ids;
  *count = g->out.lists[v].size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DirectedGraph_incoming(const datamunge_dstruct_DirectedGraph* g, size_t v,
                                                          const size_t** ids, size_t* count) {
  DATAMUNGE_TRY(gr_check(v, g->in.size, DG));
  *ids = g->in.lists[v].ids;
  *count = g->in.lists[v].size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_DirectedGraph_bfs(const datamunge_dstruct_DirectedGraph* g, size_t start,
                                                     size_t* order, size_t* count) {
  *count = 0;
  DATAMUNGE_TRY(gr_check(start, g->out.size, DG));
  return gr_bfs(&g->out, start, order, count);
}

datamunge_status datamunge_dstruct_DirectedGraph_dfs(const datamunge_dstruct_DirectedGraph* g, size_t start,
                                                     size_t* order, size_t* count) {
  *count = 0;
  DATAMUNGE_TRY(gr_check(start, g->out.size, DG));
  return gr_dfs(&g->out, start, order, count);
}

datamunge_status datamunge_dstruct_DirectedGraph_contains_path(const datamunge_dstruct_DirectedGraph* g, size_t src,
                                                               size_t dst, int* result) {
  *result = 0;
  DATAMUNGE_TRY(gr_check(src, g->out.size, DG));
  DATAMUNGE_TRY(gr_check(dst, g->out.size, DG));
  return gr_contains_path(&g->out, src, dst, result);
}

datamunge_status datamunge_dstruct_DirectedGraph_transpose(const datamunge_dstruct_DirectedGraph* g,
                                                           datamunge_dstruct_DirectedGraph** out) {
  DATAMUNGE_TRY(datamunge_dstruct_DirectedGraph_create(out));
  datamunge_dstruct_DirectedGraph* t = *out;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t v = 0; status == DATAMUNGE_OK && v < g->out.size; ++v) {
    size_t id = 0;
    status = datamunge_dstruct_DirectedGraph_add_vertex(t, &id);
  }
  for (size_t src = 0; status == DATAMUNGE_OK && src < g->out.size; ++src)
    for (size_t k = 0; status == DATAMUNGE_OK && k < g->out.lists[src].size; ++k) {
      int added = 0;
      status = datamunge_dstruct_DirectedGraph_add_edge(t, g->out.lists[src].ids[k], src, &added);
    }
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_DirectedGraph_free(t);
    *out = NULL;
  }
  return status;
}

datamunge_status datamunge_dstruct_DirectedGraph_topological_sort(const datamunge_dstruct_DirectedGraph* g,
                                                                  size_t* order) {
  const size_t n = g->out.size;
  size_t* indegree = (size_t*)datamunge_alloc((n + 1) * sizeof *indegree);
  size_t* ready = (size_t*)datamunge_alloc((n + 1) * sizeof *ready);
  if (!indegree || !ready) {
    datamunge_free(indegree);
    datamunge_free(ready);
    return gr_no_memory();
  }
  size_t head = 0, tail = 0, produced = 0;
  for (size_t v = 0; v < n; ++v) indegree[v] = g->in.lists[v].size;
  for (size_t v = 0; v < n; ++v)
    if (indegree[v] == 0) ready[tail++] = v;
  while (head < tail) {
    const size_t current = ready[head++];
    order[produced++] = current;
    const gr_list* l = &g->out.lists[current];
    for (size_t k = 0; k < l->size; ++k)
      if (--indegree[l->ids[k]] == 0) ready[tail++] = l->ids[k];
  }
  datamunge_free(indegree);
  datamunge_free(ready);
  if (produced != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DirectedGraph::topological_sort requires an acyclic graph");
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ UndirectedGraph */

struct datamunge_dstruct_UndirectedGraph {
  gr_lists adj;
  size_t edges;
};

#define UG "UndirectedGraph"

datamunge_status datamunge_dstruct_UndirectedGraph_create(datamunge_dstruct_UndirectedGraph** out) {
  *out = (datamunge_dstruct_UndirectedGraph*)datamunge_calloc(1, sizeof **out);
  return *out ? DATAMUNGE_OK : gr_no_memory();
}

void datamunge_dstruct_UndirectedGraph_free(datamunge_dstruct_UndirectedGraph* g) {
  if (!g) return;
  gr_lists_release(&g->adj);
  datamunge_free(g);
}

datamunge_status datamunge_dstruct_UndirectedGraph_copy(const datamunge_dstruct_UndirectedGraph* g,
                                                        datamunge_dstruct_UndirectedGraph** out) {
  DATAMUNGE_TRY(datamunge_dstruct_UndirectedGraph_create(out));
  const datamunge_status status = gr_lists_copy(&(*out)->adj, &g->adj);
  if (status != DATAMUNGE_OK) {
    datamunge_dstruct_UndirectedGraph_free(*out);
    *out = NULL;
    return status;
  }
  (*out)->edges = g->edges;
  return DATAMUNGE_OK;
}

size_t datamunge_dstruct_UndirectedGraph_vertex_count(const datamunge_dstruct_UndirectedGraph* g) {
  return g->adj.size;
}
size_t datamunge_dstruct_UndirectedGraph_edge_count(const datamunge_dstruct_UndirectedGraph* g) { return g->edges; }

void datamunge_dstruct_UndirectedGraph_clear(datamunge_dstruct_UndirectedGraph* g) {
  gr_lists_clear(&g->adj);
  g->edges = 0;
}

datamunge_status datamunge_dstruct_UndirectedGraph_add_vertex(datamunge_dstruct_UndirectedGraph* g, size_t* id) {
  DATAMUNGE_TRY(gr_lists_append(&g->adj));
  *id = g->adj.size - 1;
  return DATAMUNGE_OK;
}

int datamunge_dstruct_UndirectedGraph_has_edge(const datamunge_dstruct_UndirectedGraph* g, size_t a, size_t b) {
  return a < g->adj.size && gr_list_find(&g->adj.lists[a], b) != SIZE_MAX;
}

datamunge_status datamunge_dstruct_UndirectedGraph_remove_vertex(datamunge_dstruct_UndirectedGraph* g, size_t v) {
  DATAMUNGE_TRY(gr_check(v, g->adj.size, UG));
  const gr_list* neighbors = &g->adj.lists[v];
  for (size_t k = 0; k < neighbors->size; ++k) {
    if (neighbors->ids[k] == v) continue;
    gr_list_erase_first(&g->adj.lists[neighbors->ids[k]], v);
    --g->edges;
  }
  if (datamunge_dstruct_UndirectedGraph_has_edge(g, v, v)) --g->edges;
  gr_lists_remove(&g->adj, v);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_UndirectedGraph_add_edge(datamunge_dstruct_UndirectedGraph* g, size_t a, size_t b,
                                                            int* added) {
  *added = 0;
  DATAMUNGE_TRY(gr_check(a, g->adj.size, UG));
  DATAMUNGE_TRY(gr_check(b, g->adj.size, UG));
  if (datamunge_dstruct_UndirectedGraph_has_edge(g, a, b)) return DATAMUNGE_OK;
  DATAMUNGE_TRY(gr_list_push(&g->adj.lists[a], b));
  if (a != b) {
    const datamunge_status status = gr_list_push(&g->adj.lists[b], a);
    if (status != DATAMUNGE_OK) {
      --g->adj.lists[a].size;
      return status;
    }
  }
  ++g->edges;
  *added = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_UndirectedGraph_remove_edge(datamunge_dstruct_UndirectedGraph* g, size_t a, size_t b,
                                                               int* removed) {
  *removed = 0;
  if (!datamunge_dstruct_UndirectedGraph_has_edge(g, a, b)) return DATAMUNGE_OK;
  gr_list_erase_first(&g->adj.lists[a], b);
  if (a != b) gr_list_erase_first(&g->adj.lists[b], a);
  --g->edges;
  *removed = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_UndirectedGraph_neighbors(const datamunge_dstruct_UndirectedGraph* g, size_t v,
                                                             const size_t** ids, size_t* count) {
  DATAMUNGE_TRY(gr_check(v, g->adj.size, UG));
  *ids = g->adj.lists[v].ids;
  *count = g->adj.lists[v].size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_UndirectedGraph_bfs(const datamunge_dstruct_UndirectedGraph* g, size_t start,
                                                       size_t* order, size_t* count) {
  *count = 0;
  DATAMUNGE_TRY(gr_check(start, g->adj.size, UG));
  return gr_bfs(&g->adj, start, order, count);
}

datamunge_status datamunge_dstruct_UndirectedGraph_dfs(const datamunge_dstruct_UndirectedGraph* g, size_t start,
                                                       size_t* order, size_t* count) {
  *count = 0;
  DATAMUNGE_TRY(gr_check(start, g->adj.size, UG));
  return gr_dfs(&g->adj, start, order, count);
}

datamunge_status datamunge_dstruct_UndirectedGraph_contains_path(const datamunge_dstruct_UndirectedGraph* g, size_t src,
                                                                 size_t dst, int* result) {
  *result = 0;
  DATAMUNGE_TRY(gr_check(src, g->adj.size, UG));
  DATAMUNGE_TRY(gr_check(dst, g->adj.size, UG));
  return gr_contains_path(&g->adj, src, dst, result);
}

datamunge_status datamunge_dstruct_UndirectedGraph_connected_components(const datamunge_dstruct_UndirectedGraph* g,
                                                                        size_t* order, size_t* offsets,
                                                                        size_t* count) {
  const size_t n = g->adj.size;
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  if (!visited) return gr_no_memory();
  size_t components = 0, filled = 0;
  offsets[0] = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t v = 0; v < n && status == DATAMUNGE_OK; ++v) {
    if (visited[v]) continue;
    size_t produced = 0;
    status = gr_bfs(&g->adj, v, order + filled, &produced);
    for (size_t i = 0; i < produced; ++i) visited[order[filled + i]] = 1;
    filled += produced;
    offsets[++components] = filled;
  }
  *count = components;
  datamunge_free(visited);
  return status;
}

datamunge_status datamunge_dstruct_UndirectedGraph_has_cycle(const datamunge_dstruct_UndirectedGraph* g, int* result) {
  *result = 0;
  const size_t n = g->adj.size;
  for (size_t v = 0; v < n; ++v)
    if (datamunge_dstruct_UndirectedGraph_has_edge(g, v, v)) {
      *result = 1;
      return DATAMUNGE_OK;
    }
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  if (!visited) return gr_no_memory();
  gr_list stack = {NULL, 0, 0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t start = 0; start < n && status == DATAMUNGE_OK && !*result; ++start) {
    if (visited[start]) continue;
    *result = gr_undirected_cycle_from(&g->adj, start, visited, &stack, &status);
  }
  datamunge_free(stack.ids);
  datamunge_free(visited);
  return status;
}

/* ------------------------------------------------------------------ WeightedGraph_S */

#define DM_T double
#define DM_S f64
#include "graph_impl.h"

#define DM_T float
#define DM_S f32
#include "graph_impl.h"

#define DM_T int64_t
#define DM_S i64
#include "graph_impl.h"

#define DM_T int32_t
#define DM_S i32
#include "graph_impl.h"
