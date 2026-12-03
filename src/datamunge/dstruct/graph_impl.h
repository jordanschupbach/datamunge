/** @file graph_impl.h
 *  @brief WeightedGraph_S of graph.h, instantiated per weight type by graph.c (literal port of
 *         the WeightedGraph template; recursive Tarjan and cycle search run on explicit stacks).
 *
 *  Define before including: DM_T (weight type), DM_S (suffix).
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_WG DM_SFX(datamunge_dstruct_WeightedGraph)
#define DM_FN(name) DM_CAT(DM_WG, DM_CAT(_, name))
#define DM_LOCAL(name) DM_SFX(DM_CAT(wg_, name))
#define WG "WeightedGraph"

/** Adjacency list with weights. */
typedef struct DM_LOCAL(list) {
  size_t* ids;
  DM_T* weights;
  size_t size, cap;
} DM_LOCAL(list);

struct DM_WG {
  int directed;
  DM_LOCAL(list) * adj;
  size_t size, cap;
  size_t edges;
};

static datamunge_status DM_LOCAL(push)(DM_LOCAL(list) * l, size_t id, DM_T w) {
  if (l->size == l->cap) {
    const size_t cap = l->cap ? 2 * l->cap : 4;
    size_t* ids = (size_t*)datamunge_realloc(l->ids, cap * sizeof *ids);
    if (!ids) return gr_no_memory();
    l->ids = ids;
    DM_T* weights = (DM_T*)datamunge_realloc(l->weights, cap * sizeof *weights);
    if (!weights) return gr_no_memory();
    l->weights = weights;
    l->cap = cap;
  }
  l->ids[l->size] = id;
  l->weights[l->size++] = w;
  return DATAMUNGE_OK;
}

static size_t DM_LOCAL(find)(const DM_LOCAL(list) * l, size_t id) {
  for (size_t i = 0; i < l->size; ++i)
    if (l->ids[i] == id) return i;
  return SIZE_MAX;
}

static int DM_LOCAL(erase_to)(DM_LOCAL(list) * l, size_t id) {
  const size_t i = DM_LOCAL(find)(l, id);
  if (i == SIZE_MAX) return 0;
  memmove(l->ids + i, l->ids + i + 1, (l->size - i - 1) * sizeof *l->ids);
  memmove(l->weights + i, l->weights + i + 1, (l->size - i - 1) * sizeof *l->weights);
  --l->size;
  return 1;
}

datamunge_status DM_FN(create)(int directed, DM_WG** out) {
  *out = (DM_WG*)datamunge_calloc(1, sizeof **out);
  if (!*out) return gr_no_memory();
  (*out)->directed = directed != 0;
  return DATAMUNGE_OK;
}

void DM_FN(clear)(DM_WG* g) {
  for (size_t i = 0; i < g->size; ++i) {
    datamunge_free(g->adj[i].ids);
    datamunge_free(g->adj[i].weights);
  }
  g->size = 0;
  g->edges = 0;
}

void DM_FN(free)(DM_WG* g) {
  if (!g) return;
  DM_FN(clear)(g);
  datamunge_free(g->adj);
  datamunge_free(g);
}

datamunge_status DM_FN(copy)(const DM_WG* g, DM_WG** out) {
  DATAMUNGE_TRY(DM_FN(create)(g->directed, out));
  DM_WG* c = *out;
  datamunge_status status = DATAMUNGE_OK;
  if (g->size) {
    c->adj = (DM_LOCAL(list)*)datamunge_calloc(g->size, sizeof *c->adj);
    if (!c->adj) status = gr_no_memory();
    c->cap = c->adj ? g->size : 0;
  }
  for (size_t v = 0; status == DATAMUNGE_OK && v < g->size; ++v) {
    c->size = v + 1;
    for (size_t k = 0; status == DATAMUNGE_OK && k < g->adj[v].size; ++k)
      status = DM_LOCAL(push)(&c->adj[v], g->adj[v].ids[k], g->adj[v].weights[k]);
  }
  if (status != DATAMUNGE_OK) {
    DM_FN(free)(c);
    *out = NULL;
    return status;
  }
  c->edges = g->edges;
  return DATAMUNGE_OK;
}

int DM_FN(directed)(const DM_WG* g) { return g->directed; }
size_t DM_FN(vertex_count)(const DM_WG* g) { return g->size; }
size_t DM_FN(edge_count)(const DM_WG* g) { return g->edges; }

datamunge_status DM_FN(add_vertex)(DM_WG* g, size_t* id) {
  if (g->size == g->cap) {
    const size_t cap = g->cap ? 2 * g->cap : 8;
    DM_LOCAL(list)* adj = (DM_LOCAL(list)*)datamunge_realloc(g->adj, cap * sizeof *adj);
    if (!adj) return gr_no_memory();
    g->adj = adj;
    g->cap = cap;
  }
  memset(&g->adj[g->size], 0, sizeof g->adj[g->size]);
  *id = g->size++;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(remove_vertex)(DM_WG* g, size_t v) {
  DATAMUNGE_TRY(gr_check(v, g->size, WG));
  if (g->directed) {
    g->edges -= g->adj[v].size;
    for (size_t src = 0; src < g->size; ++src) {
      if (src == v) continue;
      g->edges -= (size_t)DM_LOCAL(erase_to)(&g->adj[src], v);
    }
  } else {
    for (size_t k = 0; k < g->adj[v].size; ++k) {
      if (g->adj[v].ids[k] == v) continue;
      DM_LOCAL(erase_to)(&g->adj[g->adj[v].ids[k]], v);
    }
    g->edges -= g->adj[v].size;
  }
  datamunge_free(g->adj[v].ids);
  datamunge_free(g->adj[v].weights);
  memmove(g->adj + v, g->adj + v + 1, (g->size - v - 1) * sizeof *g->adj);
  --g->size;
  for (size_t i = 0; i < g->size; ++i)
    for (size_t k = 0; k < g->adj[i].size; ++k)
      if (g->adj[i].ids[k] > v) --g->adj[i].ids[k];
  return DATAMUNGE_OK;
}

int DM_FN(has_edge)(const DM_WG* g, size_t src, size_t dst) {
  return src < g->size && DM_LOCAL(find)(&g->adj[src], dst) != SIZE_MAX;
}

datamunge_status DM_FN(add_edge)(DM_WG* g, size_t src, size_t dst, DM_T weight, int* is_new) {
  *is_new = 0;
  DATAMUNGE_TRY(gr_check(src, g->size, WG));
  DATAMUNGE_TRY(gr_check(dst, g->size, WG));
  const size_t forward = DM_LOCAL(find)(&g->adj[src], dst);
  const int fresh = forward == SIZE_MAX;
  if (fresh)
    DATAMUNGE_TRY(DM_LOCAL(push)(&g->adj[src], dst, weight));
  else
    g->adj[src].weights[forward] = weight;
  if (!g->directed && src != dst) {
    const size_t backward = DM_LOCAL(find)(&g->adj[dst], src);
    if (backward == SIZE_MAX) {
      const datamunge_status status = DM_LOCAL(push)(&g->adj[dst], src, weight);
      if (status != DATAMUNGE_OK) {
        if (fresh) --g->adj[src].size;
        return status;
      }
    } else {
      g->adj[dst].weights[backward] = weight;
    }
  }
  if (fresh) ++g->edges;
  *is_new = fresh;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(remove_edge)(DM_WG* g, size_t src, size_t dst, int* removed) {
  *removed = 0;
  if (!DM_FN(has_edge)(g, src, dst)) return DATAMUNGE_OK;
  DM_LOCAL(erase_to)(&g->adj[src], dst);
  if (!g->directed && src != dst) DM_LOCAL(erase_to)(&g->adj[dst], src);
  --g->edges;
  *removed = 1;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(edge_weight)(const DM_WG* g, size_t src, size_t dst, DM_T* weight) {
  DATAMUNGE_TRY(gr_check(src, g->size, WG));
  const size_t i = DM_LOCAL(find)(&g->adj[src], dst);
  if (i == SIZE_MAX) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "WeightedGraph::edge_weight: no such edge");
  *weight = g->adj[src].weights[i];
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(neighbors)(const DM_WG* g, size_t v, const size_t** ids, const DM_T** weights, size_t* count) {
  DATAMUNGE_TRY(gr_check(v, g->size, WG));
  *ids = g->adj[v].ids;
  *weights = g->adj[v].weights;
  *count = g->adj[v].size;
  return DATAMUNGE_OK;
}

/* --- Dijkstra: binary min-heap of (distance, vertex), ties by vertex_less. */

typedef struct DM_LOCAL(entry) {
  DM_T dist;
  size_t v;
} DM_LOCAL(entry);

/* *result = a before b, i.e. (b.dist, b.v) > (a.dist, a.v) as pairs. */
static datamunge_status DM_LOCAL(before)(DM_LOCAL(entry) a, DM_LOCAL(entry) b, datamunge_dstruct_VertexLess less,
                                         void* context, int* result) {
  if (a.dist < b.dist) {
    *result = 1;
    return DATAMUNGE_OK;
  }
  if (b.dist < a.dist) {
    *result = 0;
    return DATAMUNGE_OK;
  }
  if (less) return less(a.v, b.v, result, context);
  *result = a.v < b.v;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(dijkstra)(const DM_WG* g, size_t source, datamunge_dstruct_VertexLess vertex_less, void* context,
                                 DM_T* distance, size_t* predecessor, unsigned char* reached) {
  DATAMUNGE_TRY(gr_check(source, g->size, WG));
  for (size_t v = 0; v < g->size; ++v)
    for (size_t k = 0; k < g->adj[v].size; ++k)
      if (g->adj[v].weights[k] < (DM_T)0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "WeightedGraph::dijkstra: negative edge weight (use bellman_ford instead)");
  const size_t n = g->size;
  for (size_t v = 0; v < n; ++v) {
    distance[v] = (DM_T)0;
    predecessor[v] = SIZE_MAX;
    reached[v] = 0;
  }
  unsigned char* finalized = (unsigned char*)datamunge_calloc(n + 1, 1);
  size_t cap = 16, size = 0;
  DM_LOCAL(entry)* heap = (DM_LOCAL(entry)*)datamunge_alloc(cap * sizeof *heap);
  datamunge_status status = (finalized && heap) ? DATAMUNGE_OK : gr_no_memory();
  if (status == DATAMUNGE_OK) {
    reached[source] = 1;
    heap[size].dist = (DM_T)0;
    heap[size++].v = source;
  }
  while (status == DATAMUNGE_OK && size) {
    const DM_LOCAL(entry) top = heap[0];
    /* pop: move last to the root and sift down */
    heap[0] = heap[--size];
    for (size_t i = 0;;) {
      size_t best = i;
      const size_t l = 2 * i + 1, r = l + 1;
      int b = 0;
      if (l < size) {
        if ((status = DM_LOCAL(before)(heap[l], heap[best], vertex_less, context, &b)) != DATAMUNGE_OK) break;
        if (b) best = l;
      }
      if (r < size) {
        if ((status = DM_LOCAL(before)(heap[r], heap[best], vertex_less, context, &b)) != DATAMUNGE_OK) break;
        if (b) best = r;
      }
      if (best == i) break;
      const DM_LOCAL(entry) t = heap[i];
      heap[i] = heap[best];
      heap[best] = t;
      i = best;
    }
    if (status != DATAMUNGE_OK) break;
    if (finalized[top.v]) continue;
    finalized[top.v] = 1;
    const DM_LOCAL(list)* l = &g->adj[top.v];
    for (size_t k = 0; k < l->size && status == DATAMUNGE_OK; ++k) {
      const size_t nb = l->ids[k];
      const DM_T candidate = (DM_T)(top.dist + l->weights[k]);
      if (reached[nb] && !(candidate < distance[nb])) continue;
      distance[nb] = candidate;
      predecessor[nb] = top.v;
      reached[nb] = 1;
      if (size == cap) {
        DM_LOCAL(entry)* grown = (DM_LOCAL(entry)*)datamunge_realloc(heap, 2 * cap * sizeof *heap);
        if (!grown) {
          status = gr_no_memory();
          break;
        }
        heap = grown;
        cap *= 2;
      }
      size_t i = size++;
      heap[i].dist = candidate;
      heap[i].v = nb;
      while (i > 0) {
        const size_t parent = (i - 1) / 2;
        int b = 0;
        if ((status = DM_LOCAL(before)(heap[i], heap[parent], vertex_less, context, &b)) != DATAMUNGE_OK || !b) break;
        const DM_LOCAL(entry) t = heap[i];
        heap[i] = heap[parent];
        heap[parent] = t;
        i = parent;
      }
    }
  }
  datamunge_free(heap);
  datamunge_free(finalized);
  return status;
}

/* --- Bellman-Ford */

static int DM_LOCAL(relax_once)(const DM_WG* g, DM_T* distance, size_t* predecessor, unsigned char* reached) {
  int changed = 0;
  for (size_t src = 0; src < g->size; ++src) {
    if (!reached[src]) continue;
    const DM_LOCAL(list)* l = &g->adj[src];
    for (size_t k = 0; k < l->size; ++k) {
      const size_t dst = l->ids[k];
      const DM_T candidate = (DM_T)(distance[src] + l->weights[k]);
      if (!reached[dst] || candidate < distance[dst]) {
        distance[dst] = candidate;
        predecessor[dst] = src;
        reached[dst] = 1;
        changed = 1;
      }
    }
  }
  return changed;
}

datamunge_status DM_FN(bellman_ford)(const DM_WG* g, size_t source, DM_T* distance, size_t* predecessor,
                                     unsigned char* reached, int* negative_cycle) {
  DATAMUNGE_TRY(gr_check(source, g->size, WG));
  for (size_t v = 0; v < g->size; ++v) {
    distance[v] = (DM_T)0;
    predecessor[v] = SIZE_MAX;
    reached[v] = 0;
  }
  reached[source] = 1;
  for (size_t i = 0; i + 1 < g->size; ++i)
    if (!DM_LOCAL(relax_once)(g, distance, predecessor, reached)) break;
  *negative_cycle = DM_LOCAL(relax_once)(g, distance, predecessor, reached);
  return DATAMUNGE_OK;
}

/* --- Floyd-Warshall */

datamunge_status DM_FN(floyd_warshall)(const DM_WG* g, DM_T* distance, unsigned char* reachable) {
  const size_t n = g->size;
  for (size_t i = 0; i < n * n; ++i) {
    distance[i] = (DM_T)0;
    reachable[i] = 0;
  }
  for (size_t v = 0; v < n; ++v) reachable[v * n + v] = 1;
  for (size_t src = 0; src < n; ++src)
    for (size_t k = 0; k < g->adj[src].size; ++k) {
      const size_t at = src * n + g->adj[src].ids[k];
      const DM_T w = g->adj[src].weights[k];
      if (!reachable[at] || w < distance[at]) {
        distance[at] = w;
        reachable[at] = 1;
      }
    }
  for (size_t k = 0; k < n; ++k)
    for (size_t i = 0; i < n; ++i) {
      if (!reachable[i * n + k]) continue;
      const DM_T ik = distance[i * n + k];
      for (size_t j = 0; j < n; ++j) {
        if (!reachable[k * n + j]) continue;
        const DM_T candidate = (DM_T)(ik + distance[k * n + j]);
        if (!reachable[i * n + j] || candidate < distance[i * n + j]) {
          distance[i * n + j] = candidate;
          reachable[i * n + j] = 1;
        }
      }
    }
  return DATAMUNGE_OK;
}

/* --- Kruskal */

typedef struct DM_LOCAL(edge) {
  size_t a, b;
  DM_T weight;
} DM_LOCAL(edge);

/* Stable merge sort by weight. */
static void DM_LOCAL(sort_edges)(DM_LOCAL(edge) * e, DM_LOCAL(edge) * tmp, size_t n) {
  if (n < 2) return;
  const size_t half = n / 2;
  DM_LOCAL(sort_edges)(e, tmp, half);
  DM_LOCAL(sort_edges)(e + half, tmp, n - half);
  size_t i = 0, j = half, k = 0;
  while (i < half && j < n) tmp[k++] = (e[j].weight < e[i].weight) ? e[j++] : e[i++];
  while (i < half) tmp[k++] = e[i++];
  while (j < n) tmp[k++] = e[j++];
  memcpy(e, tmp, n * sizeof *e);
}

datamunge_status DM_FN(minimum_spanning_tree)(const DM_WG* g, DM_WG** out) {
  *out = NULL;
  if (g->directed)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "WeightedGraph::minimum_spanning_tree: only defined for undirected graphs");
  const size_t n = g->size;
  size_t m = 0;
  for (size_t v = 0; v < n; ++v) m += g->adj[v].size;
  DM_LOCAL(edge)* edges = (DM_LOCAL(edge)*)datamunge_alloc((2 * m + 1) * sizeof *edges);
  size_t* parent = (size_t*)datamunge_alloc((n + 1) * sizeof *parent);
  datamunge_status status = (edges && parent) ? DM_FN(create)(0, out) : gr_no_memory();
  size_t count = 0;
  for (size_t src = 0; status == DATAMUNGE_OK && src < n; ++src)
    for (size_t k = 0; k < g->adj[src].size; ++k)
      if (src <= g->adj[src].ids[k]) {
        edges[count].a = src;
        edges[count].b = g->adj[src].ids[k];
        edges[count++].weight = g->adj[src].weights[k];
      }
  if (status == DATAMUNGE_OK) DM_LOCAL(sort_edges)(edges, edges + count, count);
  for (size_t v = 0; status == DATAMUNGE_OK && v < n; ++v) {
    size_t id = 0;
    parent[v] = v;
    status = DM_FN(add_vertex)(*out, &id);
  }
  for (size_t e = 0; status == DATAMUNGE_OK && e < count; ++e) {
    size_t ra = edges[e].a, rb = edges[e].b;
    while (parent[ra] != ra) ra = parent[ra];
    while (parent[rb] != rb) rb = parent[rb];
    if (ra == rb) continue;
    parent[ra] = rb;
    int added = 0;
    status = DM_FN(add_edge)(*out, edges[e].a, edges[e].b, edges[e].weight, &added);
  }
  datamunge_free(edges);
  datamunge_free(parent);
  if (status != DATAMUNGE_OK) {
    DM_FN(free)(*out);
    *out = NULL;
  }
  return status;
}

/* --- components and cycles */

datamunge_status DM_FN(connected_components)(const DM_WG* g, size_t* order, size_t* offsets, size_t* count) {
  if (g->directed)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "WeightedGraph::connected_components: only defined for undirected graphs; "
                           "use strongly_connected_components() for a directed graph");
  const size_t n = g->size;
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  size_t* stack = (size_t*)datamunge_alloc((n + 1) * sizeof *stack);
  if (!visited || !stack) {
    datamunge_free(visited);
    datamunge_free(stack);
    return gr_no_memory();
  }
  size_t components = 0, filled = 0;
  offsets[0] = 0;
  for (size_t start = 0; start < n; ++start) {
    if (visited[start]) continue;
    size_t top = 0;
    stack[top++] = start;
    visited[start] = 1;
    while (top) {
      const size_t current = stack[--top];
      order[filled++] = current;
      for (size_t k = 0; k < g->adj[current].size; ++k) {
        const size_t nb = g->adj[current].ids[k];
        if (!visited[nb]) {
          visited[nb] = 1;
          stack[top++] = nb;
        }
      }
    }
    offsets[++components] = filled;
  }
  *count = components;
  datamunge_free(visited);
  datamunge_free(stack);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(strongly_connected_components)(const DM_WG* g, size_t* order, size_t* offsets, size_t* count) {
  if (!g->directed)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR,
                           "WeightedGraph::strongly_connected_components: only defined for directed graphs; "
                           "use connected_components() for an undirected graph");
  const size_t n = g->size;
  size_t* index = (size_t*)datamunge_alloc((n + 1) * sizeof *index);
  size_t* low = (size_t*)datamunge_alloc((n + 1) * sizeof *low);
  unsigned char* has_index = (unsigned char*)datamunge_calloc(n + 1, 1);
  unsigned char* on_stack = (unsigned char*)datamunge_calloc(n + 1, 1);
  size_t* stack = (size_t*)datamunge_alloc((n + 1) * sizeof *stack);
  size_t* frame_v = (size_t*)datamunge_alloc((n + 1) * sizeof *frame_v);
  size_t* frame_i = (size_t*)datamunge_alloc((n + 1) * sizeof *frame_i);
  datamunge_status status = DATAMUNGE_OK;
  if (!index || !low || !has_index || !on_stack || !stack || !frame_v || !frame_i) status = gr_no_memory();
  size_t next_index = 0, top = 0, components = 0, filled = 0;
  offsets[0] = 0;
  for (size_t root = 0; status == DATAMUNGE_OK && root < n; ++root) {
    if (has_index[root]) continue;
    size_t frames = 0;
    frame_v[frames] = root;
    frame_i[frames++] = 0;
    index[root] = low[root] = next_index++;
    has_index[root] = 1;
    stack[top++] = root;
    on_stack[root] = 1;
    while (frames) {
      const size_t v = frame_v[frames - 1];
      if (frame_i[frames - 1] < g->adj[v].size) {
        const size_t nb = g->adj[v].ids[frame_i[frames - 1]++];
        if (!has_index[nb]) {
          index[nb] = low[nb] = next_index++;
          has_index[nb] = 1;
          stack[top++] = nb;
          on_stack[nb] = 1;
          frame_v[frames] = nb;
          frame_i[frames++] = 0;
        } else if (on_stack[nb] && index[nb] < low[v]) {
          low[v] = index[nb];
        }
        continue;
      }
      if (low[v] == index[v]) {
        size_t w;
        do {
          w = stack[--top];
          on_stack[w] = 0;
          order[filled++] = w;
        } while (w != v);
        offsets[++components] = filled;
      }
      --frames;
      if (frames) {
        const size_t parent = frame_v[frames - 1];
        if (low[v] < low[parent]) low[parent] = low[v];
      }
    }
  }
  *count = components;
  datamunge_free(index);
  datamunge_free(low);
  datamunge_free(has_index);
  datamunge_free(on_stack);
  datamunge_free(stack);
  datamunge_free(frame_v);
  datamunge_free(frame_i);
  return status;
}

datamunge_status DM_FN(has_cycle)(const DM_WG* g, int* result) {
  *result = 0;
  const size_t n = g->size;
  for (size_t v = 0; v < n; ++v)
    if (DM_FN(has_edge)(g, v, v)) {
      *result = 1;
      return DATAMUNGE_OK;
    }
  if (g->directed) {
    unsigned char* color = (unsigned char*)datamunge_calloc(n + 1, 1);
    size_t* frame_v = (size_t*)datamunge_alloc((n + 1) * sizeof *frame_v);
    size_t* frame_i = (size_t*)datamunge_alloc((n + 1) * sizeof *frame_i);
    if (!color || !frame_v || !frame_i) {
      datamunge_free(color);
      datamunge_free(frame_v);
      datamunge_free(frame_i);
      return gr_no_memory();
    }
    for (size_t start = 0; start < n && !*result; ++start) {
      if (color[start]) continue;
      size_t frames = 0;
      frame_v[frames] = start;
      frame_i[frames++] = 0;
      color[start] = 1;
      while (frames && !*result) {
        const size_t v = frame_v[frames - 1];
        if (frame_i[frames - 1] < g->adj[v].size) {
          const size_t nb = g->adj[v].ids[frame_i[frames - 1]++];
          if (color[nb] == 0) {
            color[nb] = 1;
            frame_v[frames] = nb;
            frame_i[frames++] = 0;
          } else if (color[nb] == 1) {
            *result = 1;
          }
        } else {
          color[v] = 2;
          --frames;
        }
      }
    }
    datamunge_free(color);
    datamunge_free(frame_v);
    datamunge_free(frame_i);
    return DATAMUNGE_OK;
  }
  /* undirected: the shared mark-at-push search over an id-only view of the adjacency */
  gr_lists ids = {NULL, 0, 0};
  datamunge_status status = DATAMUNGE_OK;
  if (n) {
    ids.lists = (gr_list*)datamunge_calloc(n, sizeof *ids.lists);
    if (!ids.lists) return gr_no_memory();
    ids.size = ids.cap = n;
    for (size_t v = 0; v < n; ++v) {
      ids.lists[v].ids = g->adj[v].ids; /* borrowed */
      ids.lists[v].size = g->adj[v].size;
    }
  }
  unsigned char* visited = (unsigned char*)datamunge_calloc(n + 1, 1);
  gr_list stack = {NULL, 0, 0};
  if (!visited) status = gr_no_memory();
  for (size_t start = 0; status == DATAMUNGE_OK && start < n && !*result; ++start) {
    if (visited[start]) continue;
    *result = gr_undirected_cycle_from(&ids, start, visited, &stack, &status);
  }
  datamunge_free(stack.ids);
  datamunge_free(visited);
  datamunge_free(ids.lists);
  return status;
}

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_WG
#undef DM_FN
#undef DM_LOCAL
#undef WG
#undef DM_T
#undef DM_S
