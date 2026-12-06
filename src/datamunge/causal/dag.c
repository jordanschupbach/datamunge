/** @file dag.c
 *  @brief Sparse native DAGs and deterministic graphical identification. */
#include "dag_impl.h"

#include <datamunge/base/alloc.h>
#include <stdlib.h>
#include <string.h>

/** @brief Compressed adjacency lists in ascending neighbor order. */
typedef struct Adjacency {
  size_t* offsets; /**< Start of each vertex's list, plus a terminal offset. */
  size_t* nodes;   /**< Concatenated vertices. */
} Adjacency;

/** @brief Immutable storage for both directions of the graph and its traversal order. */
struct datamunge_causal_DAG {
  size_t size;         /**< Vertex count. */
  Adjacency parents;   /**< Incoming arrows. */
  Adjacency children;  /**< Outgoing arrows. */
  size_t* order;       /**< Lowest-available-index topological traversal. */
};

/** @brief Records an allocation failure shared by graph operations. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "DAG: out of memory");
}

/** @brief Returns one borrowed neighbor list of a valid vertex. */
static datamunge_cvec_sz neighbors(const Adjacency* adj, size_t v) {
  const size_t start = adj->offsets[v];
  return datamunge_cvec_sz_of(adj->nodes + start, adj->offsets[v + 1] - start);
}

/** @brief Inserts a ready vertex into the min-heap. */
static void ready_push(size_t* heap, size_t* size, size_t v) {
  size_t i = (*size)++;
  while (i && heap[(i - 1) / 2] > v) {
    heap[i] = heap[(i - 1) / 2];
    i = (i - 1) / 2;
  }
  heap[i] = v;
}

/** @brief Removes the smallest ready vertex from the nonempty heap. */
static size_t ready_pop(size_t* heap, size_t* size) {
  const size_t v = heap[0], last = heap[--*size];
  size_t i = 0;
  while (i < *size / 2) {
    size_t child = 2 * i + 1;
    if (child + 1 < *size && heap[child + 1] < heap[child]) ++child;
    if (heap[child] >= last) break;
    heap[i] = heap[child];
    i = child;
  }
  heap[i] = last;
  return v;
}

/** @brief Builds the incoming and outgoing lists, then computes the topological order. */
static datamunge_status build_graph(datamunge_causal_DAG* graph, const datamunge_causal_DagEdge* edges, size_t n_edges,
                                    size_t* counts, size_t* heap) {
  const size_t n = graph->size;
  for (size_t i = 0; i < n_edges; ++i) {
    const size_t from = edges[i].from, to = edges[i].to;
    if (from >= n || to >= n || from == to) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: invalid edge");
    ++graph->parents.offsets[to + 1];
    ++graph->children.offsets[from + 1];
  }
  /* Separate prefix sums avoid an MSVC 19.51 optimizer crash on the fused loop. */
  for (size_t v = 0; v < n; ++v)
    graph->parents.offsets[v + 1] += graph->parents.offsets[v];
  for (size_t v = 0; v < n; ++v)
    graph->children.offsets[v + 1] += graph->children.offsets[v];
  for (size_t v = 0; v < n; ++v) counts[v] = graph->parents.offsets[v];
  for (size_t i = 0; i < n_edges; ++i) graph->parents.nodes[counts[edges[i].to]++] = edges[i].from;

  for (size_t v = 0; v < n; ++v) counts[v] = graph->children.offsets[v];
  for (size_t v = 0; v < n; ++v) {
    const size_t start = graph->parents.offsets[v];
    const size_t len = graph->parents.offsets[v + 1] - start;
    size_t* parents = graph->parents.nodes + start;
    if (len > 1) qsort(parents, len, sizeof(*parents), dag_compare_nodes);
    for (size_t j = 0; j < len; ++j) {
      if (j && parents[j - 1] == parents[j]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: duplicate edge");
      graph->children.nodes[counts[parents[j]]++] = v;
    }
  }

  size_t ready = 0, next = 0;
  for (size_t v = 0; v < n; ++v) {
    counts[v] = graph->parents.offsets[v + 1] - graph->parents.offsets[v];
    if (counts[v] == 0) ready_push(heap, &ready, v);
  }
  while (ready) {
    const size_t v = ready_pop(heap, &ready);
    graph->order[next++] = v;
    const datamunge_cvec_sz children = neighbors(&graph->children, v);
    for (size_t i = 0; i < children.size; ++i)
      if (--counts[children.data[i]] == 0) ready_push(heap, &ready, children.data[i]);
  }
  if (next != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: directed cycle");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_DAG_create(size_t nodes, const datamunge_causal_DagEdge* edges, size_t n_edges,
                                            datamunge_causal_DAG** out) {
  if (!nodes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: need at least one node");
  if (!out || (n_edges && !edges)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: missing input or output");
  if (nodes >= SIZE_MAX / sizeof(size_t) || n_edges > SIZE_MAX / sizeof(*edges))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG: graph is too large");

  datamunge_causal_DAG* graph = datamunge_calloc(1, sizeof(*graph));
  if (!graph) return no_memory();
  graph->size = nodes;
  graph->parents.offsets = datamunge_calloc(nodes + 1, sizeof(size_t));
  graph->children.offsets = datamunge_calloc(nodes + 1, sizeof(size_t));
  graph->parents.nodes = datamunge_calloc(n_edges ? n_edges : 1, sizeof(size_t));
  graph->children.nodes = datamunge_calloc(n_edges ? n_edges : 1, sizeof(size_t));
  graph->order = datamunge_calloc(nodes, sizeof(size_t));
  size_t* scratch = datamunge_calloc(nodes, 2 * sizeof(size_t));
  datamunge_status status = (graph->parents.offsets && graph->children.offsets && graph->parents.nodes &&
                             graph->children.nodes && graph->order && scratch)
      ? build_graph(graph, edges, n_edges, scratch, scratch + nodes)
      : no_memory();
  datamunge_free(scratch);
  if (status != DATAMUNGE_OK) {
    datamunge_causal_DAG_free(graph);
    return status;
  }
  *out = graph;
  return DATAMUNGE_OK;
}

void datamunge_causal_DAG_free(datamunge_causal_DAG* graph) {
  if (!graph) return;
  datamunge_free(graph->parents.offsets);
  datamunge_free(graph->parents.nodes);
  datamunge_free(graph->children.offsets);
  datamunge_free(graph->children.nodes);
  datamunge_free(graph->order);
  datamunge_free(graph);
}

size_t datamunge_causal_DAG_size(const datamunge_causal_DAG* graph) {
  return graph ? graph->size : 0;
}

datamunge_cvec_sz datamunge_causal_DAG_parents(const datamunge_causal_DAG* graph, size_t node) {
  return node < datamunge_causal_DAG_size(graph) ? neighbors(&graph->parents, node) : datamunge_cvec_sz_of(NULL, 0);
}

datamunge_cvec_sz datamunge_causal_DAG_order(const datamunge_causal_DAG* graph) {
  return graph ? datamunge_cvec_sz_of(graph->order, graph->size) : datamunge_cvec_sz_of(NULL, 0);
}

/** @brief Per-query masks and worklist, reusable across candidate adjustment sets. */
typedef struct Separation {
  unsigned char* given;      /**< Conditioning membership. Owns the allocation for all five masks. */
  unsigned char* needed;     /**< Vertices in the ancestral graph. */
  unsigned char* seen;       /**< Vertices admitted to the worklist. */
  unsigned char* expanded;   /**< Vertices whose parent clique has already been traversed. */
  unsigned char* downstream; /**< Strict descendants of the exposure. */
  size_t* pending;           /**< Worklist of unconditioned vertices. */
  size_t count;              /**< Number of waiting entries. */
} Separation;

/** @brief Allocates all masks and one worklist with capacity for the graph. */
static datamunge_status separation_create(size_t n, Separation* w) {
  w->given = datamunge_calloc(n, 5);
  w->pending = datamunge_calloc(n, sizeof(size_t));
  if (!w->given || !w->pending) {
    datamunge_free(w->given);
    datamunge_free(w->pending);
    return no_memory();
  }
  w->needed = w->given + n;
  w->seen = w->needed + n;
  w->expanded = w->seen + n;
  w->downstream = w->expanded + n;
  return DATAMUNGE_OK;
}

/** @brief Releases per-query work arrays. */
static void separation_free(Separation* w) {
  datamunge_free(w->given);
  datamunge_free(w->pending);
}

/** @brief Validates endpoints and the output pointer for a separation or adjustment query. */
static datamunge_status separation_endpoints(const datamunge_causal_DAG* graph, size_t x, size_t y, const void* out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (!out || x >= n || y >= n || x == y)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: invalid distinct endpoints");
  return DATAMUNGE_OK;
}

/** @brief Validates and marks the supplied conditioning vertices, excluding endpoints. */
static datamunge_status mark_given(size_t n, size_t x, size_t y, const size_t* given, size_t n_given,
                                   unsigned char* mask) {
  if (n_given && !given) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: invalid conditioning set");
  for (size_t i = 0; i < n_given; ++i) {
    const size_t v = given[i];
    if (v >= n || v == x || v == y || mask[v]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: invalid conditioning set");
    mask[v] = 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Marks every strict descendant of the exposure in one topological pass. */
static void mark_descendants(const datamunge_causal_DAG* graph, size_t root, unsigned char* downstream) {
  for (size_t i = 0; i < graph->size; ++i) {
    const size_t v = graph->order[i];
    const datamunge_cvec_sz parents = neighbors(&graph->parents, v);
    for (size_t j = 0; j < parents.size; ++j) {
      const size_t p = parents.data[j];
      if (p == root || downstream[p]) {
        downstream[v] = 1;
        break;
      }
    }
  }
}

/** @brief Queues an unconditioned vertex once. */
static void visit(Separation* w, size_t v) {
  if (!w->given[v] && !w->seen[v]) {
    w->seen[v] = 1;
    w->pending[w->count++] = v;
  }
}

/** @brief Traverses all eligible parents of a vertex once without materializing the clique. */
static void visit_parents(const datamunge_causal_DAG* graph, Separation* w, size_t v, size_t drop_outgoing) {
  if (w->expanded[v]) return;
  w->expanded[v] = 1;
  const datamunge_cvec_sz parents = neighbors(&graph->parents, v);
  for (size_t i = 0; i < parents.size; ++i)
    if (parents.data[i] != drop_outgoing) visit(w, parents.data[i]);
}

/** @brief Tests disconnection in the moralized ancestral graph after deleting conditioned vertices. */
static bool separated(const datamunge_causal_DAG* graph, size_t x, size_t y, size_t drop_outgoing, Separation* w) {
  const size_t n = graph->size;
  memcpy(w->needed, w->given, n);
  memset(w->seen, 0, n);
  memset(w->expanded, 0, n);
  w->needed[x] = w->needed[y] = 1;
  for (size_t j = n; j > 0; --j) {
    const size_t v = graph->order[j - 1];
    if (!w->needed[v]) continue;
    const datamunge_cvec_sz parents = neighbors(&graph->parents, v);
    for (size_t i = 0; i < parents.size; ++i)
      if (parents.data[i] != drop_outgoing) w->needed[parents.data[i]] = 1;
  }

  w->count = 0;
  visit(w, x);
  while (w->count) {
    const size_t v = w->pending[--w->count];
    if (v == y) return false;
    visit_parents(graph, w, v, drop_outgoing);
    if (v == drop_outgoing) continue;
    const datamunge_cvec_sz children = neighbors(&graph->children, v);
    for (size_t i = 0; i < children.size; ++i) {
      const size_t child = children.data[i];
      if (!w->needed[child]) continue;
      visit(w, child);
      visit_parents(graph, w, child, drop_outgoing);
    }
  }
  return true;
}

/** @brief Runs a validated separation or back-door test with a single workspace. */
static datamunge_status test_separation(const datamunge_causal_DAG* graph, size_t x, size_t y, const size_t* given,
                                         size_t n_given, bool backdoor, bool* out) {
  DATAMUNGE_TRY(separation_endpoints(graph, x, y, out));
  Separation w;
  DATAMUNGE_TRY(separation_create(graph->size, &w));
  datamunge_status status = mark_given(graph->size, x, y, given, n_given, w.given);
  if (status == DATAMUNGE_OK) {
    bool admitted = true;
    if (backdoor) {
      mark_descendants(graph, x, w.downstream);
      for (size_t i = 0; i < n_given && admitted; ++i) admitted = !w.downstream[given[i]];
    }
    *out = admitted && separated(graph, x, y, backdoor ? x : SIZE_MAX, &w);
  }
  separation_free(&w);
  return status;
}

datamunge_status datamunge_causal_DAG_d_separated(const datamunge_causal_DAG* graph, size_t x, size_t y,
    const size_t* given, size_t n_given, bool* out) {
  return test_separation(graph, x, y, given, n_given, false, out);
}

datamunge_status datamunge_causal_DAG_is_backdoor_adjustment(const datamunge_causal_DAG* graph, size_t exposure,
    size_t outcome, const size_t* given, size_t n_given, bool* out) {
  return test_separation(graph, exposure, outcome, given, n_given, true, out);
}

/** @brief Tests candidate subsets in increasing cardinality within the evaluation budget. */
static datamunge_status search_adjustment(const datamunge_causal_DAG* graph, size_t x, size_t y, size_t max_size,
    size_t budget, Separation* w, size_t* candidates, size_t* index, size_t** out, size_t* n_out, bool* found) {
  mark_descendants(graph, x, w->downstream);
  size_t count = 0;
  for (size_t v = 0; v < graph->size; ++v)
    if (v != x && v != y && !w->downstream[v]) candidates[count++] = v;
  if (max_size > count) max_size = count;
  for (size_t size = 0; size <= max_size; ++size) {
    for (size_t i = 0; i < size; ++i) index[i] = i;
    do {
      if (!budget) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "DAG: adjustment search budget exhausted");
      --budget;
      memset(w->given, 0, graph->size);
      for (size_t i = 0; i < size; ++i) w->given[candidates[index[i]]] = 1;
      if (separated(graph, x, y, x, w)) {
        size_t* result = size ? datamunge_alloc(size * sizeof(size_t)) : NULL;
        if (size && !result) return no_memory();
        for (size_t i = 0; i < size; ++i) result[i] = candidates[index[i]];
        *out = result;
        *n_out = size;
        *found = true;
        return DATAMUNGE_OK;
      }
    } while (dag_next_subset(index, size, count));
  }
  *out = NULL;
  *n_out = 0;
  *found = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_DAG_backdoor_adjustment(const datamunge_causal_DAG* graph, size_t exposure,
    size_t outcome, size_t max_size, size_t max_sets, size_t** out, size_t* n_out, bool* found) {
  DATAMUNGE_TRY(separation_endpoints(graph, exposure, outcome, out));
  if (!max_sets) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: adjustment search budget is zero");
  if (!n_out || !found) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG: missing output");
  Separation w;
  DATAMUNGE_TRY(separation_create(graph->size, &w));
  size_t* scratch = datamunge_calloc(graph->size, 2 * sizeof(size_t));
  const datamunge_status status = scratch
      ? search_adjustment(graph, exposure, outcome, max_size, max_sets, &w, scratch, scratch + graph->size, out, n_out, found)
      : no_memory();
  datamunge_free(scratch);
  separation_free(&w);
  return status;
}

/** @brief Identifies a directed arrow via the child's sorted parent list. */
static bool is_parent(const datamunge_causal_DAG* graph, size_t from, size_t to) {
  return dag_parent_slot(neighbors(&graph->parents, to), from) != SIZE_MAX;
}

/** @brief Grows the result and records one path with its classification. */
static datamunge_status append_path(const datamunge_causal_DAG* graph, const size_t* nodes, size_t n,
    const unsigned char* conditioned, const unsigned char* active, datamunge_causal_DagPaths* result, size_t* capacity) {
  if (result->size == *capacity) {
    const size_t max_capacity = SIZE_MAX / sizeof(datamunge_causal_DagPath);
    if (*capacity == max_capacity) return no_memory();
    const size_t next = *capacity == 0 ? 8 : (*capacity > max_capacity / 2 ? max_capacity : 2 * *capacity);
    datamunge_causal_DagPath* grown = datamunge_realloc(result->paths, next * sizeof(*grown));
    if (!grown) return no_memory();
    result->paths = grown;
    *capacity = next;
  }
  size_t* copy = datamunge_alloc(n * sizeof(size_t));
  if (!copy) return no_memory();
  memcpy(copy, nodes, n * sizeof(size_t));
  datamunge_causal_DagPath path = {copy, n, true, is_parent(graph, nodes[1], nodes[0]), true};
  for (size_t k = 1; k < n; ++k) path.causal = path.causal && is_parent(graph, nodes[k - 1], nodes[k]);
  for (size_t k = 1; k + 1 < n; ++k) {
    const size_t v = nodes[k];
    const bool collider = is_parent(graph, nodes[k - 1], v) && is_parent(graph, nodes[k + 1], v);
    if (collider ? !active[v] : conditioned[v]) {
      path.open = false;
      break;
    }
  }
  result->paths[result->size++] = path;
  return DATAMUNGE_OK;
}

/** @brief Enumerates simple paths using an explicit stack and one cursor per depth. */
static datamunge_status enumerate(const datamunge_causal_DAG* graph, size_t from, size_t to, size_t max_paths,
    size_t* route, size_t* next, unsigned char* on_path, const unsigned char* conditioned,
    const unsigned char* active, datamunge_causal_DagPaths* result) {
  size_t depth = 1, capacity = 0;
  route[0] = from;
  on_path[from] = 1;
  while (depth && result->size < max_paths) {
    const size_t u = route[depth - 1];
    const datamunge_cvec_sz parents = neighbors(&graph->parents, u);
    const datamunge_cvec_sz children = neighbors(&graph->children, u);
    const size_t i = next[depth - 1]++;
    if (i >= parents.size + children.size) {
      on_path[u] = 0;
      --depth;
      continue;
    }
    const size_t v = i < parents.size ? parents.data[i] : children.data[i - parents.size];
    if (on_path[v]) continue;
    route[depth] = v;
    if (v == to) {
      DATAMUNGE_TRY(append_path(graph, route, depth + 1, conditioned, active, result, &capacity));
    } else {
      on_path[v] = 1;
      next[depth++] = 0;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_dag_paths(const datamunge_causal_DAG* graph, size_t from, size_t to,
    const size_t* given, size_t n_given, size_t max_paths, datamunge_causal_DagPaths* out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (from >= n || to >= n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "dag_paths: node index out of range");
  if (from == to) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dag_paths: endpoints must differ");
  if (!out || (n_given && !given)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dag_paths: missing input or output");
  for (size_t i = 0; i < n_given; ++i)
    if (given[i] >= n) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "dag_paths: conditioning node out of range");

  datamunge_causal_DagPaths result = {0};
  if (max_paths) {
    unsigned char* masks = datamunge_calloc(n, 3);
    size_t* work = datamunge_calloc(n, 2 * sizeof(size_t));
    if (!masks || !work) {
      datamunge_free(work);
      datamunge_free(masks);
      return no_memory();
    }
    unsigned char* active = masks + n;
    for (size_t i = 0; i < n_given; ++i) masks[given[i]] = active[given[i]] = 1;
    for (size_t i = n; i > 0; --i) {
      const size_t v = graph->order[i - 1];
      if (!active[v]) continue;
      const datamunge_cvec_sz parents = neighbors(&graph->parents, v);
      for (size_t j = 0; j < parents.size; ++j) active[parents.data[j]] = 1;
    }
    const datamunge_status status = enumerate(graph, from, to, max_paths, work, work + n, active + n, masks, active, &result);
    datamunge_free(work);
    datamunge_free(masks);
    if (status != DATAMUNGE_OK) {
      datamunge_causal_DagPaths_free(&result);
      return status;
    }
  }
  *out = result;
  return DATAMUNGE_OK;
}

void datamunge_causal_DagPaths_free(datamunge_causal_DagPaths* paths) {
  if (!paths) return;
  for (size_t i = 0; i < paths->size; ++i) datamunge_free(paths->paths[i].nodes);
  datamunge_free(paths->paths);
  *paths = (datamunge_causal_DagPaths){0};
}

/** @brief Adds numbered nodes and draws their directed edges in parent order. */
static datamunge_status draw_dag(const datamunge_causal_DAG* graph, const datamunge_plot_DiagramPoint* positions,
                                 const datamunge_text* labels, datamunge_plot_Diagram* diagram) {
  char from[DAG_NODE_ID_SIZE], to[DAG_NODE_ID_SIZE];
  for (size_t i = 0; i < graph->size; ++i) {
    const datamunge_text name = dag_node_id(to, i);
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, name, positions[i], labels ? labels[i] : name, NULL));
  }
  for (size_t i = 0; i < graph->size; ++i) {
    const datamunge_text name = dag_node_id(to, i);
    const datamunge_cvec_sz parents = neighbors(&graph->parents, i);
    for (size_t p = 0; p < parents.size; ++p)
      DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, dag_node_id(from, parents.data[p]), name, datamunge_text_of(NULL), NULL));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_DAG_diagram(const datamunge_causal_DAG* graph,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* labels, size_t n_labels,
    datamunge_plot_Diagram** out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (!n || !out || !positions || n_positions != n || (n_labels && (!labels || n_labels != n)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DAG diagram: node count mismatch");
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_dag(graph, positions, n_labels ? labels : NULL, diagram);
  if (status != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(diagram);
    return status;
  }
  *out = diagram;
  return DATAMUNGE_OK;
}
