/** @file breadth_first_search.c
 *  @brief FIFO shortest-hop traversal with optional queue/discovery recording (see
 *         breadth_first_search.h).
 */
#include <datamunge/algorithms/breadth_first_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

void datamunge_algorithms_BreadthFirstTrace_free(datamunge_algorithms_BreadthFirstTrace* t) {
  if (!t) return;
  datamunge_algorithms_UnweightedSearchResult_free(&t->result);
  datamunge_free(t->distance);
  datamunge_free(t->predecessor);
  datamunge_free(t->steps);
  datamunge_free(t->discovered_values);
  datamunge_free(t->queue_values);
  datamunge_free(t->layer_counts);
  memset(t, 0, sizeof *t);
}

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "breadth_first_search: out of memory");
}

/* Ordered adjacency in CSR form: the list of u is to[off[u] .. off[u + 1]). */
typedef struct adjacency {
  size_t* off;
  size_t* to;
} adjacency;

static datamunge_status validate(size_t n, const size_t* edges, size_t m, size_t start, size_t goal, bool complete) {
  if (start >= n || (!complete && goal >= n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "breadth_first_search: terminal out of range");
  for (size_t e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "breadth_first_search: endpoint out of range");
  return DATAMUNGE_OK;
}

static datamunge_status build(adjacency* g, size_t n, const size_t* edges, size_t m, bool directed) {
  const size_t per = directed ? 1 : 2;
  if (m > SIZE_MAX / per || n == SIZE_MAX) return no_memory();
  g->off = datamunge_calloc(n + 1, sizeof *g->off);
  g->to = datamunge_calloc(per * m, sizeof *g->to);
  size_t* fill = datamunge_calloc(n, sizeof *fill);
  if (!g->off || !g->to || !fill) {
    datamunge_free(fill);
    return no_memory();
  }
  for (size_t e = 0; e < m; ++e) {
    ++g->off[edges[2 * e] + 1];
    if (!directed) ++g->off[edges[2 * e + 1] + 1];
  }
  for (size_t v = 0; v < n; ++v) g->off[v + 1] += g->off[v];
  for (size_t e = 0; e < m; ++e) {
    const size_t u = edges[2 * e], v = edges[2 * e + 1];
    g->to[g->off[u] + fill[u]++] = v;
    if (!directed) g->to[g->off[v] + fill[v]++] = u;
  }
  datamunge_free(fill);
  return DATAMUNGE_OK;
}

/* Appends count values to a growable pool. */
static datamunge_status pool_append(size_t** data, size_t* size, size_t* capacity, const size_t* values, size_t count) {
  if (count > SIZE_MAX - *size) return no_memory();
  const size_t need = *size + count;
  if (need > *capacity) {
    size_t cap = *capacity ? *capacity : 16;
    while (cap < need) cap = cap > SIZE_MAX / 2 ? need : 2 * cap;
    if (cap > SIZE_MAX / sizeof **data) return no_memory();
    size_t* grown = datamunge_realloc(*data, cap * sizeof **data);
    if (!grown) return no_memory();
    *data = grown;
    *capacity = cap;
  }
  if (count) memcpy(*data + *size, values, count * sizeof **data);
  *size = need;
  return DATAMUNGE_OK;
}

/* The canonical queue loop. record: keep steps/layers; complete: no goal stop. */
static datamunge_status run(size_t n, const size_t* edges, size_t m, size_t start, size_t goal, bool directed,
                            bool capture_queue, bool record, bool complete,
                            datamunge_algorithms_BreadthFirstTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate(n, edges, m, start, goal, complete));
  adjacency g = {NULL, NULL};
  datamunge_status st = build(&g, n, edges, m, directed);
  size_t* queue = NULL;
  size_t queue_capacity = 0;
  if (st != DATAMUNGE_OK) goto done;
  out->vertex_count = n;
  out->directed = directed;
  out->queues_recorded = record && capture_queue;
  out->goal_requested = !complete;
  out->adjacency_entries = m * (directed ? 1 : 2);
  out->distance = datamunge_calloc(n, sizeof *out->distance);
  out->predecessor = datamunge_calloc(n, sizeof *out->predecessor);
  out->result.order = datamunge_calloc(n, sizeof *out->result.order);
  queue = datamunge_calloc(n, sizeof *queue);
  if (record) {
    out->steps = datamunge_calloc(n, sizeof *out->steps);
    out->discovered_values = datamunge_calloc(n, sizeof *out->discovered_values);
    out->layer_counts = datamunge_calloc(n, sizeof *out->layer_counts);
  }
  if (!out->distance || !out->predecessor || !out->result.order || !queue ||
      (record && (!out->steps || !out->discovered_values || !out->layer_counts))) {
    st = no_memory();
    goto done;
  }
  for (size_t v = 0; v < n; ++v) out->distance[v] = out->predecessor[v] = n;
  size_t tail = 0, head = 0;
  queue[tail++] = start;
  out->distance[start] = 0;
  out->vertices_enqueued = 1;
  out->max_queue_size = 1;
  if (record) out->layer_counts[out->layer_count++] = 1;
  while (head < tail) {
    const size_t vertex = queue[head];
    datamunge_algorithms_BreadthFirstStep step;
    memset(&step, 0, sizeof step);
    if (record) {
      step.vertex = vertex;
      step.depth = out->distance[vertex];
      step.queue_size_before = tail - head;
      step.discovered_offset = out->discovered_values_size;
      if (capture_queue) {
        step.queue_offset = out->queue_values_size;
        st = pool_append(&out->queue_values, &out->queue_values_size, &queue_capacity, queue + head, tail - head);
        if (st != DATAMUNGE_OK) goto done;
      }
    }
    ++head;
    out->result.order[out->result.order_size++] = vertex;
    if (!complete && vertex == goal) {
      out->result.found = true;
      if (record) {
        step.reached_goal = true;
        step.queue_size_after = tail - head;
        out->steps[out->step_count++] = step;
      }
      break;
    }
    for (size_t k = g.off[vertex]; k < g.off[vertex + 1]; ++k) {
      const size_t next = g.to[k];
      ++out->edges_examined;
      if (record) ++step.edges_examined;
      if (out->distance[next] != n) continue;
      out->distance[next] = out->distance[vertex] + 1;
      out->predecessor[next] = vertex;
      queue[tail++] = next;
      ++out->vertices_enqueued;
      if (out->max_queue_size < tail - head) out->max_queue_size = tail - head;
      if (record) {
        out->discovered_values[out->discovered_values_size++] = next;
        ++step.discovered_size;
        const size_t depth = out->distance[next];
        if (out->layer_count <= depth) out->layer_count = depth + 1; /* depth <= n - 1: zeroed slots */
        ++out->layer_counts[depth];
      }
    }
    if (record) {
      step.queue_size_after = tail - head;
      out->steps[out->step_count++] = step;
    }
  }
  if (out->result.found) {
    size_t length = 0;
    for (size_t vertex = goal;; vertex = out->predecessor[vertex]) {
      ++length;
      if (vertex == start) break;
    }
    out->result.path = datamunge_alloc(length * sizeof *out->result.path);
    if (!out->result.path) {
      st = no_memory();
      goto done;
    }
    out->result.path_size = length;
    size_t i = length;
    for (size_t vertex = goal;; vertex = out->predecessor[vertex]) {
      out->result.path[--i] = vertex;
      if (vertex == start) break;
    }
  }
done:
  datamunge_free(g.off);
  datamunge_free(g.to);
  datamunge_free(queue);
  if (st != DATAMUNGE_OK) datamunge_algorithms_BreadthFirstTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_breadth_first_search(size_t n, const size_t* edges, size_t edge_count,
                                                           size_t start, size_t goal, bool directed,
                                                           datamunge_algorithms_UnweightedSearchResult* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_BreadthFirstTrace t;
  DATAMUNGE_TRY(run(n, edges, edge_count, start, goal, directed, false, false, false, &t));
  *out = t.result;
  memset(&t.result, 0, sizeof t.result);
  datamunge_algorithms_BreadthFirstTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_breadth_first_search_trace(size_t n, const size_t* edges, size_t edge_count,
                                                                 size_t start, size_t goal, bool directed,
                                                                 bool capture_queue,
                                                                 datamunge_algorithms_BreadthFirstTrace* out) {
  return run(n, edges, edge_count, start, goal, directed, capture_queue, true, false, out);
}

datamunge_status datamunge_algorithms_breadth_first_traversal(size_t n, const size_t* edges, size_t edge_count,
                                                              size_t start, bool directed, bool capture_queue,
                                                              datamunge_algorithms_BreadthFirstTrace* out) {
  return run(n, edges, edge_count, start, n, directed, capture_queue, true, true, out);
}
