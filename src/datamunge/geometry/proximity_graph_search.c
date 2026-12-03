/** @file proximity_graph_search.c
 *  @brief Best-first search on proximity graphs (the NSW/HNSW search loop). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/proximity_graph_search.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief A (distance, vertex) pair ordered lexicographically. */
typedef struct item {
  double d;
  size_t v;
} item;

/** @brief Lexicographic a < b (distance, then vertex) under three-way comparison: a NaN distance
 *         is unordered, so such a pair is neither less nor greater than any other. */
static int item_less(item a, item b) {
  if (a.d < b.d) return 1;
  if (a.d == b.d) return a.v < b.v;
  return 0;
}

/** @brief A binary heap whose top is the greatest element under before() (max-heap when
 *         min_top is 0, min-heap when 1). */
typedef struct heap {
  item* data;
  size_t size;
  int min_top;
} heap;

/** @brief Whether a sits below b in the heap order (b is closer to the top). */
static int heap_before(const heap* h, item a, item b) { return h->min_top ? item_less(b, a) : item_less(a, b); }

/** @brief Moves @p x up from slot @p hole while its parent sits below it. */
static void heap_sift_up(heap* h, size_t hole, item x) {
  while (hole > 0) {
    const size_t parent = (hole - 1) / 2;
    if (!heap_before(h, h->data[parent], x)) break;
    h->data[hole] = h->data[parent];
    hole = parent;
  }
  h->data[hole] = x;
}

static void heap_push(heap* h, item x) {
  const size_t hole = h->size++;
  heap_sift_up(h, hole, x);
}

/** @brief Removes the top: the hole walks down to a leaf along the higher child (the right one
 *         unless it sits below the left), then the former last element is sifted up into it
 *         (Floyd's bottom-up deletion, which fixes the order among equivalent elements). */
static void heap_pop(heap* h) {
  const size_t len = --h->size; /* elements left in data[0, len) after the removal */
  const item value = h->data[len];
  if (len == 0) return;
  size_t hole = 0, child = 0;
  while (child < (len - 1) / 2) {
    child = 2 * (child + 1);
    if (heap_before(h, h->data[child], h->data[child - 1])) --child;
    h->data[hole] = h->data[child];
    hole = child;
  }
  if ((len & 1) == 0 && child == (len - 2) / 2) {
    child = 2 * (child + 1);
    h->data[hole] = h->data[child - 1];
    hole = child - 1;
  }
  heap_sift_up(h, hole, value);
}

typedef struct search {
  const double* const* points;
  const size_t* point_sizes;
  const double* query;
  size_t dimension;
  int evaluations;
} search;

static datamunge_status distance(search* s, size_t i, double* out) {
  if (s->point_sizes[i] != s->dimension)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proximity_graph_search: the query has the wrong dimension");
  double sum = 0.0;
  const double* p = s->points[i];
  for (size_t a = 0; a < s->dimension; ++a) sum += (p[a] - s->query[a]) * (p[a] - s->query[a]);
  ++s->evaluations;
  *out = sqrt(sum);
  return DATAMUNGE_OK;
}

void datamunge_geometry_GraphSearchResult_free(datamunge_geometry_GraphSearchResult* result) {
  if (!result) return;
  datamunge_free(result->indices);
  datamunge_free(result->distances);
  memset(result, 0, sizeof *result);
}

datamunge_status datamunge_geometry_proximity_graph_search(
    const double* const* points, const size_t* point_sizes, size_t point_count, const size_t* const* adjacency,
    const size_t* adjacency_sizes, size_t adjacency_count, const double* query, size_t dimension, size_t entry, int k,
    int ef, datamunge_geometry_GraphSearchResult* out) {
  memset(out, 0, sizeof *out);
  if (point_count != adjacency_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proximity_graph_search: one neighbour list per point");
  if (entry >= point_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proximity_graph_search: entry out of range");
  if (k < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proximity_graph_search: k must be at least 1");
  ef = ef < k ? k : ef;
  search s = {points, point_sizes, query, dimension, 0};
  datamunge_status status = DATAMUNGE_OK;
  /* Every vertex enters each heap at most once; results holds at most ef + 1 items. */
  const size_t cap = point_count + 1;
  if (cap > SIZE_MAX / (2 * sizeof(item))) return datamunge_error(DATAMUNGE_NO_MEMORY, "proximity_graph_search: out of memory");
  heap candidates = {(item*)datamunge_alloc(cap * sizeof(item)), 0, 1};
  heap results = {(item*)datamunge_alloc(cap * sizeof(item)), 0, 0};
  char* visited = (char*)datamunge_alloc(point_count);
  int* indices = NULL;
  double* distances = NULL;
  if (!candidates.data || !results.data || !visited) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "proximity_graph_search: out of memory");
    goto done;
  }
  memset(visited, 0, point_count);
  double d0 = 0;
  if ((status = distance(&s, entry, &d0)) != DATAMUNGE_OK) goto done;
  visited[entry] = 1;
  heap_push(&candidates, (item){d0, entry});
  heap_push(&results, (item){d0, entry});
  int expansions = 0;
  while (candidates.size > 0) {
    const item top = candidates.data[0];
    if (top.d > results.data[0].d) break; /* nothing unexpanded can improve the result list */
    heap_pop(&candidates);
    ++expansions;
    const size_t* neighbours = adjacency[top.v];
    for (size_t j = 0; j < adjacency_sizes[top.v]; ++j) {
      const size_t v = neighbours[j];
      if (v >= point_count) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "proximity_graph_search: neighbour index out of range");
        goto done;
      }
      if (visited[v]) continue;
      visited[v] = 1;
      double dv = 0;
      if ((status = distance(&s, v, &dv)) != DATAMUNGE_OK) goto done;
      if ((int)results.size < ef || dv < results.data[0].d) {
        heap_push(&candidates, (item){dv, v});
        heap_push(&results, (item){dv, v});
        if ((int)results.size > ef) heap_pop(&results);
      }
    }
  }
  const size_t found = results.size;
  const size_t kk = (size_t)k < found ? (size_t)k : found;
  indices = (int*)datamunge_alloc((kk ? kk : 1) * sizeof(int));
  distances = (double*)datamunge_alloc((kk ? kk : 1) * sizeof(double));
  if (!indices || !distances) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "proximity_graph_search: out of memory");
    goto done;
  }
  /* Popping yields farthest first; position found - 1 - p is the p-th nearest. */
  for (size_t p = 0; p < found; ++p) {
    const size_t rank = found - 1 - p;
    if (rank < kk) {
      indices[rank] = (int)results.data[0].v;
      distances[rank] = results.data[0].d;
    }
    heap_pop(&results);
  }
  out->indices = indices;
  out->distances = distances;
  out->count = kk;
  out->evaluations = s.evaluations;
  out->expansions = expansions;
  indices = NULL;
  distances = NULL;
done:
  datamunge_free(candidates.data);
  datamunge_free(results.data);
  datamunge_free(visited);
  datamunge_free(indices);
  datamunge_free(distances);
  return status;
}
