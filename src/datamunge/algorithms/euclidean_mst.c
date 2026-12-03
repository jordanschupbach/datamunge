/** @file euclidean_mst.c
 *  @brief Checked complete planar pair generation feeding the stable Kruskal kernel.
 */
#include <datamunge/algorithms/euclidean_mst.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Largest element count of a C++ vector of @p size byte elements (libstdc++ max_size). */
#define EMST_MAX_ELEMENTS(size) ((size_t)PTRDIFF_MAX / (size))
/** @brief sizeof the C++ std::tuple<size_t, size_t, double> edge. */
#define EMST_EDGE_SIZE (2 * sizeof(size_t) + sizeof(double))

void datamunge_algorithms_EuclideanMstOutcome_free(datamunge_algorithms_EuclideanMstOutcome* o) {
  if (!o) return;
  datamunge_free(o->result.edges);
  memset(o, 0, sizeof *o);
}

void datamunge_algorithms_EuclideanMstTrace_free(datamunge_algorithms_EuclideanMstTrace* t) {
  if (!t) return;
  datamunge_free(t->points);
  datamunge_algorithms_KruskalTrace_free(&t->kruskal);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_euclidean_mst_pair_count(size_t point_count, size_t* out) {
  if (point_count > EMST_MAX_ELEMENTS(sizeof(datamunge_algorithms_Point2D)) ||
      point_count > EMST_MAX_ELEMENTS(sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclidean MST vertex container geometry exceeded");
  if (point_count < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  size_t a = point_count, b = point_count - 1;
  if (a % 2 == 0)
    a /= 2;
  else
    b /= 2;
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclidean MST pair count overflow");
  const size_t pairs = a * b;
  if (pairs > EMST_MAX_ELEMENTS(EMST_EDGE_SIZE) || pairs > EMST_MAX_ELEMENTS(sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclidean MST edge container geometry exceeded");
  *out = pairs;
  return DATAMUNGE_OK;
}

/** @brief Adds record counts without wrapping.
 *  @param a Existing count.
 *  @param b Additional count.
 *  @param out Receives the total.
 *  @return DATAMUNGE_OK or DATAMUNGE_LENGTH_ERROR. */
static datamunge_status add_counts(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclidean MST capture geometry overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Validates all coordinates.
 *  @param points Points.
 *  @param n Count.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
static datamunge_status validate(const datamunge_algorithms_Point2D* points, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Euclidean MST requires finite coordinates");
  return DATAMUNGE_OK;
}

/** @brief Builds every hypot-weighted pair in lexicographic order.
 *  @param points Validated points.
 *  @param n Count.
 *  @param pairs Pair count.
 *  @param out Receives the library-allocated edges.
 *  @return DATAMUNGE_OK, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY. */
static datamunge_status graph(const datamunge_algorithms_Point2D* points, size_t n, size_t pairs,
                              datamunge_algorithms_WeightedEdge** out) {
  datamunge_algorithms_WeightedEdge* edges =
      (datamunge_algorithms_WeightedEdge*)datamunge_calloc(pairs, sizeof(datamunge_algorithms_WeightedEdge));
  if (!edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "Euclidean MST: out of memory");
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      const double dx = points[i].x - points[j].x, dy = points[i].y - points[j].y;
      if (!isfinite(dx) || !isfinite(dy)) {
        datamunge_free(edges);
        return datamunge_error(DATAMUNGE_OVERFLOW, "Euclidean MST coordinate difference overflow");
      }
      const double distance = hypot(dx, dy);
      if (!isfinite(distance)) {
        datamunge_free(edges);
        return datamunge_error(DATAMUNGE_OVERFLOW, "Euclidean MST distance overflow");
      }
      edges[k].u = i;
      edges[k].v = j;
      edges[k].weight = distance;
      ++k;
    }
  *out = edges;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_euclidean_minimum_spanning_tree_work(const datamunge_algorithms_Point2D* points,
                                                                           size_t n,
                                                                           datamunge_algorithms_EuclideanMstOutcome* out) {
  memset(out, 0, sizeof *out);
  size_t pairs = 0;
  DATAMUNGE_TRY(datamunge_algorithms_euclidean_mst_pair_count(n, &pairs));
  DATAMUNGE_TRY(validate(points, n));
  datamunge_algorithms_WeightedEdge* edges = NULL;
  DATAMUNGE_TRY(graph(points, n, pairs, &edges));
  datamunge_algorithms_KruskalOutcome tree;
  const datamunge_status s = datamunge_algorithms_kruskal_work(n, edges, pairs, &tree);
  datamunge_free(edges);
  if (s != DATAMUNGE_OK) return s;
  out->result = tree.result;
  out->work.distance_evaluations = pairs;
  out->work.kruskal = tree.work;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_euclidean_minimum_spanning_tree_trace(const datamunge_algorithms_Point2D* points,
                                                                            size_t n, size_t max_entries,
                                                                            datamunge_algorithms_EuclideanMstTrace* out) {
  memset(out, 0, sizeof *out);
  size_t pairs = 0, base = 0;
  DATAMUNGE_TRY(datamunge_algorithms_euclidean_mst_pair_count(n, &pairs));
  DATAMUNGE_TRY(validate(points, n));
  DATAMUNGE_TRY(add_counts(n, pairs, &base));
  if (max_entries && base > max_entries)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Euclidean MST initial capture limit exceeded");
  datamunge_algorithms_WeightedEdge* edges = NULL;
  DATAMUNGE_TRY(graph(points, n, pairs, &edges));
  datamunge_algorithms_EuclideanMstTrace t;
  memset(&t, 0, sizeof t);
  t.points = (datamunge_algorithms_Point2D*)datamunge_calloc(n, sizeof(datamunge_algorithms_Point2D));
  if (!t.points) {
    datamunge_free(edges);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Euclidean MST: out of memory");
  }
  if (n) memcpy(t.points, points, n * sizeof *points);
  t.point_count = n;
  t.distance_evaluations = pairs;
  const size_t nested_cap = max_entries ? max_entries - n : 0;
  datamunge_status s = datamunge_algorithms_kruskal_trace(n, edges, pairs, nested_cap, &t.kruskal);
  datamunge_free(edges);
  if (s == DATAMUNGE_OK) s = add_counts(n, t.kruskal.captured_entries, &t.captured_entries);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_EuclideanMstTrace_free(&t);
    return s;
  }
  *out = t;
  return DATAMUNGE_OK;
}
