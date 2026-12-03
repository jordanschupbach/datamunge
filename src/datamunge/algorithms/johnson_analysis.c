/** @file johnson_analysis.c
 *  @brief Johnson study fixtures and reweight diagram (see johnson_analysis.h). */
#include <datamunge/algorithms/johnson_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

static const datamunge_algorithms_WeightedEdge kDemo[3] = {{0, 1, 1.}, {1, 2, -2.}, {0, 2, 4.}};

const datamunge_algorithms_WeightedEdge* datamunge_algorithms_johnson_demo_edges(size_t* count) {
  *count = 3;
  return kDemo;
}

datamunge_status datamunge_algorithms_johnson_path_edges(size_t n, bool reversed, size_t max_edges,
                                                        datamunge_algorithms_WeightedEdge** edges, size_t* count) {
  *edges = NULL;
  *count = 0;
  const size_t m = n ? n - 1 : 0;
  /* std::vector<std::tuple<size_t, size_t, double>>::max_size() */
  if ((max_edges && m > max_edges) || m > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t) + sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Johnson complete path edge ceiling");
  if (!m) return DATAMUNGE_OK;
  datamunge_algorithms_WeightedEdge* e =
      (datamunge_algorithms_WeightedEdge*)datamunge_alloc(m * sizeof(datamunge_algorithms_WeightedEdge));
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "Johnson path edges");
  for (size_t i = 0; i < m; ++i) {
    const size_t k = reversed ? m - 1 - i : i;
    e[k].u = i;
    e[k].v = i + 1;
    e[k].weight = -1.;
  }
  *edges = e;
  *count = m;
  return DATAMUNGE_OK;
}

/** @brief Adds a node whose label is printf-formatted (numbers in the C locale). */
static datamunge_status jn_node(datamunge_plot_Diagram* d, const char* id, double x,
                                const datamunge_plot_DiagramNodeStyle* style, const char* format, ...) {
  datamunge_text_buffer b = {0};
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (b.failed) {
    datamunge_text_buffer_free(&b);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Johnson diagram label");
  }
  const datamunge_plot_DiagramPoint at = {x, 0.};
  const datamunge_status s =
      datamunge_plot_Diagram_node(d, datamunge_text_of(id), at, (datamunge_text){b.data, b.size}, style);
  datamunge_text_buffer_free(&b);
  return s;
}

/** @brief Draws the four nodes and three arrows. */
static datamunge_status jn_draw(datamunge_plot_Diagram* d, size_t u, size_t v, double w, long double hu,
                                long double hv, long double after) {
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width = 4.2;
  DATAMUNGE_TRY(jn_node(d, "edge", 0, &style, "Edge %zu -> %zu\nw = %.6g", u, v, w));
  DATAMUNGE_TRY(jn_node(d, "origin", 6, &style, "Origin potential\nh[%zu] = %.6Lg", u, hu));
  DATAMUNGE_TRY(jn_node(d, "target", 12, &style, "Target potential\nh[%zu] = %.6Lg", v, hv));
  DATAMUNGE_TRY(jn_node(d, "reduced", 18, &style, "Recorded w'\n%.6Lg", after));
  const datamunge_text none = {"", 0};
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(d, datamunge_text_of("edge"), datamunge_text_of("origin"), none, NULL));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(d, datamunge_text_of("origin"), datamunge_text_of("target"), none, NULL));
  return datamunge_plot_Diagram_edge(d, datamunge_text_of("target"), datamunge_text_of("reduced"), none, NULL);
}

datamunge_status datamunge_algorithms_johnson_reweight_diagram(
    size_t vertex_count, const datamunge_algorithms_WeightedEdge* edges, size_t edge_count,
    const long double* potentials, size_t potential_count, const datamunge_algorithms_JohnsonEvent* events,
    size_t event_count, size_t edge, datamunge_plot_Diagram** out) {
  *out = NULL;
  if (edge >= edge_count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Johnson diagram edge");
  const size_t u = edges[edge].u, v = edges[edge].v;
  const double w = edges[edge].weight;
  const datamunge_algorithms_JohnsonEvent* it = NULL;
  for (size_t i = 0; i < event_count; ++i)
    if (events[i].action == DATAMUNGE_ALGORITHMS_JOHNSON_REWEIGHT && events[i].edge == edge) {
      it = &events[i];
      break;
    }
  if (u >= vertex_count || v >= vertex_count || potential_count != vertex_count || !it || it->u != u ||
      it->v != v || !isfinite(w) || !isfinite(potentials[u]) || !isfinite(potentials[v]) || !isfinite(it->after))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Johnson diagram actual shape");
  datamunge_plot_Diagram* d = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &d));
  const datamunge_status s = jn_draw(d, u, v, w, potentials[u], potentials[v], it->after);
  if (s != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(d);
    return s;
  }
  *out = d;
  return DATAMUNGE_OK;
}
