/** @file graph_predictions.c
 *  @brief Native graph edge strokes and prediction labels.
 */
#include <datamunge/plot/graph_predictions.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Local alias for graph coordinates. */
typedef datamunge_plot_DiagramPoint Point;

/** @brief Colors assigned to predicted classes in index order. */
static const datamunge_plot_RGB classes[] = {{37, 99, 235, 1}, {234, 88, 12, 1}, {22, 163, 74, 1}, {147, 51, 234, 1},
                                            {219, 39, 119, 1}, {13, 148, 136, 1}};

/** @brief Default node and edge-label ink. */
static const datamunge_plot_RGB ink = {30, 41, 59, 1};

/** @brief Builds the undirected force layout used when the caller omits positions. */
static datamunge_status graph_layout(const datamunge_plot_GraphEdge* edges, size_t n_edges,
    size_t n, uint32_t seed, Point* positions) {
  if (n > SIZE_MAX / sizeof(double) / n || n > SIZE_MAX / sizeof(datamunge_cvec_f64))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_graph_predictions: too many nodes");
  double* data = datamunge_alloc(n * n * sizeof(*data));
  datamunge_cvec_f64* rows = datamunge_alloc(n * sizeof(*rows));
  datamunge_status status;
  if (!data || !rows) status = datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate graph adjacency");
  else {
    memset(data, 0, n * n * sizeof(*data));
    for (size_t i = 0; i < n; ++i) rows[i] = datamunge_cvec_f64_of(data + i * n, n);
    for (size_t i = 0; i < n_edges; ++i) {
      const datamunge_plot_GraphEdge e = edges[i];
      if (e.from == e.to) continue;
      double w = data[e.from * n + e.to];
      if (w < e.weight) w = e.weight;
      if (w < 1e-6) w = 1e-6;
      data[e.from * n + e.to] = data[e.to * n + e.from] = w;
    }
    status = datamunge_plot_network_layout(rows, n, DATAMUNGE_PLOT_NETWORK_FORCE, seed, 300, positions);
  }
  datamunge_free(data);
  datamunge_free(rows);
  return status;
}

/** @brief Renders one self-loop and its weight label. */
static datamunge_status self_loop(datamunge_plot_PlotBuilder* p, Point at, double radius,
    datamunge_plot_RGB color, double width, datamunge_text label) {
  double x[41], y[41];
  for (size_t k = 0; k < 41; ++k) {
    const double t = 0x1.921fb54442d18p+2 * (double)k / 40;
    x[k] = at.x + .6 * radius * cos(t);
    y[k] = at.y + 1.55 * radius + .6 * radius * sin(t);
  }
  DATAMUNGE_TRY(datamunge_plot_line(p, x, 41, y, 41, (datamunge_text){0}, color, width));
  return datamunge_plot_text(p, at.x + 1.45 * radius, at.y + 1.9 * radius, label, ink, 11, .5);
}

/** @brief Endpoints of a directed edge eligible to offset its reverse. */
typedef struct EdgePair {
  size_t from; /**< Sender. */
  size_t to;   /**< Receiver. */
} EdgePair;

/** @brief Orders edge endpoints lexicographically for sorting and reverse lookup. */
static int compare_pairs(const void* first, const void* second) {
  const EdgePair* a = first;
  const EdgePair* b = second;
  if (a->from != b->from) return a->from < b->from ? -1 : 1;
  return (a->to > b->to) - (a->to < b->to);
}

/** @brief Draws a weight-scaled arrow or self-loop and labels it. */
static datamunge_status graph_edge(datamunge_plot_PlotBuilder* p, const Point* pos, double span, double maximum,
    datamunge_plot_GraphEdge e, const EdgePair* pairs, size_t count, double max_edge_width) {
  const double radius = .07 * span;
  const double width = maximum > 0 ? .6 + (max_edge_width - .6) * e.weight / maximum : .6;
  const datamunge_plot_RGB color = {71, 85, 105, .35 + .55 * (maximum > 0 ? e.weight / maximum : 0)};
  const Point a = pos[e.from], b = pos[e.to];
  char number[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(e.weight, 2, number, sizeof(number));
  const datamunge_text label = datamunge_text_of(number);
  if (e.from == e.to) return self_loop(p, a, radius, color, width, label);
  const double dx = b.x - a.x, dy = b.y - a.y, len = hypot(dx, dy);
  if (len <= 2.2 * radius) return DATAMUNGE_OK;
  const double ux = dx / len, uy = dy / len;
  const EdgePair reverse = {e.to, e.from};
  const double off = count && bsearch(&reverse, pairs, count, sizeof(*pairs), compare_pairs) ? .28 * radius : 0;
  const double px = -uy * off, py = ux * off;
  const double sx = a.x + ux * 1.15 * radius + px, sy = a.y + uy * 1.15 * radius + py;
  const double ex = b.x - ux * 1.25 * radius + px, ey = b.y - uy * 1.25 * radius + py;
  const double ax = ex - sx, ay = ey - sy, head = 1.6 * radius / len;
  DATAMUNGE_TRY(datamunge_plot_arrows(p, &sx, 1, &sy, 1, &ax, 1, &ay, 1, head < .3 ? head : .3, color, width));
  const double lx = sx + .4 * ax - uy * .07 * span, ly = sy + .4 * ay + ux * .07 * span;
  return datamunge_plot_text(p, lx, ly, label, ink, 11, .5);
}

/** @brief Draws eligible edges in input order with reciprocal lookup in a sorted endpoint list. */
static datamunge_status draw_edges(datamunge_plot_PlotBuilder* plot, const Point* positions, double span,
    double largest, const datamunge_plot_GraphEdge* edges, size_t n_edges,
    const datamunge_plot_GraphPredictionOptions* options, size_t* drawn) {
  size_t count = 0;
  for (size_t i = 0; i < n_edges; ++i)
    count += edges[i].from != edges[i].to && edges[i].weight >= options->min_weight;
  if (count > SIZE_MAX / sizeof(EdgePair))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_graph_predictions: too many edges");
  EdgePair* pairs = count ? datamunge_alloc(count * sizeof(*pairs)) : NULL;
  if (count && !pairs) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate graph edges");
  if (count) {
    size_t next = 0;
    for (size_t i = 0; i < n_edges; ++i)
      if (edges[i].from != edges[i].to && edges[i].weight >= options->min_weight)
        pairs[next++] = (EdgePair){edges[i].from, edges[i].to};
    qsort(pairs, count, sizeof(*pairs), compare_pairs);
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n_edges && status == DATAMUNGE_OK; ++i) {
    if (edges[i].weight < options->min_weight) continue;
    ++*drawn;
    status = graph_edge(plot, positions, span, largest, edges[i], pairs, count, options->max_edge_width);
  }
  datamunge_free(pairs);
  return status;
}

/** @brief Appends a literal C string to an owned node caption. */
static void append(datamunge_text_buffer* buffer, const char* text) {
  datamunge_text_append(buffer, datamunge_text_of(text));
}

/** @brief Appends a class name while preserving embedded NUL bytes. */
static void append_class(datamunge_text_buffer* buffer, int c, const datamunge_plot_GraphPredictionOptions* options) {
  if (c >= 0 && (size_t)c < options->n_class_names) datamunge_text_append(buffer, options->class_names[c]);
  else datamunge_text_appendf(buffer, "%d", c);
}

/** @brief Writes the probability with the nearest rounding used by the C++ format. */
static void append_probability(datamunge_text_buffer* buffer, double probability) {
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_appendf(buffer, " (%.2f)", probability);
  if (restore) (void)fesetround(rounding);
}

/** @brief Draws a classified node and its caption, with a red ring when wrong. */
static datamunge_status graph_node(datamunge_plot_PlotBuilder* p, Point at, double offset,
    const datamunge_plot_GraphNode* node, const datamunge_plot_GraphPredictionOptions* options) {
  const bool has = node->predicted >= 0, wrong = has && node->truth >= 0 && node->truth != node->predicted;
  if (wrong)
    DATAMUNGE_TRY(datamunge_plot_points(p, &at.x, 1, &at.y, 1, (datamunge_text){0}, (datamunge_plot_RGB){220, 38, 38, 1}, 30));
  const datamunge_plot_RGB fill = has ? classes[(size_t)node->predicted % (sizeof(classes) / sizeof(*classes))] :
      (datamunge_plot_RGB){203, 213, 225, 1};
  DATAMUNGE_TRY(datamunge_plot_points(p, &at.x, 1, &at.y, 1, (datamunge_text){0}, fill, 22));
  if (!has) return datamunge_plot_text(p, at.x, at.y - offset, node->label, ink, 12, .5);
  datamunge_text_buffer caption = {0};
  datamunge_text_append(&caption, node->label);
  append(&caption, ": ");
  append_class(&caption, node->predicted, options);
  if (!isnan(node->probability)) append_probability(&caption, node->probability);
  if (wrong) {
    append(&caption, " (true ");
    append_class(&caption, node->truth, options);
    append(&caption, ")");
  }
  const datamunge_status status = caption.failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate graph label") :
      datamunge_plot_text(p, at.x, at.y - offset, datamunge_text_n(caption.data, caption.size),
          wrong ? (datamunge_plot_RGB){185, 28, 28, 1} : ink, 12, .5);
  datamunge_text_buffer_free(&caption);
  return status;
}

/** @brief Draws edges and nodes in input order and sets the plot limits and summary. */
static datamunge_status draw_predictions(datamunge_plot_PlotBuilder* p, const Point* positions,
    const datamunge_plot_GraphNode* nodes, size_t n, const datamunge_plot_GraphEdge* edges, size_t n_edges,
    double largest, const datamunge_plot_GraphPredictionOptions* options) {
  double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
  for (size_t i = 0; i < n; ++i) {
    if (positions[i].x < x0) x0 = positions[i].x;
    if (x1 < positions[i].x) x1 = positions[i].x;
    if (positions[i].y < y0) y0 = positions[i].y;
    if (y1 < positions[i].y) y1 = positions[i].y;
  }
  double span = x1 - x0;
  if (span < y1 - y0) span = y1 - y0;
  if (span < 1e-9) span = 1e-9;
  size_t drawn = 0, labelled = 0, right = 0;
  DATAMUNGE_TRY(draw_edges(p, positions, span, largest, edges, n_edges, options, &drawn));
  const double radius = .07 * span;
  for (size_t i = 0; i < n; ++i) {
    if (nodes[i].truth >= 0 && nodes[i].predicted >= 0) {
      ++labelled;
      right += nodes[i].truth == nodes[i].predicted;
    }
    DATAMUNGE_TRY(graph_node(p, positions[i], 2.6 * radius, &nodes[i], options));
  }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x0 - .35 * span, x1 + .35 * span));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, y0 - .3 * span, y1 + .35 * span));
  settings->hide_axes = true;
  char threshold[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[sizeof(threshold) + 128];
  datamunge_plot_format_value(options->min_weight, 3, threshold, sizeof(threshold));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%zu of %zu labelled nodes right; %zu edge%s with weight ≥ %s",
      right, labelled, drawn, drawn == 1 ? "" : "s", threshold);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, options->title));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
}

datamunge_status datamunge_plot_graph_predictions(datamunge_plot_PlotBuilder* plot, const datamunge_plot_GraphNode* nodes,
    size_t n, const datamunge_plot_GraphEdge* edges, size_t n_edges, const datamunge_plot_GraphPredictionOptions* options) {
  if (!n || !nodes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: no nodes");
  if (!plot || (n_edges && !edges)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: missing plot or edges");
  const datamunge_plot_GraphPredictionOptions defaults = {NULL, 0, NULL, 0, 0, 7, {0}, 1};
  if (!options) options = &defaults;
  if (options->n_positions && (options->n_positions != n || !options->positions))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: one position per node");
  if (options->n_class_names && !options->class_names)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: missing class names");
  double largest = 0;
  for (size_t i = 0; i < n_edges; ++i) {
    const datamunge_plot_GraphEdge e = edges[i];
    if (e.from >= n || e.to >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: edge to a missing node");
    if (!(e.weight >= 0) || !isfinite(e.weight))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_graph_predictions: weights must be finite and non-negative");
    if (e.weight >= options->min_weight && largest < e.weight) largest = e.weight;
  }
  if (options->n_positions) return draw_predictions(plot, options->positions, nodes, n, edges, n_edges, largest, options);
  if (n > SIZE_MAX / sizeof(Point)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_graph_predictions: too many nodes");
  Point* positions = datamunge_alloc(n * sizeof(*positions));
  if (!positions) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate graph positions");
  datamunge_status status = graph_layout(edges, n_edges, n, options->seed, positions);
  if (status == DATAMUNGE_OK) status = draw_predictions(plot, positions, nodes, n, edges, n_edges, largest, options);
  datamunge_free(positions);
  return status;
}
