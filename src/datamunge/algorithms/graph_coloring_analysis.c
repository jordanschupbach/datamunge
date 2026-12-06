/** @file graph_coloring_analysis.c
 *  @brief Checked graph families, crown witness, and circular graph graphics. */
#include <datamunge/algorithms/graph_coloring_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

typedef datamunge_algorithms_ColoringGraph Graph;

datamunge_status datamunge_algorithms_coloring_family_product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring family size overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_coloring_family_edges(size_t count, size_t cap) {
  if ((cap && count > cap) || count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring family edge limit");
  return DATAMUNGE_OK;
}

/** @brief Allocate only after complete edge admission. */
static datamunge_status graph(size_t n, size_t count, size_t cap, Graph* out) {
  DATAMUNGE_TRY(datamunge_algorithms_coloring_family_edges(count, cap));
  size_t* edges = count ? datamunge_alloc(count * 2 * sizeof *edges) : NULL;
  if (count && !edges)
    return DATAMUNGE_NO_MEMORY;
  *out = (Graph){n, edges, count};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_coloring_cycle(size_t n, size_t max_edges, Graph* out) {
  if (n < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cycle needs at least three vertices");
  DATAMUNGE_TRY(graph(n, n, max_edges, out));
  for (size_t i = 0; i < n; ++i) {
    out->edges[2 * i]     = i;
    out->edges[2 * i + 1] = (i + 1) % n;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_coloring_complete(size_t n, size_t max_edges, Graph* out) {
  size_t count = 0;
  if (n >= 2)
    DATAMUNGE_TRY(datamunge_algorithms_coloring_family_product(
        n % 2 ? n : n / 2, n % 2 ? (n - 1) / 2 : n - 1, &count));
  DATAMUNGE_TRY(graph(n, count, max_edges, out));
  size_t at = 0;
  for (size_t u = 0; u < n; ++u)
    for (size_t v = u + 1; v < n; ++v) {
      out->edges[at++] = u;
      out->edges[at++] = v;
    }
  return DATAMUNGE_OK;
}

/** @brief Validate the complete crown vertex count before computing edges or colours. */
static datamunge_status crown_size(size_t k, size_t* n) {
  if (k < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "crown needs at least two pairs");
  return datamunge_algorithms_coloring_family_product(2, k, n);
}

datamunge_status
datamunge_algorithms_coloring_crown(size_t k, bool paired, size_t max_edges, Graph* out) {
  size_t n = 0, count = 0;
  DATAMUNGE_TRY(crown_size(k, &n));
  DATAMUNGE_TRY(datamunge_algorithms_coloring_family_product(k, k - 1, &count));
  DATAMUNGE_TRY(graph(n, count, max_edges, out));
  size_t at = 0;
  for (size_t i = 0; i < k; ++i)
    for (size_t j = 0; j < k; ++j)
      if (i != j) {
        out->edges[at++] = paired ? 2 * i : i;
        out->edges[at++] = paired ? 2 * j + 1 : k + j;
      }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ColoringGraph_free(Graph* graph) {
  if (graph) {
    datamunge_free(graph->edges);
    *graph = (Graph){0};
  }
}

datamunge_status
datamunge_algorithms_coloring_crown_witness(size_t k, bool paired, size_t** labels, size_t* count) {
  size_t n = 0;
  DATAMUNGE_TRY(crown_size(k, &n));
  if (n > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring crown label capacity");
  size_t* values = datamunge_alloc(n * sizeof *values);
  if (!values)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < k; ++i) {
    values[paired ? 2 * i : i]         = 0;
    values[paired ? 2 * i + 1 : k + i] = 1;
  }
  *labels = values;
  *count  = n;
  return DATAMUNGE_OK;
}

/** @brief Render the text-only explicit empty-graph figure. */
static datamunge_status draw_empty(datamunge_plot_Diagram* diagram, datamunge_text title) {
  datamunge_text_buffer label = {0};
  datamunge_text_append(&label, title);
  datamunge_text_append(&label, datamunge_text_of("\nEmpty graph: zero vertices"));
  datamunge_status status;
  if (label.failed)
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "coloring diagram label");
  else
    status = datamunge_plot_Diagram_text(
        diagram,
        (datamunge_plot_DiagramPoint){0, 0},
        datamunge_text_n(label.data, label.size),
        24,
        (datamunge_plot_RGB){15, 23, 42, 1});
  datamunge_text_buffer_free(&label);
  return status;
}

enum { ID_SIZE = sizeof(size_t) * CHAR_BIT + 1 };

/** @brief Draw circular vertices followed by all non-loop supplied edge records. */
static datamunge_status draw(
    datamunge_plot_Diagram* d,
    size_t                  n,
    const size_t*           edges,
    size_t                  count,
    const size_t*           labels,
    datamunge_text          title) {
  if (!n)
    return draw_empty(d, title);
  static const datamunge_plot_RGB palette[] = {
      {191, 219, 254, 1},
      {254, 202, 202, 1},
      {187, 247, 208, 1},
      {254, 240, 138, 1},
      {233, 213, 255, 1},
      {254, 215, 170, 1}};
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.circle                          = true;
  style.width = style.height = 1.15;
  style.font_size            = 20;
  const double radius = fmax(3, .42 * (double)n), pi = 0x1.921fb54442d18p+1;
  char         ids[32][ID_SIZE];
  for (size_t v = 0; v < n; ++v) {
    char label[2 * ID_SIZE + 3];
    if (datamunge_text_snprintf(ids[v], sizeof ids[v], "%zu", v) < 0 ||
        datamunge_text_snprintf(label, sizeof label, "v%zu\nc%zu", v, labels[v]) < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "coloring diagram label");
    const double angle = pi / 2 - 2 * pi * (double)v / (double)n;
    style.fill         = palette[labels[v] % (sizeof palette / sizeof *palette)];
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        d,
        datamunge_text_of(ids[v]),
        (datamunge_plot_DiagramPoint){radius * cos(angle), radius * sin(angle)},
        datamunge_text_of(label),
        &style));
  }
  for (size_t i = 0; i < count; ++i) {
    const size_t u = edges[2 * i], v = edges[2 * i + 1];
    if (u != v)
      DATAMUNGE_TRY(datamunge_plot_Diagram_link(
          d, datamunge_text_of(ids[u]), datamunge_text_of(ids[v]), datamunge_text_n("", 0), NULL));
  }
  return datamunge_plot_Diagram_text(
      d,
      (datamunge_plot_DiagramPoint){0, radius + 1.3},
      title,
      25,
      (datamunge_plot_RGB){15, 23, 42, 1});
}

datamunge_status datamunge_algorithms_coloring_diagram(
    size_t                   n,
    const size_t*            edges,
    size_t                   edge_count,
    const size_t*            labels,
    size_t                   label_count,
    datamunge_text           title,
    datamunge_plot_Diagram** out) {
  if (n > 32 || label_count != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diagram needs at most 32 matching labels");
  if (edge_count > (size_t)PTRDIFF_MAX / (2 * sizeof(size_t)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "coloring family edge limit");
  for (size_t i = 0; i < edge_count; ++i)
    if (edges[2 * i] >= n || edges[2 * i + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diagram endpoint out of range");
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(80, 1050, &diagram));
  const datamunge_status status = draw(diagram, n, edges, edge_count, labels, title);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
