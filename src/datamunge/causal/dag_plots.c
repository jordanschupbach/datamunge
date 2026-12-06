/** @file dag_plots.c
 *  @brief Draws native DAG adjustment diagrams and their path summaries. */
#include <datamunge/causal/dag_plots.h>

#include "dag_impl.h"

#include <datamunge/base/alloc.h>
#include <math.h>

/** @brief Edge classes in increasing display priority. */
typedef enum EdgeClass {
  EDGE_UNUSED,      /**< No displayed path contains the arrow. */
  EDGE_BLOCKED,     /**< Only blocked paths contain the arrow. */
  EDGE_OPEN_CAUSAL, /**< At least one open causal path contains the arrow. */
  EDGE_OPEN_BIAS    /**< At least one open non-causal path contains the arrow. */
} EdgeClass;

/** @brief Allocation for edge classes in the order of concatenated incoming lists. */
typedef struct EdgeClasses {
  size_t* offsets;    /**< Start of each vertex's incoming edge list. */
  unsigned char* cls; /**< One prioritized class per edge. */
} EdgeClasses;

/** @brief Marks display classes by scanning the enumerated paths in either direction. */
static datamunge_status classify_edges(const datamunge_causal_DAG* graph, const datamunge_causal_DagPaths* paths,
                                       EdgeClasses* edges) {
  const size_t n = datamunge_causal_DAG_size(graph);
  edges->offsets = datamunge_calloc(n + 1, sizeof(size_t));
  if (!edges->offsets) return datamunge_error(DATAMUNGE_NO_MEMORY, "dag_adjustment_diagram: out of memory");
  for (size_t i = 0; i < n; ++i)
    edges->offsets[i + 1] = edges->offsets[i] + datamunge_causal_DAG_parents(graph, i).size;
  edges->cls = datamunge_calloc(edges->offsets[n] ? edges->offsets[n] : 1, 1);
  if (!edges->cls) return datamunge_error(DATAMUNGE_NO_MEMORY, "dag_adjustment_diagram: out of memory");

  for (size_t i = 0; i < paths->size; ++i) {
    const datamunge_causal_DagPath* path = &paths->paths[i];
    const EdgeClass cls = path->open ? (path->causal ? EDGE_OPEN_CAUSAL : EDGE_OPEN_BIAS) : EDGE_BLOCKED;
    for (size_t k = 1; k < path->size; ++k) {
      size_t from = path->nodes[k - 1], to = path->nodes[k];
      size_t slot = dag_parent_slot(datamunge_causal_DAG_parents(graph, to), from);
      if (slot == SIZE_MAX) {
        const size_t previous = from;
        from = to;
        to = previous;
        slot = dag_parent_slot(datamunge_causal_DAG_parents(graph, to), from);
      }
      /* A path from this graph always traverses a real edge in one direction. */
      unsigned char* current = &edges->cls[edges->offsets[to] + slot];
      if (*current < cls) *current = (unsigned char)cls;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Chooses the color and line style for an edge class. */
static datamunge_plot_DiagramStroke adjustment_stroke(EdgeClass cls) {
  datamunge_plot_DiagramStroke stroke = datamunge_plot_DiagramStroke_default();
  switch (cls) {
    case EDGE_OPEN_BIAS:
      stroke.color = (datamunge_plot_RGB){220, 38, 38, 1};
      stroke.width = 3;
      break;
    case EDGE_OPEN_CAUSAL:
      stroke.color = (datamunge_plot_RGB){37, 99, 235, 1};
      stroke.width = 3;
      break;
    case EDGE_BLOCKED:
      stroke.color = (datamunge_plot_RGB){148, 163, 184, 1};
      stroke.dashed = true;
      break;
    default: stroke.color = (datamunge_plot_RGB){203, 213, 225, 1}; break;
  }
  return stroke;
}

/** @brief Adds graph nodes and arrows with their adjustment colors. */
static datamunge_status draw_adjustment(datamunge_plot_Diagram* diagram, const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, const size_t* adjustment, size_t n_adjustment,
    const datamunge_plot_DiagramPoint* positions, const datamunge_text* labels, const EdgeClasses* edges) {
  const size_t n = datamunge_causal_DAG_size(graph);
  char from[DAG_NODE_ID_SIZE], to[DAG_NODE_ID_SIZE];
  for (size_t v = 0; v < n; ++v) {
    const datamunge_text id = dag_node_id(to, v);
    datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
    if (v == exposure) style.fill = (datamunge_plot_RGB){219, 234, 254, 1};
    else if (v == outcome) style.fill = (datamunge_plot_RGB){220, 252, 231, 1};
    else {
      style.fill = (datamunge_plot_RGB){255, 255, 255, 1};
      for (size_t i = 0; i < n_adjustment; ++i) {
        if (adjustment[i] != v) continue;
        style.fill = (datamunge_plot_RGB){203, 213, 225, 1};
        style.border = (datamunge_plot_RGB){15, 23, 42, 1};
        break;
      }
    }
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, id, positions[v], labels ? labels[v] : id, &style));
  }
  for (size_t v = 0; v < n; ++v) {
    const datamunge_text id = dag_node_id(to, v);
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, v);
    for (size_t i = 0; i < parents.size; ++i) {
      const datamunge_plot_DiagramStroke stroke = adjustment_stroke((EdgeClass)edges->cls[edges->offsets[v] + i]);
      DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, dag_node_id(from, parents.data[i]), id,
          datamunge_text_of(NULL), &stroke));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Appends the adjustment verdict and all displayed paths with directed arrows. */
static void append_summary(datamunge_text_buffer* text, const datamunge_causal_DAG* graph,
    const size_t* adjustment, size_t n_adjustment, const datamunge_text* labels,
    const datamunge_causal_DagPaths* paths, bool valid) {
  char id[DAG_NODE_ID_SIZE];
  datamunge_text_append(text, datamunge_text_of("Adjusting for {"));
  for (size_t i = 0; i < n_adjustment; ++i) {
    if (i) datamunge_text_append(text, datamunge_text_of(", "));
    const size_t v = adjustment[i];
    datamunge_text_append(text, labels ? labels[v] : dag_node_id(id, v));
  }
  datamunge_text_append(text, datamunge_text_of(valid ? "}: valid backdoor adjustment" : "}: not a valid backdoor adjustment"));
  for (size_t i = 0; i < paths->size; ++i) {
    const datamunge_causal_DagPath* path = &paths->paths[i];
    datamunge_text_append(text, datamunge_text_of("\n"));
    for (size_t k = 0; k < path->size; ++k) {
      const size_t v = path->nodes[k];
      if (k) {
        const bool forward = dag_parent_slot(datamunge_causal_DAG_parents(graph, v), path->nodes[k - 1]) != SIZE_MAX;
        datamunge_text_append(text, datamunge_text_of(forward ? " → " : " ← "));
      }
      datamunge_text_append(text, labels ? labels[v] : dag_node_id(id, v));
    }
    datamunge_text_appendf(text, "   %s, %s",
        path->causal ? "causal" : path->backdoor ? "backdoor" : "non-causal", path->open ? "open" : "blocked");
  }
}

/** @brief Places the completed path summary beneath the lowest vertex. */
static datamunge_status add_summary(datamunge_plot_Diagram* diagram, const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, const size_t* adjustment, size_t n_adjustment,
    const datamunge_plot_DiagramPoint* positions, const datamunge_text* labels,
    const datamunge_causal_DagPaths* paths) {
  bool valid = false;
  DATAMUNGE_TRY(datamunge_causal_DAG_is_backdoor_adjustment(graph, exposure, outcome, adjustment, n_adjustment, &valid));
  double bottom = INFINITY, left = INFINITY, right = -INFINITY;
  const size_t n = datamunge_causal_DAG_size(graph);
  for (size_t i = 0; i < n; ++i) {
    if (positions[i].y < bottom) bottom = positions[i].y;
    if (positions[i].x < left) left = positions[i].x;
    if (positions[i].x > right) right = positions[i].x;
  }
  datamunge_text_buffer text = {0};
  append_summary(&text, graph, adjustment, n_adjustment, labels, paths, valid);
  const datamunge_plot_DiagramPoint centre = {0.5 * (left + right), bottom - 1.6 - 0.32 * (double)paths->size};
  const datamunge_status status = text.failed
      ? datamunge_error(DATAMUNGE_NO_MEMORY, "dag_adjustment_diagram: out of memory")
      : datamunge_plot_Diagram_text(diagram, centre, datamunge_text_n(text.data, text.size), 15,
                                  (datamunge_plot_RGB){15, 23, 42, 1});
  datamunge_text_buffer_free(&text);
  return status;
}

datamunge_status datamunge_causal_dag_adjustment_diagram(const datamunge_causal_DAG* graph,
    size_t exposure, size_t outcome, const size_t* adjustment, size_t n_adjustment,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* labels, size_t n_labels,
    datamunge_plot_Diagram** out) {
  const size_t n = datamunge_causal_DAG_size(graph);
  if (n_positions != n || (n && !positions) || (n_labels && (n_labels != n || !labels)) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dag_adjustment_diagram: one position (and label) per node");
  if (!n_labels) labels = NULL;

  datamunge_causal_DagPaths paths = {0};
  DATAMUNGE_TRY(datamunge_causal_dag_paths(graph, exposure, outcome, adjustment, n_adjustment, 1000, &paths));
  EdgeClasses edges = {0};
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status status = classify_edges(graph, &paths, &edges);
  if (status == DATAMUNGE_OK) status = datamunge_plot_Diagram_create(64, 1100, &diagram);
  if (status == DATAMUNGE_OK)
    status = draw_adjustment(diagram, graph, exposure, outcome, adjustment, n_adjustment, positions, labels, &edges);
  if (status == DATAMUNGE_OK)
    status = add_summary(diagram, graph, exposure, outcome, adjustment, n_adjustment, positions, labels, &paths);

  datamunge_free(edges.cls);
  datamunge_free(edges.offsets);
  datamunge_causal_DagPaths_free(&paths);
  if (status != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(diagram);
    return status;
  }
  *out = diagram;
  return DATAMUNGE_OK;
}
