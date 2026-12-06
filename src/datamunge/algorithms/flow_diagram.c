/** @file flow_diagram.c
 *  @brief Native per-edge flow diagrams with clipped lanes, loops and supplied-cut colours. */
#include <datamunge/algorithms/flow_diagram.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_plot_Diagram        Diagram;
typedef datamunge_plot_DiagramPoint   Point;
typedef datamunge_plot_DiagramStroke  Stroke;
typedef datamunge_plot_RGB            Color;
typedef datamunge_algorithms_FlowEdge Edge;

/** @brief Unordered endpoint pair and the original edge index, the final sort key. */
typedef struct {
  size_t lo, hi, id;
} Lane;

/** @brief All borrowed inputs and owned working geometry for one diagram. */
typedef struct {
  size_t             vertices, edge_count, source, sink;
  const Edge*        edges;
  const Point*       points;
  datamunge_cvec_f64 flow;
  unsigned char*     cut;
  double*            radii;
  Lane*              lanes;
} Layout;

/** @brief Allocate bounded geometry storage, allowing an empty input edge set. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flow diagram: storage capacity");
  if (!count)
    return DATAMUNGE_OK;
  *out = datamunge_alloc(count * unit);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Validate input geometry and finite data before constructing diagram layers. */
static datamunge_status validate(const Layout* g, double max_flow, size_t count) {
  if (g->source >= g->vertices || g->sink >= g->vertices || g->source == g->sink ||
      count != g->vertices || g->flow.size != g->edge_count || !isfinite(max_flow))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow diagram: invalid graph/result shape");
  for (size_t i = 0; i < g->edge_count; ++i) {
    const Edge e = g->edges[i];
    if (e.from >= g->vertices || e.to >= g->vertices || !isfinite(e.capacity) || e.capacity < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow diagram: invalid capacity edge");
  }
  for (size_t i = 0; i < g->edge_count; ++i)
    if (!isfinite(datamunge_cvec_f64_get(g->flow, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow diagram: nonfinite edge flow");
  for (size_t v = 0; v < g->vertices; ++v)
    if (!isfinite(g->points[v].x) || !isfinite(g->points[v].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow diagram: nonfinite position");
  return DATAMUNGE_OK;
}

/** @brief Construct cut membership, rejecting repeated or out-of-range IDs. */
static datamunge_status mark_cut(Layout* g, datamunge_cvec_sz cut) {
  if (g->vertices > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "flow diagram: storage capacity");
  g->cut = datamunge_calloc(g->vertices, sizeof *g->cut);
  if (!g->cut)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < cut.size; ++i) {
    const size_t v = datamunge_cvec_sz_get(cut, i);
    if (v >= g->vertices || g->cut[v])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "flow diagram: invalid cut ids");
    g->cut[v] = 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Put endpoint pairs in lexicographic order, retaining original lane order within each. */
static int lane_order(const void* lhs, const void* rhs) {
  const Lane* a = lhs;
  const Lane* b = rhs;
  if (a->lo != b->lo)
    return a->lo < b->lo ? -1 : 1;
  if (a->hi != b->hi)
    return a->hi < b->hi ? -1 : 1;
  return (a->id > b->id) - (a->id < b->id);
}

enum { VERTEX_LABEL_SIZE = sizeof(size_t) * CHAR_BIT + 3 };

/** @brief Format a vertex ID, adding its terminal prefix where applicable. */
static int vertex_label(const Layout* g, size_t v, char text[VERTEX_LABEL_SIZE]) {
  const char* prefix = v == g->source ? "s=" : v == g->sink ? "t=" : "";
  return datamunge_text_snprintf(text, VERTEX_LABEL_SIZE, "%s%zu", prefix, v);
}

/** @brief Size vertex circles from their labels and group parallel input edges. */
static datamunge_status prepare(Layout* g, datamunge_cvec_sz cut) {
  DATAMUNGE_TRY(mark_cut(g, cut));
  void* storage = NULL;
  DATAMUNGE_TRY(array(g->vertices, sizeof *g->radii, &storage));
  g->radii = storage;
  for (size_t v = 0; v < g->vertices; ++v) {
    char      label[VERTEX_LABEL_SIZE];
    const int length = vertex_label(g, v, label);
    if (length < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "flow diagram: vertex label formatting");
    g->radii[v] = fmax(.65, (12. * length + 20) / 128.);
  }
  DATAMUNGE_TRY(array(g->edge_count, sizeof *g->lanes, &storage));
  g->lanes = storage;
  for (size_t i = 0; i < g->edge_count; ++i) {
    const Edge e = g->edges[i];
    g->lanes[i]  = e.from < e.to ? (Lane){e.from, e.to, i} : (Lane){e.to, e.from, i};
  }
  if (g->edge_count > 1)
    qsort(g->lanes, g->edge_count, sizeof *g->lanes, lane_order);
  return DATAMUNGE_OK;
}

/** @brief Draw a self-edge loop above the vertex, with height determined by lane index. */
static datamunge_status draw_loop(
    Diagram*       d,
    Point          p,
    double         radius,
    size_t         lane,
    datamunge_text text,
    const Stroke*  stroke) {
  const double half = radius + .6 + .45 * lane, top = p.y + radius + 1.4 + .8 * lane;
  const double q      = radius / sqrt(2.);
  const Point  line[] = {
      {p.x - q, p.y + q}, {p.x - half, top}, {p.x + half, top}, {p.x + q, p.y + q}};
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, line, 4, stroke));
  return datamunge_plot_Diagram_label(d, (Point){p.x, top + .3}, text, 18, stroke->color);
}

/** @brief Clip an offset polyline at the endpoint circles and label the assigned lane. */
static datamunge_status draw_lane(
    Diagram*       d,
    const Layout*  g,
    Lane           key,
    size_t         lane,
    size_t         lanes,
    datamunge_text text,
    const Stroke*  stroke) {
  const Edge   e = g->edges[key.id];
  const Point  u = g->points[e.from], v = g->points[e.to];
  const double ur = g->radii[e.from], vr = g->radii[e.to];
  const double dx       = g->points[key.hi].x - g->points[key.lo].x,
               dy       = g->points[key.hi].y - g->points[key.lo].y;
  const double distance = hypot(dx, dy), nx = -dy / distance, ny = dx / distance;
  const double offset = (double)lane - .5 * (double)(lanes - 1);
  const Point  mid    = {.5 * u.x + .5 * v.x + offset * nx, .5 * u.y + .5 * v.y + offset * ny};
  const double du = hypot(mid.x - u.x, mid.y - u.y), dv = hypot(mid.x - v.x, mid.y - v.y);
  if (!isfinite(du) || !isfinite(dv) || du <= ur || dv <= vr)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "flow diagram: lane geometry overflow or insufficient clearance");
  const Point  from   = {u.x + ur * (mid.x - u.x) / du, u.y + ur * (mid.y - u.y) / du};
  const Point  to     = {v.x + vr * (mid.x - v.x) / dv, v.y + vr * (mid.y - v.y) / dv};
  const double side   = offset < 0 ? -1 : offset > 0 ? 1 : e.from == key.lo ? 1 : -1;
  const Point  line[] = {from, mid, to}, label = {mid.x + side * .3 * nx, mid.y + side * .3 * ny};
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, line, 3, stroke));
  return datamunge_plot_Diagram_label(d, label, text, 18, stroke->color);
}

/** @brief Draw one entire unordered endpoint group in original lane order. */
static datamunge_status draw_group(Diagram* d, const Layout* g, size_t begin, size_t end) {
  const Lane pair = g->lanes[begin];
  if (pair.lo != pair.hi) {
    const Point  a = g->points[pair.lo], b = g->points[pair.hi];
    const double distance = hypot(b.x - a.x, b.y - a.y);
    if (!isfinite(distance) || distance <= g->radii[pair.lo] + g->radii[pair.hi] + .2)
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "flow diagram: endpoints need finite separation and circle clearance");
  }
  for (size_t i = begin; i < end; ++i) {
    const Lane   key  = g->lanes[i];
    const Edge   e    = g->edges[key.id];
    const double flow = datamunge_cvec_f64_get(g->flow, key.id);
    const Color  color =
        g->cut[e.from] && !g->cut[e.to] ? (Color){220, 38, 38, 1} : (Color){71, 85, 105, 1};
    const Stroke stroke = {color, flow == 0 ? 1.5 : 2.5, true, false};
    char         label[sizeof(size_t) * CHAR_BIT + 64];
    if (datamunge_text_snprintf(label, sizeof label, "e%zu: %.4g/%.4g", key.id, flow, e.capacity) <
        0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "flow diagram: edge label formatting");
    const datamunge_text text = datamunge_text_of(label);
    if (pair.lo == pair.hi)
      DATAMUNGE_TRY(draw_loop(d, g->points[e.from], g->radii[e.from], i - begin, text, &stroke));
    else
      DATAMUNGE_TRY(draw_lane(d, g, key, i - begin, end - begin, text, &stroke));
  }
  return DATAMUNGE_OK;
}

/** @brief Draw edge groups before the coloured vertices and their IDs. */
static datamunge_status draw(Diagram* d, const Layout* g) {
  for (size_t begin = 0; begin < g->edge_count;) {
    const Lane pair = g->lanes[begin];
    size_t     end  = begin + 1;
    while (end < g->edge_count && g->lanes[end].lo == pair.lo && g->lanes[end].hi == pair.hi)
      ++end;
    DATAMUNGE_TRY(draw_group(d, g, begin, end));
    begin = end;
  }
  const Stroke outline = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  const Color  ink     = {15, 23, 42, 1};
  for (size_t v = 0; v < g->vertices; ++v) {
    const Color fill = g->cut[v] ? (Color){187, 247, 208, 1} : (Color){254, 215, 170, 1};
    DATAMUNGE_TRY(
        datamunge_plot_Diagram_ellipse(d, g->points[v], g->radii[v], g->radii[v], fill, &outline));
    char label[VERTEX_LABEL_SIZE];
    if (vertex_label(g, v, label) < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "flow diagram: vertex label formatting");
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, g->points[v], datamunge_text_of(label), 20, ink));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_plot_max_flow(
    size_t             vertices,
    const Edge*        edges,
    size_t             edge_count,
    size_t             source,
    size_t             sink,
    double             max_flow,
    datamunge_cvec_f64 edge_flow,
    datamunge_cvec_sz  cut,
    const Point*       positions,
    size_t             count,
    Diagram**          out) {
  Layout g = {
      .vertices   = vertices,
      .edge_count = edge_count,
      .source     = source,
      .sink       = sink,
      .edges      = edges,
      .points     = positions,
      .flow       = edge_flow};
  DATAMUNGE_TRY(validate(&g, max_flow, count));
  Diagram*         diagram = NULL;
  datamunge_status status  = prepare(&g, cut);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_Diagram_create(64, 1100, &diagram);
  if (status == DATAMUNGE_OK)
    status = draw(diagram, &g);
  datamunge_free(g.lanes);
  datamunge_free(g.radii);
  datamunge_free(g.cut);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
