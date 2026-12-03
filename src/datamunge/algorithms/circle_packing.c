/** @file circle_packing.c
 *  @brief Checked dense pair relaxation, actual raw snapshots and independent disk-contact measurements.
 */
#include <datamunge/algorithms/circle_packing.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef long double cp_real;
typedef datamunge_algorithms_CirclePackingEdge cp_edge;
typedef datamunge_algorithms_Circle2D cp_circle;
typedef datamunge_algorithms_Point2D cp_point;
typedef datamunge_algorithms_CirclePackingFrame cp_frame;
typedef datamunge_algorithms_CirclePackingMetrics cp_metrics;
typedef datamunge_algorithms_CirclePackingOptions cp_options;

#define CP_PI 3.14159265358979323846
#define CP_DISTANCE_FLOOR 1e-9L
#define CP_OUTPUT_RADIUS 0.45
#define CP_OOM "circle layout: out of memory"
#define CP_NONFINITE "circle layout: nonfinite working arithmetic"

/* Checked long double arithmetic: evaluates into *dst, failing on a nonfinite result. */
#define CP_CHECK(dst, expr)                                                       \
  do {                                                                            \
    (dst) = (expr);                                                               \
    if (!isfinite(dst)) return datamunge_error(DATAMUNGE_OVERFLOW, CP_NONFINITE); \
  } while (0)

static void cp_frame_free(cp_frame* f) { datamunge_free(f->circles); }

void datamunge_algorithms_CirclePackingTrace_free(datamunge_algorithms_CirclePackingTrace* t) {
  if (!t) return;
  datamunge_free(t->circles);
  for (size_t i = 0; i < t->frame_count; ++i) cp_frame_free(&t->frames[i]);
  datamunge_free(t->frames);
  memset(t, 0, sizeof *t);
}

static datamunge_status cp_narrow(cp_real value, double* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, CP_NONFINITE);
  if (fabsl(value) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "circle layout: coordinate exceeds double range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

static datamunge_status cp_count(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_OVERFLOW, "circle layout: work counter overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

static datamunge_status cp_product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "circle layout: complete dimension exceeds size_t");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status cp_pairs(size_t n, size_t* out) {
  if (n < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  size_t a = n, b = n - 1;
  if (a % 2 == 0) a /= 2;
  else b /= 2;
  return cp_product(a, b, out);
}

static datamunge_status cp_validate_edges(size_t n, const cp_edge* edges, size_t m, size_t* visits) {
  *visits = 0;
  for (size_t i = 0; i < m; ++i) {
    if (edges[i].u >= n || edges[i].v >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle layout: endpoint out of range");
    DATAMUNGE_TRY(cp_count(visits, 1));
  }
  return DATAMUNGE_OK;
}

/** @brief Dense symmetric adjacency bits and input-collapsing counts. */
typedef struct cp_graph {
  unsigned char* bits;
  size_t n, unique, loops, duplicates;
} cp_graph;

static bool cp_adjacent(const cp_graph* g, size_t u, size_t v) {
  const size_t k = u * g->n + v;
  return (g->bits[k / 8] >> (k % 8)) & 1u;
}

static void cp_set(cp_graph* g, size_t u, size_t v) {
  const size_t k = u * g->n + v;
  g->bits[k / 8] |= (unsigned char)(1u << (k % 8));
}

static datamunge_status cp_build_graph(size_t n, const cp_edge* edges, size_t m, cp_graph* g) {
  size_t cells = 0;
  DATAMUNGE_TRY(cp_product(n, n, &cells));
  memset(g, 0, sizeof *g);
  g->n = n;
  g->bits = (unsigned char*)datamunge_calloc(cells / 8 + 1, 1);
  if (!g->bits) return datamunge_error(DATAMUNGE_NO_MEMORY, CP_OOM);
  for (size_t i = 0; i < m; ++i) {
    const size_t u = edges[i].u, v = edges[i].v;
    if (u == v) {
      DATAMUNGE_TRY(cp_count(&g->loops, 1));
      continue;
    }
    if (cp_adjacent(g, u, v)) {
      DATAMUNGE_TRY(cp_count(&g->duplicates, 1));
    } else {
      cp_set(g, u, v);
      cp_set(g, v, u);
      DATAMUNGE_TRY(cp_count(&g->unique, 1));
    }
  }
  return DATAMUNGE_OK;
}

static datamunge_status cp_distance(cp_point a, cp_point b, cp_real* out) {
  cp_real dx = 0, dy = 0, d = 0;
  CP_CHECK(dx, (cp_real)a.x - b.x);
  CP_CHECK(dy, (cp_real)a.y - b.y);
  CP_CHECK(d, hypotl(dx, dy));
  *out = d;
  return DATAMUNGE_OK;
}

static datamunge_status cp_inspect(const cp_circle* circles, size_t count, const cp_graph* g, cp_real tolerance,
                                   cp_metrics* out) {
  memset(out, 0, sizeof *out);
  out->circle_count = count;
  out->unique_edges = g->unique;
  for (size_t i = 0; i < count; ++i)
    if (circles[i].radius == 0) DATAMUNGE_TRY(cp_count(&out->zero_radii, 1));
  for (size_t u = 0; u < count; ++u)
    for (size_t v = u + 1; v < count; ++v) {
      DATAMUNGE_TRY(cp_count(&out->pair_visits, 1));
      cp_real d = 0, r = 0, gap = 0, sq = 0;
      DATAMUNGE_TRY(cp_distance(circles[u].center, circles[v].center, &d));
      CP_CHECK(r, (cp_real)circles[u].radius + circles[v].radius);
      CP_CHECK(gap, d - r);
      out->min_gap = out->pair_visits == 1 ? gap : (gap < out->min_gap ? gap : out->min_gap);
      if (gap < -tolerance) DATAMUNGE_TRY(cp_count(&out->overlapping_pairs, 1));
      if (gap < 0) {
        CP_CHECK(sq, gap * gap);
        CP_CHECK(out->overlap_penalty, out->overlap_penalty + sq);
      }
      if (cp_adjacent(g, u, v)) {
        if (out->max_edge_error < fabsl(gap)) out->max_edge_error = fabsl(gap);
        CP_CHECK(sq, gap * gap);
        CP_CHECK(out->edge_stress, out->edge_stress + sq);
        if (fabsl(gap) <= tolerance) DATAMUNGE_TRY(cp_count(&out->edge_contacts, 1));
      } else if (fabsl(gap) <= tolerance) {
        DATAMUNGE_TRY(cp_count(&out->nonedge_contacts, 1));
      }
    }
  return DATAMUNGE_OK;
}

static datamunge_status cp_capture(const cp_circle* circles, size_t n, const cp_graph* g, size_t iteration,
                                   cp_real displacement, size_t* visits, cp_frame* out) {
  memset(out, 0, sizeof *out);
  out->iteration = iteration;
  out->max_displacement = displacement;
  if (n) {
    out->circles = (cp_circle*)datamunge_alloc(n * sizeof(cp_circle));
    if (!out->circles) return datamunge_error(DATAMUNGE_NO_MEMORY, CP_OOM);
    memcpy(out->circles, circles, n * sizeof(cp_circle));
  }
  out->circle_count = n;
  for (size_t u = 0; u < n; ++u)
    for (size_t v = u + 1; v < n; ++v) {
      DATAMUNGE_TRY(cp_count(visits, 1));
      cp_real d = 0, sq = 0;
      DATAMUNGE_TRY(cp_distance(circles[u].center, circles[v].center, &d));
      if (cp_adjacent(g, u, v)) {
        const cp_real gap = d - 2;
        CP_CHECK(sq, gap * gap);
        CP_CHECK(out->edge_stress, out->edge_stress + sq);
      } else if (d < 2.15L) {
        const cp_real deficit = 2.15L - d;
        CP_CHECK(sq, deficit * deficit);
        CP_CHECK(out->nonedge_penalty, out->nonedge_penalty + sq);
      }
    }
  cp_real sum = 0;
  CP_CHECK(sum, out->edge_stress + out->nonedge_penalty);
  CP_CHECK(out->energy, sum / 2);
  return DATAMUNGE_OK;
}

typedef struct cp_ctx {
  cp_graph graph;
  cp_real* delta; /* 2 per vertex: x, y */
  size_t frame_cap;
  cp_frame pending; /* frame being captured (owned until appended) */
} cp_ctx;

static datamunge_status cp_push_frame(cp_ctx* c, datamunge_algorithms_CirclePackingTrace* out, const cp_circle* circles,
                                      size_t n, size_t iteration, cp_real displacement) {
  DATAMUNGE_TRY(cp_capture(circles, n, &c->graph, iteration, displacement, &out->work.frame_pair_visits, &c->pending));
  if (out->frame_count == c->frame_cap) {
    const size_t next = c->frame_cap ? c->frame_cap * 2 : 8;
    cp_frame* p = (cp_frame*)datamunge_realloc(out->frames, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, CP_OOM);
    out->frames = p;
    c->frame_cap = next;
  }
  out->frames[out->frame_count++] = c->pending;
  memset(&c->pending, 0, sizeof c->pending);
  return DATAMUNGE_OK;
}

static datamunge_status cp_run(size_t n, const cp_edge* edges, size_t m, cp_options options, bool record, cp_ctx* c,
                               datamunge_algorithms_CirclePackingTrace* out) {
  size_t validated = 0;
  DATAMUNGE_TRY(cp_validate_edges(n, edges, m, &validated));
  if (!isfinite(options.step_size) || options.step_size < 0 || !options.snapshot_stride)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle layout: invalid fixed step or zero snapshot stride");
  size_t pair_count = 0, planned = 0, unused = 0;
  DATAMUNGE_TRY(cp_pairs(n, &pair_count));
  const size_t sweeps = n < 2 ? 0 : options.iterations;
  DATAMUNGE_TRY(cp_product(pair_count, sweeps, &planned));
  DATAMUNGE_TRY(cp_product(n, sweeps, &unused));
  if (options.max_pair_visits && planned > options.max_pair_visits)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "circle layout: complete pair-work cap exceeded");
  if (record) {
    size_t snapshots = sweeps / options.snapshot_stride;
    const size_t extra = 1 + (sweeps % options.snapshot_stride != 0);
    if (snapshots > SIZE_MAX - extra) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "circle layout: complete frame count overflow");
    snapshots += extra;
    DATAMUNGE_TRY(cp_product(pair_count, snapshots, &unused));
    if (options.max_snapshots && snapshots > options.max_snapshots)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "circle layout: complete snapshot cap exceeded");
  }
  DATAMUNGE_TRY(cp_build_graph(n, edges, m, &c->graph));
  out->options = options;
  out->normalization_scale = 1;
  out->work.validated_edges = validated;
  out->work.unique_edges = c->graph.unique;
  out->work.ignored_self_loops = c->graph.loops;
  out->work.collapsed_duplicates = c->graph.duplicates;
  cp_circle* circles = NULL;
  if (n) {
    circles = (cp_circle*)datamunge_alloc(n * sizeof(cp_circle));
    c->delta = (cp_real*)datamunge_alloc(2 * n * sizeof(cp_real));
    if (!circles || !c->delta) {
      datamunge_free(circles);
      return datamunge_error(DATAMUNGE_NO_MEMORY, CP_OOM);
    }
  }
  out->circles = circles;
  out->circle_count = n;
  for (size_t i = 0; i < n; ++i) {
    const double angle = 2 * CP_PI * (double)i / (double)n;
    circles[i].center.x = 3 * cos(angle);
    circles[i].center.y = 3 * sin(angle);
    circles[i].radius = 1.0;
  }
  if (record) DATAMUNGE_TRY(cp_push_frame(c, out, circles, n, 0, 0));
  cp_real* delta = c->delta;
  for (size_t step = 0; step < sweeps; ++step) {
    for (size_t i = 0; i < 2 * n; ++i) delta[i] = 0;
    for (size_t u = 0; u < n; ++u)
      for (size_t v = u + 1; v < n; ++v) {
        DATAMUNGE_TRY(cp_count(&out->work.pair_visits, 1));
        cp_real dx = 0, dy = 0, h = 0, force = 0, x = 0, y = 0;
        CP_CHECK(dx, (cp_real)circles[v].center.x - circles[u].center.x);
        CP_CHECK(dy, (cp_real)circles[v].center.y - circles[u].center.y);
        CP_CHECK(h, hypotl(dx, dy));
        const cp_real d = CP_DISTANCE_FLOOR < h ? h : CP_DISTANCE_FLOOR;
        const bool adjacent = cp_adjacent(&c->graph, u, v);
        const cp_real target = adjacent ? 2.0L : 2.15L;
        CP_CHECK(force, (d - target) * (adjacent || d < target ? (cp_real)options.step_size : 0.0L));
        CP_CHECK(x, dx / d * force);
        CP_CHECK(y, dy / d * force);
        CP_CHECK(delta[2 * u], delta[2 * u] + x);
        CP_CHECK(delta[2 * u + 1], delta[2 * u + 1] + y);
        CP_CHECK(delta[2 * v], delta[2 * v] - x);
        CP_CHECK(delta[2 * v + 1], delta[2 * v + 1] - y);
      }
    cp_real max_displacement = 0;
    for (size_t i = 0; i < n; ++i) {
      const cp_point before = circles[i].center;
      cp_point after = {0, 0};
      DATAMUNGE_TRY(cp_narrow((cp_real)before.x + delta[2 * i], &after.x));
      DATAMUNGE_TRY(cp_narrow((cp_real)before.y + delta[2 * i + 1], &after.y));
      cp_real moved = 0;
      DATAMUNGE_TRY(cp_distance(before, after, &moved));
      if (max_displacement < moved) max_displacement = moved;
      circles[i].center = after;
      DATAMUNGE_TRY(cp_count(&out->work.position_updates, 1));
    }
    DATAMUNGE_TRY(cp_count(&out->work.completed_iterations, 1));
    if (record && ((step + 1) % options.snapshot_stride == 0 || step + 1 == sweeps))
      DATAMUNGE_TRY(cp_push_frame(c, out, circles, n, step + 1, max_displacement));
  }
  if (n) {
    cp_real x = 0, y = 0;
    for (size_t i = 0; i < n; ++i) {
      CP_CHECK(x, x + circles[i].center.x);
      CP_CHECK(y, y + circles[i].center.y);
    }
    DATAMUNGE_TRY(cp_narrow(x / (cp_real)n, &out->normalization_center.x));
    DATAMUNGE_TRY(cp_narrow(y / (cp_real)n, &out->normalization_center.y));
    cp_real extent = 0;
    for (size_t i = 0; i < n; ++i) {
      cp_real d = 0;
      DATAMUNGE_TRY(cp_distance(circles[i].center, out->normalization_center, &d));
      if (extent < d) extent = d;
    }
    out->normalization_scale = extent > 0 ? extent : 1;
    for (size_t i = 0; i < n; ++i) {
      cp_point p = {0, 0};
      DATAMUNGE_TRY(cp_narrow(((cp_real)circles[i].center.x - out->normalization_center.x) / out->normalization_scale, &p.x));
      DATAMUNGE_TRY(cp_narrow(((cp_real)circles[i].center.y - out->normalization_center.y) / out->normalization_scale, &p.y));
      circles[i].center = p;
      circles[i].radius = CP_OUTPUT_RADIUS;
    }
  }
  if (record) {
    DATAMUNGE_TRY(cp_inspect(circles, n, &c->graph, 1e-9L, &out->output_metrics));
    out->work.output_pair_visits = out->output_metrics.pair_visits;
  }
  return DATAMUNGE_OK;
}

static datamunge_status cp_execute(size_t n, const cp_edge* edges, size_t m, cp_options options, bool record,
                                   datamunge_algorithms_CirclePackingTrace* out) {
  datamunge_algorithms_CirclePackingTrace t;
  memset(&t, 0, sizeof t);
  cp_ctx c;
  memset(&c, 0, sizeof c);
  const datamunge_status st = cp_run(n, edges, m, options, record, &c, &t);
  datamunge_free(c.graph.bits);
  datamunge_free(c.delta);
  cp_frame_free(&c.pending);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_CirclePackingTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_circle_packing_metrics(const cp_circle* circles, size_t circle_count,
                                                             const cp_edge* edges, size_t edge_count, double tolerance,
                                                             cp_metrics* out) {
  if (!isfinite(tolerance) || tolerance < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle metrics: invalid tolerance");
  for (size_t i = 0; i < circle_count; ++i) {
    const cp_circle* c = &circles[i];
    if (!isfinite(c->center.x) || !isfinite(c->center.y) || !isfinite(c->radius) || c->radius < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle metrics: invalid disk");
  }
  size_t unused = 0;
  DATAMUNGE_TRY(cp_validate_edges(circle_count, edges, edge_count, &unused));
  DATAMUNGE_TRY(cp_pairs(circle_count, &unused));
  cp_graph g;
  memset(&g, 0, sizeof g);
  datamunge_status st = cp_build_graph(circle_count, edges, edge_count, &g);
  cp_metrics m = {0};
  if (st == DATAMUNGE_OK) st = cp_inspect(circles, circle_count, &g, (cp_real)tolerance, &m);
  datamunge_free(g.bits);
  if (st == DATAMUNGE_OK) *out = m;
  return st;
}

datamunge_status datamunge_algorithms_circle_packing_layout(size_t vertex_count, const cp_edge* edges,
                                                            size_t edge_count, cp_options options, cp_circle** out) {
  datamunge_algorithms_CirclePackingTrace t;
  DATAMUNGE_TRY(cp_execute(vertex_count, edges, edge_count, options, false, &t));
  *out = t.circles;
  t.circles = NULL;
  datamunge_algorithms_CirclePackingTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_circle_packing_trace(size_t vertex_count, const cp_edge* edges,
                                                           size_t edge_count, cp_options options,
                                                           datamunge_algorithms_CirclePackingTrace* out) {
  return cp_execute(vertex_count, edges, edge_count, options, true, out);
}
