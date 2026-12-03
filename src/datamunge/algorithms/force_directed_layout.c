/** @file force_directed_layout.c
 *  @brief Shared direct layout kernel preserving original arithmetic and actual capture.
 */
#include <datamunge/algorithms/force_directed_layout.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_ForceDirectedEdge fd_edge;
typedef datamunge_algorithms_Point2D fd_point;
typedef datamunge_algorithms_ForceDirectedFrame fd_frame;
typedef datamunge_algorithms_ForceDirectedWork fd_work;

#define FD_OOM "force layout: out of memory"
#define FD_COUNT "force layout count overflow"
#define FD_NONFINITE "force layout nonfinite arithmetic"
/* Element sizes of the C++ containers whose max_size() bounded these counts:
 * Point2D and std::pair<size_t,size_t> are 16 bytes; ForceDirectedFrame is 88 bytes
 * (checked by a static_assert in the C++ wrapper). */
#define FD_POINT_MAX ((size_t)PTRDIFF_MAX / 16)
#define FD_EDGE_MAX ((size_t)PTRDIFF_MAX / 16)
#define FD_CXX_FRAME_SIZE 88
#define FD_FRAME_MAX ((size_t)PTRDIFF_MAX / FD_CXX_FRAME_SIZE)

#define FD_FINITE(v) \
  if (!isfinite(v)) return datamunge_error(DATAMUNGE_OVERFLOW, FD_NONFINITE)
#define FD_FINITE_POINT(p) \
  do {                     \
    FD_FINITE((p).x);      \
    FD_FINITE((p).y);      \
  } while (0)

static void fd_frame_free(fd_frame* f) {
  datamunge_free(f->positions);
  datamunge_free(f->repulsion);
  datamunge_free(f->displacement);
}

void datamunge_algorithms_ForceDirectedTrace_free(datamunge_algorithms_ForceDirectedTrace* t) {
  if (!t) return;
  datamunge_free(t->edges);
  datamunge_free(t->initial);
  datamunge_free(t->raw_final);
  datamunge_free(t->positions);
  for (size_t i = 0; i < t->frame_count; ++i) fd_frame_free(&t->frames[i]);
  datamunge_free(t->frames);
  memset(t, 0, sizeof *t);
}

static datamunge_status fd_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, FD_COUNT);
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status fd_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, FD_COUNT);
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status fd_pairs(size_t n, size_t* out) {
  if (n < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  return n % 2 ? fd_mul(n, (n - 1) / 2, out) : fd_mul(n / 2, n - 1, out);
}

static datamunge_status fd_validate(size_t n, const fd_edge* edges, size_t m, const fd_point* initial,
                                    size_t* active) {
  *active = 0;
  for (size_t i = 0; i < m; ++i) {
    if (edges[i].u >= n || edges[i].v >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "force layout endpoint out of range");
    *active += edges[i].u != edges[i].v;
  }
  if (initial)
    for (size_t i = 0; i < n; ++i)
      if (!isfinite(initial[i].x) || !isfinite(initial[i].y))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "force layout coordinate must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status fd_bounds(size_t n, size_t e, size_t active, size_t t, bool seeded) {
  if (n > FD_POINT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "force layout vertex capacity");
  const size_t sweeps = n >= 2 ? t : 0;
  size_t pairs = 0, unused = 0;
  DATAMUNGE_TRY(fd_pairs(n, &pairs));
  DATAMUNGE_TRY(fd_mul(pairs, sweeps, &unused));
  DATAMUNGE_TRY(fd_mul(e, sweeps, &unused));
  DATAMUNGE_TRY(fd_mul(active, sweeps, &unused));
  DATAMUNGE_TRY(fd_mul(n, sweeps, &unused));
  if (seeded) DATAMUNGE_TRY(fd_mul(n, 2, &unused));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_force_directed_layout_trace_entries(size_t n, size_t e, size_t t, size_t* out) {
  if (n > FD_POINT_MAX || e > FD_EDGE_MAX || (n >= 2 && t > FD_FRAME_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "force layout trace capacity");
  size_t triple = 0, head = 0, per = 0, body = 0;
  DATAMUNGE_TRY(fd_mul(3, n, &triple));
  DATAMUNGE_TRY(fd_add(e, triple, &head));
  DATAMUNGE_TRY(fd_add(1, triple, &per));
  DATAMUNGE_TRY(fd_mul(n >= 2 ? t : 0, per, &body));
  return fd_add(head, body, out);
}

static datamunge_status fd_normalize(fd_point* p, size_t n, fd_work* w) {
  fd_point mean = {0, 0};
  for (size_t i = 0; i < n; ++i) {
    mean.x += p[i].x;
    mean.y += p[i].y;
    FD_FINITE_POINT(mean);
  }
  mean.x /= (double)n;
  mean.y /= (double)n;
  double scale = 0.;
  for (size_t i = 0; i < n; ++i) {
    p[i].x -= mean.x;
    p[i].y -= mean.y;
    FD_FINITE_POINT(p[i]);
    const double radius = hypot(p[i].x, p[i].y);
    FD_FINITE(radius);
    scale = scale < radius ? radius : scale;
  }
  if (scale > 0.)
    for (size_t i = 0; i < n; ++i) {
      p[i].x /= scale;
      p[i].y /= scale;
      FD_FINITE_POINT(p[i]);
    }
  w->normalized = true;
  w->mean = mean;
  w->scale = scale;
  return DATAMUNGE_OK;
}

static fd_point* fd_copy_points(const fd_point* src, size_t n) {
  fd_point* p = (fd_point*)datamunge_alloc((n ? n : 1) * sizeof *p);
  if (p && n) memcpy(p, src, n * sizeof *p);
  return p;
}

typedef struct fd_ctx {
  fd_point* displacement;
  fd_frame pending;
} fd_ctx;

static datamunge_status fd_run(size_t n, const fd_point* initial, const fd_edge* edges, size_t m, size_t iterations,
                               uint64_t seed, bool capture, size_t cap, fd_ctx* c,
                               datamunge_algorithms_ForceDirectedTrace* out) {
  size_t active = 0;
  DATAMUNGE_TRY(fd_validate(n, edges, m, initial, &active));
  DATAMUNGE_TRY(fd_bounds(n, m, active, iterations, !initial));
  if (capture) {
    size_t entries = 0;
    DATAMUNGE_TRY(datamunge_algorithms_force_directed_layout_trace_entries(n, m, iterations, &entries));
    if (cap && entries > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "force layout whole trace cap");
  }
  fd_work* w = &out->work;
  w->vertices = n;
  w->edge_records = m;
  w->nonloop_edges = active;
  w->iterations_requested = iterations;
  w->seeded = !initial;
  w->seed = initial ? 0 : seed;
  fd_point* p = (fd_point*)datamunge_alloc((n ? n : 1) * sizeof *p);
  out->positions = p;
  out->vertex_count = n;
  c->displacement = (fd_point*)datamunge_alloc((n ? n : 1) * sizeof(fd_point));
  if (!p || !c->displacement) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
  if (initial) {
    if (n) memcpy(p, initial, n * sizeof *p);
  } else {
    datamunge_random_MersenneTwister64 engine;
    datamunge_random_MersenneTwister64_seed(&engine, seed);
    datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&engine);
    for (size_t i = 0; i < n; ++i) {
      DATAMUNGE_TRY(datamunge_random_uniform(&source, -0.5, 0.5, &p[i].x));
      DATAMUNGE_TRY(datamunge_random_uniform(&source, -0.5, 0.5, &p[i].y));
      w->uniform_values += 2;
    }
  }
  if (capture) {
    if (m) {
      out->edges = (fd_edge*)datamunge_alloc(m * sizeof(fd_edge));
      if (!out->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
      memcpy(out->edges, edges, m * sizeof(fd_edge));
      out->edge_count = m;
    }
    out->initial = fd_copy_points(p, n);
    if (!out->initial) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
    /* All frames up front, as the C++ reserved them (an absurd sweep count fails here). */
    if (n >= 2 && iterations) {
      if (iterations > SIZE_MAX / sizeof(fd_frame)) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
      out->frames = (fd_frame*)datamunge_alloc(iterations * sizeof(fd_frame));
      if (!out->frames) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
    }
  }
  fd_point* displacement = c->displacement;
  if (n >= 2) {
    const double k = 1.0 / sqrt((double)n);
    w->k = k;
    for (size_t iteration = 0; iteration < iterations; ++iteration) {
      for (size_t i = 0; i < n; ++i) displacement[i].x = displacement[i].y = 0;
      for (size_t u = 0; u < n; ++u)
        for (size_t v = u + 1; v < n; ++v) {
          const double dx = p[u].x - p[v].x, dy = p[u].y - p[v].y;
          FD_FINITE(dx);
          FD_FINITE(dy);
          const double h = hypot(dx, dy);
          const double d = 1e-9 < h ? h : 1e-9, f = k * k / d;
          FD_FINITE(d);
          FD_FINITE(f);
          displacement[u].x += dx / d * f;
          displacement[u].y += dy / d * f;
          displacement[v].x -= dx / d * f;
          displacement[v].y -= dy / d * f;
          FD_FINITE_POINT(displacement[u]);
          FD_FINITE_POINT(displacement[v]);
          ++w->pair_visits;
        }
      fd_frame* frame = &c->pending;
      memset(frame, 0, sizeof *frame);
      if (capture) {
        frame->repulsion = fd_copy_points(displacement, n);
        if (!frame->repulsion) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
      }
      for (size_t i = 0; i < m; ++i) {
        const size_t u = edges[i].u, v = edges[i].v;
        ++w->edge_visits;
        if (u != v) {
          const double dx = p[u].x - p[v].x, dy = p[u].y - p[v].y;
          FD_FINITE(dx);
          FD_FINITE(dy);
          const double h = hypot(dx, dy);
          const double d = 1e-9 < h ? h : 1e-9, f = d * d / k;
          FD_FINITE(d);
          FD_FINITE(f);
          displacement[u].x -= dx / d * f;
          displacement[u].y -= dy / d * f;
          displacement[v].x += dx / d * f;
          displacement[v].y += dy / d * f;
          FD_FINITE_POINT(displacement[u]);
          FD_FINITE_POINT(displacement[v]);
          ++w->attraction_visits;
        }
      }
      const double temperature = 0.1 * (1.0 - (double)iteration / (double)iterations);
      if (capture) {
        frame->iteration = iteration;
        frame->temperature = temperature;
        frame->displacement = fd_copy_points(displacement, n);
        if (!frame->displacement) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
      }
      for (size_t u = 0; u < n; ++u) {
        const double h = hypot(displacement[u].x, displacement[u].y);
        const double d = 1e-9 < h ? h : 1e-9;
        FD_FINITE(d);
        const double step = temperature < d ? temperature : d;
        p[u].x += displacement[u].x / d * step;
        p[u].y += displacement[u].y / d * step;
        FD_FINITE_POINT(p[u]);
        ++w->vertex_moves;
      }
      ++w->completed_iterations;
      if (capture) {
        frame->positions = fd_copy_points(p, n);
        if (!frame->positions) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
        out->frames[out->frame_count++] = *frame;
        memset(frame, 0, sizeof *frame);
      }
    }
  }
  if (capture) {
    out->raw_final = fd_copy_points(p, n);
    if (!out->raw_final) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
  }
  if (n >= 2) DATAMUNGE_TRY(fd_normalize(p, n, w));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_force_directed_layout_run(size_t vertex_count, const fd_point* initial,
                                                                const fd_edge* edges, size_t edge_count,
                                                                size_t iterations, uint64_t seed, int capture,
                                                                size_t max_entries,
                                                                datamunge_algorithms_ForceDirectedTrace* out) {
  datamunge_algorithms_ForceDirectedTrace t;
  memset(&t, 0, sizeof t);
  fd_ctx c;
  memset(&c, 0, sizeof c);
  const datamunge_status st =
      fd_run(vertex_count, initial, edges, edge_count, iterations, seed, capture != 0, max_entries, &c, &t);
  datamunge_free(c.displacement);
  fd_frame_free(&c.pending);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ForceDirectedTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_force_directed_layout_metrics(const fd_point* p, size_t n, const fd_edge* e,
                                                                    size_t m,
                                                                    datamunge_algorithms_ForceDirectedMetrics* out) {
  datamunge_algorithms_ForceDirectedMetrics r;
  memset(&r, 0, sizeof r);
  DATAMUNGE_TRY(fd_validate(n, e, m, p, &r.active_edges));
  r.vertices = n;
  r.edge_records = m;
  DATAMUNGE_TRY(fd_pairs(n, &r.pair_visits));
  for (size_t i = 0; i < n; ++i) {
    r.centroid_x += (long double)p[i].x;
    r.centroid_y += (long double)p[i].y;
    FD_FINITE(r.centroid_x);
    FD_FINITE(r.centroid_y);
  }
  if (n) {
    r.centroid_x /= (long double)n;
    r.centroid_y /= (long double)n;
  }
  for (size_t i = 0; i < n; ++i) {
    const long double d = hypotl((long double)p[i].x - r.centroid_x, (long double)p[i].y - r.centroid_y);
    FD_FINITE(d);
    r.max_radius = r.max_radius < d ? d : r.max_radius;
  }
  if (n < 2) {
    *out = r;
    return DATAMUNGE_OK;
  }
  const long double k = 1.0 / sqrt((double)n), delta = 1e-9;
  r.min_pair_distance = (long double)INFINITY;
  for (size_t u = 0; u < n; ++u)
    for (size_t v = u + 1; v < n; ++v) {
      const long double d = hypotl((long double)p[u].x - p[v].x, (long double)p[u].y - p[v].y);
      FD_FINITE(d);
      r.min_pair_distance = d < r.min_pair_distance ? d : r.min_pair_distance;
      if (d < delta) {
        ++r.clamped_pairs;
        r.repulsion_potential += -k * k * logl(delta) + k * k / 2 * (1 - (d / delta) * (d / delta));
      } else {
        r.repulsion_potential += -k * k * logl(d);
      }
      FD_FINITE(r.repulsion_potential);
    }
  for (size_t i = 0; i < m; ++i)
    if (e[i].u != e[i].v) {
      const size_t u = e[i].u, v = e[i].v;
      const long double d = hypotl((long double)p[u].x - p[v].x, (long double)p[u].y - p[v].y);
      FD_FINITE(d);
      r.mean_edge_length += d;
      FD_FINITE(r.mean_edge_length);
      r.attraction_potential +=
          d >= delta ? d * d * d / (3 * k) : delta * d * d / (2 * k) - delta * delta * delta / (6 * k);
      FD_FINITE(r.attraction_potential);
    }
  if (r.active_edges) r.mean_edge_length /= (long double)r.active_edges;
  r.potential = r.repulsion_potential + r.attraction_potential;
  FD_FINITE(r.potential);
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_force_directed_layout_example_edges(fd_edge** out, size_t* count) {
  fd_edge* e = (fd_edge*)datamunge_alloc(3 * sizeof *e);
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, FD_OOM);
  for (size_t i = 0; i < 3; ++i) {
    e[i].u = i;
    e[i].v = i + 1;
  }
  *out = e;
  *count = 3;
  return DATAMUNGE_OK;
}
