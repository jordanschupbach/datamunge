/** @file graham_scan.c
 *  @brief Exact-sign Graham scan (C port of graham_scan.cpp).
 *
 *  std::sort is replaced by a stable merge sort with the same comparators; the sorted orders
 *  are unique (distinct keys), only the comparison counters change.
 */
#include <datamunge/geometry/graham_scan.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_HullIndexedPoint rec;

/* std::vector<GrahamEvent>::max_size() of the reference implementation (56-byte records). */
#define GRAHAM_MAX_EVENTS ((size_t)PTRDIFF_MAX / 56)

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status add1(size_t* counter) {
  if (*counter == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Graham work overflow");
  ++*counter;
  return DATAMUNGE_OK;
}

void datamunge_geometry_GrahamTrace_free(datamunge_geometry_GrahamTrace* t) {
  if (!t) return;
  datamunge_free(t->hull);
  datamunge_free(t->input_indices);
  datamunge_free(t->ordered);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

/* Comparator context: less(a, b) with a status channel. */
typedef struct sort_ctx {
  int angular;
  datamunge_geometry_Point2D p0;
  datamunge_geometry_GrahamWork* w;
  datamunge_status status;
} sort_ctx;

static int less(sort_ctx* c, const rec* a, const rec* b) {
  if (c->status != DATAMUNGE_OK) return 0;
  if (!c->angular) {
    if ((c->status = add1(&c->w->lexicographic_comparisons)) != DATAMUNGE_OK) return 0;
    if (a->point.x != b->point.x) return a->point.x < b->point.x;
    if (a->point.y != b->point.y) return a->point.y < b->point.y;
    return a->input_index < b->input_index;
  }
  if ((c->status = add1(&c->w->angular_tests)) != DATAMUNGE_OK) return 0;
  int s = 0;
  if ((c->status = datamunge_geometry_orientation_sign(c->p0, a->point, b->point, &s)) != DATAMUNGE_OK) return 0;
  if (s) return s > 0;
  if (a->point.y != b->point.y) return a->point.y < b->point.y;
  return a->point.x < b->point.x;
}

static void merge_sort(rec* v, rec* tmp, size_t n, sort_ctx* c) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(v, tmp, h, c);
  merge_sort(v + h, tmp, n - h, c);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = less(c, &v[j], &v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof(rec));
}

typedef struct event_buf {
  datamunge_geometry_GrahamEvent* data;
  size_t size, cap, quota;
  int on;
} event_buf;

static datamunge_status admit(const event_buf* e) {
  if (e->on && ((e->quota && e->size >= e->quota) || e->size >= GRAHAM_MAX_EVENTS))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Graham event quota");
  return DATAMUNGE_OK;
}

static datamunge_status record(event_buf* e, datamunge_geometry_HullAction action, size_t candidate, size_t point,
                               size_t a, size_t b, int turn, size_t stack_size) {
  if (!e->on) return DATAMUNGE_OK;
  if (e->size == e->cap) {
    const size_t c = e->cap ? 2 * e->cap : 16;
    datamunge_geometry_GrahamEvent* d =
        (datamunge_geometry_GrahamEvent*)datamunge_realloc(e->data, c * sizeof *d);
    if (!d) return oom();
    e->data = d;
    e->cap = c;
  }
  datamunge_geometry_GrahamEvent* ev = &e->data[e->size++];
  ev->action = action;
  ev->candidate = candidate;
  ev->point = point;
  ev->a = a;
  ev->b = b;
  ev->turn = turn;
  ev->stack_size = stack_size;
  return DATAMUNGE_OK;
}

static datamunge_status emit_hull(datamunge_geometry_GrahamTrace* t, const rec* pts, const size_t* idx, size_t count) {
  if (!count) return DATAMUNGE_OK;
  t->hull = (datamunge_geometry_Point2D*)datamunge_alloc(count * sizeof *t->hull);
  t->input_indices = (size_t*)datamunge_alloc(count * sizeof(size_t));
  if (!t->hull || !t->input_indices) return oom();
  for (size_t k = 0; k < count; ++k) {
    const rec* r = idx ? &pts[idx[k]] : &pts[k];
    t->hull[k] = r->point;
    t->input_indices[k] = r->input_index;
  }
  t->hull_count = count;
  return DATAMUNGE_OK;
}

static datamunge_status sweep(rec* pts, size_t m, size_t* stack, event_buf* ev, datamunge_geometry_GrahamWork* w,
                              size_t* stack_size) {
  size_t top = 0;
  for (size_t i = 0; i < m; ++i) {
    while (top >= 2) {
      DATAMUNGE_TRY(admit(ev));
      const size_t a = stack[top - 2], b = stack[top - 1];
      DATAMUNGE_TRY(add1(&w->sweep_tests));
      int turn = 0;
      DATAMUNGE_TRY(datamunge_geometry_orientation_sign(pts[a].point, pts[b].point, pts[i].point, &turn));
      DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_HULL_TEST, i, i, a, b, turn, top));
      if (turn > 0) break;
      DATAMUNGE_TRY(admit(ev));
      DATAMUNGE_TRY(add1(&w->pops));
      --top;
      DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_HULL_POP, i, b, 0, 0, 0, top));
    }
    DATAMUNGE_TRY(admit(ev));
    DATAMUNGE_TRY(add1(&w->pushes));
    stack[top++] = i;
    if (w->max_stack < top) w->max_stack = top;
    DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_HULL_PUSH, i, i, 0, 0, 0, top));
  }
  *stack_size = top;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const datamunge_geometry_Point2D* points, size_t n,
                                datamunge_geometry_ConvexHullOptions o, int capture,
                                datamunge_geometry_GrahamTrace* t, rec* pts, rec* tmp, size_t* stack,
                                event_buf* ev) {
  datamunge_geometry_GrahamWork* w = &t->work;
  for (size_t i = 0; i < n; ++i) {
    pts[i].point = points[i];
    pts[i].input_index = i;
  }
  sort_ctx c = {0, {0.0, 0.0}, w, DATAMUNGE_OK};
  merge_sort(pts, tmp, n, &c);
  DATAMUNGE_TRY(c.status);
  size_t m = 0;
  if (n) {
    for (size_t first = 1; first < n; ++first) {
      DATAMUNGE_TRY(add1(&w->duplicate_comparisons));
      if (!datamunge_geometry_Point2D_equal(pts[m].point, pts[first].point)) pts[++m] = pts[first];
    }
    ++m;
  }
  w->distinct_points = m;
  size_t top = 0;
  if (m < 3) {
    DATAMUNGE_TRY(emit_hull(t, pts, NULL, m));
  } else {
    size_t pivot = 0;
    for (size_t i = 1; i < m; ++i) {
      DATAMUNGE_TRY(add1(&w->pivot_comparisons));
      if (pts[i].point.y < pts[pivot].point.y ||
          (pts[i].point.y == pts[pivot].point.y && pts[i].point.x < pts[pivot].point.x))
        pivot = i;
    }
    const rec r0 = pts[0];
    pts[0] = pts[pivot];
    pts[pivot] = r0;
    sort_ctx a = {1, pts[0].point, w, DATAMUNGE_OK};
    merge_sort(pts + 1, tmp, m - 1, &a);
    DATAMUNGE_TRY(a.status);
    ev->quota = o.max_events;
    DATAMUNGE_TRY(sweep(pts, m, stack, ev, w, &top));
    DATAMUNGE_TRY(emit_hull(t, pts, stack, top));
  }
  if (capture && m) {
    t->ordered = (rec*)datamunge_alloc(m * sizeof(rec));
    if (!t->ordered) return oom();
    memcpy(t->ordered, pts, m * sizeof(rec));
    t->ordered_count = m;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_graham_scan_run(const datamunge_geometry_Point2D* points, size_t n,
                                                    const datamunge_geometry_ConvexHullOptions* options, int capture,
                                                    datamunge_geometry_GrahamTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_geometry_ConvexHullOptions o = options ? *options : datamunge_geometry_ConvexHullOptions_default();
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Graham requires finite coordinates");
  if (o.max_points && n > o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Graham point quota");
  datamunge_geometry_GrahamTrace t;
  memset(&t, 0, sizeof t);
  t.work.input_points = n;
  rec* pts = NULL;
  size_t* stack = NULL;
  event_buf ev = {NULL, 0, 0, 0, capture != 0};
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    if (n > SIZE_MAX / (2 * sizeof(rec))) return oom();
    pts = (rec*)datamunge_alloc(2 * n * sizeof(rec));
    stack = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!pts || !stack) st = oom();
  }
  if (st == DATAMUNGE_OK) st = execute(points, n, o, capture, &t, pts, pts ? pts + n : NULL, stack, &ev);
  datamunge_free(pts);
  datamunge_free(stack);
  t.events = ev.data;
  t.event_count = ev.size;
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_GrahamTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_graham_scan_counted(const datamunge_geometry_Point2D* points, size_t n,
                                                        long long* orientation_tests,
                                                        datamunge_geometry_GrahamTrace* out) {
  const datamunge_geometry_ConvexHullOptions o = {0, 0};
  DATAMUNGE_TRY(datamunge_geometry_graham_scan_run(points, n, &o, 0, out));
  const size_t a = out->work.angular_tests, b = out->work.sweep_tests;
  datamunge_status st = DATAMUNGE_OK;
  if (b > SIZE_MAX - a) st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Graham work overflow");
  else if (a + b > (size_t)LLONG_MAX || *orientation_tests > LLONG_MAX - (long long)(a + b))
    st = datamunge_error(DATAMUNGE_OVERFLOW, "Graham accumulating counter overflow");
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_GrahamTrace_free(out);
    return st;
  }
  *orientation_tests += (long long)(a + b);
  return DATAMUNGE_OK;
}
