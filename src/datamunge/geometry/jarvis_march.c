/** @file jarvis_march.c
 *  @brief Exact-sign Jarvis march (C port of jarvis_march.cpp).
 *
 *  std::sort is replaced by a stable merge sort with the same (x, y, index) comparator; the
 *  order is unique, only sort_comparisons changes.
 */
#include <datamunge/geometry/jarvis_march.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_HullIndexedPoint rec;

/* std::vector<JarvisEvent>::max_size() of the reference implementation (56-byte records). */
#define JARVIS_MAX_EVENTS ((size_t)PTRDIFF_MAX / 56)

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status increment(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis work overflow");
  ++*count;
  return DATAMUNGE_OK;
}

void datamunge_geometry_JarvisTrace_free(datamunge_geometry_JarvisTrace* t) {
  if (!t) return;
  datamunge_free(t->hull);
  datamunge_free(t->input_indices);
  datamunge_free(t->sorted);
  datamunge_free(t->events);
  memset(t, 0, sizeof *t);
}

typedef struct lex_ctx {
  size_t* counter;
  datamunge_status status;
} lex_ctx;

static int lex_less(lex_ctx* c, const rec* a, const rec* b) {
  if (c->status != DATAMUNGE_OK) return 0;
  if ((c->status = increment(c->counter)) != DATAMUNGE_OK) return 0;
  if (a->point.x != b->point.x) return a->point.x < b->point.x;
  if (a->point.y != b->point.y) return a->point.y < b->point.y;
  return a->input_index < b->input_index;
}

static void merge_sort(rec* v, rec* tmp, size_t n, lex_ctx* c) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(v, tmp, h, c);
  merge_sort(v + h, tmp, n - h, c);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = lex_less(c, &v[j], &v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof(rec));
}

typedef struct event_buf {
  datamunge_geometry_JarvisEvent* data;
  size_t size, cap, quota;
  int on;
} event_buf;

static datamunge_status admit(const event_buf* e) {
  if (e->on && ((e->quota && e->size >= e->quota) || e->size == JARVIS_MAX_EVENTS))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis event cap");
  return DATAMUNGE_OK;
}

static datamunge_status record(event_buf* e, datamunge_geometry_JarvisAction action, size_t step, size_t origin,
                               size_t before, size_t examined, size_t after, int turn, bool farther) {
  if (!e->on) return DATAMUNGE_OK;
  if (e->size == e->cap) {
    const size_t c = e->cap ? 2 * e->cap : 16;
    datamunge_geometry_JarvisEvent* d = (datamunge_geometry_JarvisEvent*)datamunge_realloc(e->data, c * sizeof *d);
    if (!d) return oom();
    e->data = d;
    e->cap = c;
  }
  datamunge_geometry_JarvisEvent* ev = &e->data[e->size++];
  ev->action = action;
  ev->step = step;
  ev->origin = origin;
  ev->before = before;
  ev->examined = examined;
  ev->after = after;
  ev->turn = turn;
  ev->farther = farther;
  return DATAMUNGE_OK;
}

static datamunge_status wrap(const rec* pts, size_t n, event_buf* ev, datamunge_geometry_JarvisTrace* t) {
  datamunge_geometry_JarvisWork* w = &t->work;
  size_t current = 0;
  for (;;) {
    if (t->hull_count >= n) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Jarvis strict-vertex cycle invariant");
    const size_t step = t->hull_count;
    const size_t seed = current + 1 == n ? 0 : current + 1;
    size_t next = seed;
    DATAMUNGE_TRY(admit(ev));
    t->hull[t->hull_count] = pts[current].point;
    t->input_indices[t->hull_count++] = pts[current].input_index;
    DATAMUNGE_TRY(increment(&w->wrap_steps));
    DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_JARVIS_START, step, current, seed, 0, seed, 0, false));
    for (size_t q = 0; q < n; ++q) {
      if (q == current || q == seed) continue;
      DATAMUNGE_TRY(admit(ev));
      DATAMUNGE_TRY(increment(&w->orientation_tests));
      const size_t before = next;
      int turn = 0;
      DATAMUNGE_TRY(datamunge_geometry_orientation_sign(pts[current].point, pts[next].point, pts[q].point, &turn));
      bool farther = false;
      if (turn == 0) {
        DATAMUNGE_TRY(increment(&w->collinear_tests));
        farther = next > current ? q > next : q < next;
      }
      if (turn < 0 || (turn == 0 && farther)) {
        next = q;
        DATAMUNGE_TRY(increment(&w->candidate_updates));
      }
      DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_JARVIS_TEST, step, current, before, q, next, turn, farther));
    }
    DATAMUNGE_TRY(admit(ev));
    DATAMUNGE_TRY(record(ev, DATAMUNGE_GEOMETRY_JARVIS_SELECT, step, current, next, 0, next, 0, false));
    if (next == 0) break;
    current = next;
  }
  return DATAMUNGE_OK;
}

static datamunge_status execute(const datamunge_geometry_Point2D* points, size_t count, int capture, rec* pts,
                                rec* tmp, event_buf* ev, datamunge_geometry_JarvisTrace* t) {
  datamunge_geometry_JarvisWork* w = &t->work;
  for (size_t i = 0; i < count; ++i) {
    pts[i].point = points[i];
    pts[i].input_index = i;
  }
  lex_ctx c = {&w->sort_comparisons, DATAMUNGE_OK};
  merge_sort(pts, tmp, count, &c);
  DATAMUNGE_TRY(c.status);
  size_t n = 0;
  if (count) {
    for (size_t first = 1; first < count; ++first) {
      DATAMUNGE_TRY(increment(&w->duplicate_comparisons));
      if (!datamunge_geometry_Point2D_equal(pts[n].point, pts[first].point)) pts[++n] = pts[first];
    }
    ++n;
  }
  w->distinct_points = n;
  if (n) {
    t->hull = (datamunge_geometry_Point2D*)datamunge_alloc(n * sizeof *t->hull);
    t->input_indices = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!t->hull || !t->input_indices) return oom();
  }
  if (n < 3) {
    for (size_t i = 0; i < n; ++i) {
      t->hull[i] = pts[i].point;
      t->input_indices[i] = pts[i].input_index;
    }
    t->hull_count = n;
  } else {
    DATAMUNGE_TRY(wrap(pts, n, ev, t));
  }
  if (capture && n) {
    t->sorted = (rec*)datamunge_alloc(n * sizeof(rec));
    if (!t->sorted) return oom();
    memcpy(t->sorted, pts, n * sizeof(rec));
    t->sorted_count = n;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_jarvis_march_run(const datamunge_geometry_Point2D* points, size_t n,
                                                     const datamunge_geometry_ConvexHullOptions* options, int capture,
                                                     datamunge_geometry_JarvisTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_geometry_ConvexHullOptions o = options ? *options : datamunge_geometry_ConvexHullOptions_default();
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis finite points required");
  if (o.max_points && n > o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis complete point cap");
  datamunge_geometry_JarvisTrace t;
  memset(&t, 0, sizeof t);
  t.work.input_points = n;
  rec* pts = NULL;
  event_buf ev = {NULL, 0, 0, o.max_events, capture != 0};
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    if (n > SIZE_MAX / (2 * sizeof(rec))) return oom();
    pts = (rec*)datamunge_alloc(2 * n * sizeof(rec));
    if (!pts) st = oom();
  }
  if (st == DATAMUNGE_OK) st = execute(points, n, capture, pts, pts ? pts + n : NULL, &ev, &t);
  datamunge_free(pts);
  t.events = ev.data;
  t.event_count = ev.size;
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_JarvisTrace_free(&t);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_jarvis_march_counted(const datamunge_geometry_Point2D* points, size_t n,
                                                         long long* orientation_tests,
                                                         datamunge_geometry_JarvisTrace* out) {
  const datamunge_geometry_ConvexHullOptions o = {0, 0};
  DATAMUNGE_TRY(datamunge_geometry_jarvis_march_run(points, n, &o, 0, out));
  const size_t k = out->work.orientation_tests;
  if (k > (size_t)LLONG_MAX || *orientation_tests > LLONG_MAX - (long long)k) {
    datamunge_geometry_JarvisTrace_free(out);
    return datamunge_error(DATAMUNGE_OVERFLOW, "Jarvis accumulating counter overflow");
  }
  *orientation_tests += (long long)k;
  return DATAMUNGE_OK;
}
