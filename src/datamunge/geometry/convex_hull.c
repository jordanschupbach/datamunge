/** @file convex_hull.c
 *  @brief Single exact-sign Andrew kernel with counted work and optional stack events. */
#include <datamunge/geometry/convex_hull.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_geometry_ConvexHullOptions datamunge_geometry_ConvexHullOptions_default(void) {
  datamunge_geometry_ConvexHullOptions o;
  o.max_points = 1000000;
  o.max_events = 1000000;
  return o;
}

void datamunge_geometry_ConvexHullTrace_free(datamunge_geometry_ConvexHullTrace* t) {
  if (!t) return;
  datamunge_free(t->hull);
  datamunge_free(t->input_indices);
  datamunge_free(t->sorted);
  datamunge_free(t->events);
  datamunge_free(t->lower);
  datamunge_free(t->upper);
  memset(t, 0, sizeof *t);
}

/** @brief Increments a counter without wrapping. */
static datamunge_status hull_tick(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "convex hull: counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

/** @brief Strict (x, y, input index) order, counted. */
static datamunge_status hull_less(const datamunge_geometry_HullIndexedPoint* a,
                                  const datamunge_geometry_HullIndexedPoint* b, size_t* counter, int* out) {
  DATAMUNGE_TRY(hull_tick(counter));
  if (a->point.x != b->point.x)
    *out = a->point.x < b->point.x;
  else if (a->point.y != b->point.y)
    *out = a->point.y < b->point.y;
  else
    *out = a->input_index < b->input_index;
  return DATAMUNGE_OK;
}

/** @brief Top-down merge sort of v[lo, hi) using tmp. */
static datamunge_status hull_merge_sort(datamunge_geometry_HullIndexedPoint* v, datamunge_geometry_HullIndexedPoint* tmp,
                                        size_t lo, size_t hi, size_t* counter) {
  if (hi - lo < 2) return DATAMUNGE_OK;
  const size_t mid = lo + (hi - lo) / 2;
  DATAMUNGE_TRY(hull_merge_sort(v, tmp, lo, mid, counter));
  DATAMUNGE_TRY(hull_merge_sort(v, tmp, mid, hi, counter));
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    int less = 0;
    DATAMUNGE_TRY(hull_less(&v[j], &v[i], counter, &less));
    tmp[k++] = less ? v[j++] : v[i++];
  }
  while (i < mid) tmp[k++] = v[i++];
  while (j < hi) tmp[k++] = v[j++];
  memcpy(v + lo, tmp + lo, (hi - lo) * sizeof *v);
  return DATAMUNGE_OK;
}

/** @brief Kernel state shared by the two scans. */
typedef struct hull_state {
  datamunge_geometry_ConvexHullTrace* out; /**< Result being built. */
  int record;                              /**< Keep events. */
  size_t max_events;                       /**< Event cap (0 disables). */
  size_t event_capacity;                   /**< Allocated events. */
} hull_state;

/** @brief Appends one event in record mode. */
static datamunge_status hull_emit(hull_state* st, datamunge_geometry_HullPass pass, datamunge_geometry_HullAction action,
                                  size_t candidate, size_t point, size_t a, size_t b, int turn, size_t stack_size) {
  if (!st->record) return DATAMUNGE_OK;
  datamunge_geometry_ConvexHullTrace* t = st->out;
  if (st->max_events && t->event_count >= st->max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "convex hull: actual event cap");
  if (t->event_count == st->event_capacity) {
    const size_t cap = st->event_capacity ? st->event_capacity * 2 : 16;
    if (cap > SIZE_MAX / sizeof *t->events) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
    datamunge_geometry_HullEvent* e =
        (datamunge_geometry_HullEvent*)datamunge_realloc(t->events, cap * sizeof *t->events);
    if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
    t->events = e;
    st->event_capacity = cap;
  }
  datamunge_geometry_HullEvent* e = &t->events[t->event_count++];
  e->pass = pass;
  e->action = action;
  e->candidate = candidate;
  e->point = point;
  e->a = a;
  e->b = b;
  e->turn = turn;
  e->stack_size = stack_size;
  return DATAMUNGE_OK;
}

/** @brief Builds one chain into @p stack (capacity n); every candidate is pushed once. */
static datamunge_status hull_scan(hull_state* st, datamunge_geometry_HullPass pass, size_t* stack, size_t* size) {
  datamunge_geometry_ConvexHullTrace* t = st->out;
  datamunge_geometry_ConvexHullWork* w = &t->work;
  const size_t n = t->sorted_count;
  size_t m = 0;
  for (size_t step = 0; step < n; ++step) {
    const size_t candidate = pass == DATAMUNGE_GEOMETRY_HULL_LOWER ? step : n - 1 - step;
    while (m >= 2) {
      const size_t a = stack[m - 2], b = stack[m - 1];
      DATAMUNGE_TRY(hull_tick(&w->orientation_tests));
      int sign = 0;
      DATAMUNGE_TRY(datamunge_geometry_orientation_sign(t->sorted[a].point, t->sorted[b].point,
                                                        t->sorted[candidate].point, &sign));
      DATAMUNGE_TRY(hull_emit(st, pass, DATAMUNGE_GEOMETRY_HULL_TEST, candidate, candidate, a, b, sign, m));
      if (sign > 0) break;
      --m;
      DATAMUNGE_TRY(hull_tick(&w->pops));
      DATAMUNGE_TRY(hull_emit(st, pass, DATAMUNGE_GEOMETRY_HULL_POP, candidate, b, 0, 0, 0, m));
    }
    stack[m++] = candidate;
    DATAMUNGE_TRY(hull_tick(&w->pushes));
    if (w->max_stack < m) w->max_stack = m;
    DATAMUNGE_TRY(hull_emit(st, pass, DATAMUNGE_GEOMETRY_HULL_PUSH, candidate, candidate, 0, 0, 0, m));
  }
  *size = m;
  return DATAMUNGE_OK;
}

/** @brief The kernel; on failure the caller frees @p t. */
static datamunge_status hull_run(const datamunge_geometry_Point2D* points, size_t n,
                                 datamunge_geometry_ConvexHullOptions o, int record,
                                 datamunge_geometry_ConvexHullTrace* t) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convex hull: nonfinite coordinate");
  if (o.max_points && n > o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "convex hull: complete point cap");
  datamunge_geometry_ConvexHullWork* w = &t->work;
  w->input_points = n;
  if (n) {
    t->sorted = (datamunge_geometry_HullIndexedPoint*)datamunge_calloc(n, sizeof *t->sorted);
    if (!t->sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
    for (size_t i = 0; i < n; ++i) {
      t->sorted[i].point = points[i];
      t->sorted[i].input_index = i;
    }
    datamunge_geometry_HullIndexedPoint* tmp =
        (datamunge_geometry_HullIndexedPoint*)datamunge_calloc(n, sizeof *tmp);
    if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
    const datamunge_status s = hull_merge_sort(t->sorted, tmp, 0, n, &w->sort_comparisons);
    datamunge_free(tmp);
    DATAMUNGE_TRY(s);
    /* std::unique: n - 1 adjacent tests against the last kept record. */
    size_t kept = 1;
    for (size_t i = 1; i < n; ++i) {
      DATAMUNGE_TRY(hull_tick(&w->duplicate_comparisons));
      if (!datamunge_geometry_Point2D_equal(t->sorted[kept - 1].point, t->sorted[i].point))
        t->sorted[kept++] = t->sorted[i];
    }
    t->sorted_count = kept;
  }
  const size_t m = t->sorted_count;
  w->distinct_points = m;
  if (m < 2) {
    if (m) {
      t->hull = (datamunge_geometry_Point2D*)datamunge_alloc(sizeof *t->hull);
      t->input_indices = (size_t*)datamunge_alloc(sizeof *t->input_indices);
      if (!t->hull || !t->input_indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
      t->hull[0] = t->sorted[0].point;
      t->input_indices[0] = t->sorted[0].input_index;
      t->hull_count = 1;
    }
    return DATAMUNGE_OK;
  }
  t->lower = (size_t*)datamunge_calloc(m, sizeof(size_t));
  t->upper = (size_t*)datamunge_calloc(m, sizeof(size_t));
  if (!t->lower || !t->upper) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
  hull_state st;
  st.out = t;
  st.record = record;
  st.max_events = o.max_events;
  st.event_capacity = 0;
  DATAMUNGE_TRY(hull_scan(&st, DATAMUNGE_GEOMETRY_HULL_LOWER, t->lower, &t->lower_count));
  DATAMUNGE_TRY(hull_scan(&st, DATAMUNGE_GEOMETRY_HULL_UPPER, t->upper, &t->upper_count));
  const size_t h = (t->lower_count - 1) + (t->upper_count - 1);
  t->hull = (datamunge_geometry_Point2D*)datamunge_calloc(h ? h : 1, sizeof *t->hull);
  t->input_indices = (size_t*)datamunge_calloc(h ? h : 1, sizeof(size_t));
  if (!t->hull || !t->input_indices) return datamunge_error(DATAMUNGE_NO_MEMORY, "convex hull: out of memory");
  for (int c = 0; c < 2; ++c) {
    const size_t* chain = c ? t->upper : t->lower;
    const size_t size = c ? t->upper_count : t->lower_count;
    for (size_t k = 0; k + 1 < size; ++k) {
      const datamunge_geometry_HullIndexedPoint* p = &t->sorted[chain[k]];
      t->hull[t->hull_count] = p->point;
      t->input_indices[t->hull_count++] = p->input_index;
    }
  }
  if (!record) {
    datamunge_free(t->lower);
    datamunge_free(t->upper);
    t->lower = t->upper = NULL;
    t->lower_count = t->upper_count = 0;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_convex_hull_run(const datamunge_geometry_Point2D* points, size_t n,
                                                    const datamunge_geometry_ConvexHullOptions* options, int record,
                                                    datamunge_geometry_ConvexHullTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_geometry_ConvexHullOptions o = options ? *options : datamunge_geometry_ConvexHullOptions_default();
  const datamunge_status s = hull_run(points, n, o, record, out);
  if (s != DATAMUNGE_OK) datamunge_geometry_ConvexHullTrace_free(out);
  return s;
}

datamunge_status datamunge_geometry_sample_gaussian_points(size_t count, uint32_t seed, size_t max_points,
                                                           datamunge_geometry_Point2D** out) {
  *out = NULL;
  if (max_points && count > max_points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "normal points: complete count cap");
  if (!count) return DATAMUNGE_OK;
  datamunge_geometry_Point2D* p = (datamunge_geometry_Point2D*)datamunge_calloc(count, sizeof *p);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "normal points: out of memory");
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&engine);
  for (size_t i = 0; i < count; ++i) {
    double x = 0, y = 0;
    datamunge_status s = datamunge_random_normal(&source, &x);
    if (s == DATAMUNGE_OK) s = datamunge_random_normal(&source, &y);
    if (s == DATAMUNGE_OK && (!isfinite(x) || !isfinite(y)))
      s = datamunge_error(DATAMUNGE_OVERFLOW, "normal points: nonfinite draw");
    if (s != DATAMUNGE_OK) {
      datamunge_free(p);
      return s;
    }
    p[i].x = x;
    p[i].y = y;
  }
  *out = p;
  return DATAMUNGE_OK;
}
