/** @file quickhull.c
 *  @brief One iterative exact-predicate planar Quickhull producer. */
#include <datamunge/geometry/quickhull.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_geometry_QuickhullOptions datamunge_geometry_QuickhullOptions_default(void) {
  datamunge_geometry_QuickhullOptions o;
  o.max_points = 1000000;
  o.max_predicates = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Releases the arrays of one step. */
static void qh_step_free(datamunge_geometry_QuickhullStep* s) {
  datamunge_free(s->candidates);
  datamunge_free(s->left);
  datamunge_free(s->right);
}

void datamunge_geometry_QuickhullResult_free(datamunge_geometry_QuickhullResult* r) {
  if (!r) return;
  for (size_t i = 0; i < r->step_count; ++i) qh_step_free(&r->steps[i]);
  datamunge_free(r->steps);
  datamunge_free(r->hull);
  datamunge_free(r->points);
  memset(r, 0, sizeof *r);
}

/** @brief Growable index list. */
typedef struct qh_list {
  size_t* data; /**< Elements. */
  size_t size;  /**< Used. */
  size_t cap;   /**< Allocated. */
} qh_list;

/** @brief Appends @p v. */
static datamunge_status qh_push(qh_list* l, size_t v) {
  if (l->size == l->cap) {
    const size_t cap = l->cap ? l->cap * 2 : 8;
    size_t* d = (size_t*)datamunge_realloc(l->data, cap * sizeof *d);
    if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
    l->data = d;
    l->cap = cap;
  }
  l->data[l->size++] = v;
  return DATAMUNGE_OK;
}

/** @brief Copy of the used part of @p l (NULL when empty). */
static datamunge_status qh_copy(const qh_list* l, size_t** out) {
  *out = NULL;
  if (!l->size) return DATAMUNGE_OK;
  *out = (size_t*)datamunge_alloc(l->size * sizeof(size_t));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
  memcpy(*out, l->data, l->size * sizeof(size_t));
  return DATAMUNGE_OK;
}

/** @brief Pending baseline subproblem, or one vertex emission. */
typedef struct qh_task {
  size_t a;           /**< Baseline start or vertex to emit. */
  size_t b;           /**< Baseline end. */
  qh_list candidates; /**< Owned strict-left subset. */
  int emit;           /**< Emit a vertex. */
} qh_task;

/** @brief Producer state. */
typedef struct qh_state {
  datamunge_geometry_QuickhullResult* r;   /**< Result. */
  datamunge_geometry_QuickhullOptions o;   /**< Policies. */
  qh_task* pending;                        /**< Task stack. */
  size_t pending_size;                     /**< Used. */
  size_t pending_cap;                      /**< Allocated. */
  size_t hull_cap;                         /**< Allocated hull. */
  size_t step_cap;                         /**< Allocated steps. */
} qh_state;

/** @brief Admits one predicate. */
static datamunge_status qh_tick(qh_state* st, size_t* count) {
  if (st->r->predicates == SIZE_MAX || (st->o.max_predicates && st->r->predicates >= st->o.max_predicates))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickhull: predicate policy");
  ++st->r->predicates;
  ++*count;
  return DATAMUNGE_OK;
}

/** @brief Counted exact orientation of table points. */
static datamunge_status qh_orient(qh_state* st, size_t a, size_t b, size_t c, int* out) {
  DATAMUNGE_TRY(qh_tick(st, &st->r->orientation_tests));
  const datamunge_geometry_Point2D* p = st->r->points;
  return datamunge_geometry_orientation_sign(p[a], p[b], p[c], out);
}

/** @brief Pushes a task, taking ownership of @p candidates on success (left untouched on failure). */
static datamunge_status qh_push_task(qh_state* st, size_t a, size_t b, qh_list* candidates, int emit) {
  if (st->pending_size == st->pending_cap) {
    const size_t cap = st->pending_cap ? st->pending_cap * 2 : 16;
    qh_task* t = (qh_task*)datamunge_realloc(st->pending, cap * sizeof *t);
    if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
    st->pending = t;
    st->pending_cap = cap;
  }
  qh_task* t = &st->pending[st->pending_size++];
  t->a = a;
  t->b = b;
  t->emit = emit;
  if (candidates) {
    t->candidates = *candidates;
    memset(candidates, 0, sizeof *candidates);
  } else {
    memset(&t->candidates, 0, sizeof t->candidates);
  }
  return DATAMUNGE_OK;
}

/** @brief Appends one hull vertex. */
static datamunge_status qh_emit(qh_state* st, datamunge_geometry_Point2D p) {
  datamunge_geometry_QuickhullResult* r = st->r;
  if (r->hull_count == st->hull_cap) {
    const size_t cap = st->hull_cap ? st->hull_cap * 2 : 8;
    datamunge_geometry_Point2D* h = (datamunge_geometry_Point2D*)datamunge_realloc(r->hull, cap * sizeof *h);
    if (!h) return datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
    r->hull = h;
    st->hull_cap = cap;
  }
  r->hull[r->hull_count++] = p;
  return DATAMUNGE_OK;
}

/** @brief Lexicographic (x, y) order. */
static int qh_less(datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  return a.x < b.x || (a.x == b.x && a.y < b.y);
}

/** @brief Stable top-down merge sort of v[lo, hi). */
static void qh_sort(datamunge_geometry_Point2D* v, datamunge_geometry_Point2D* tmp, size_t lo, size_t hi) {
  if (hi - lo < 2) return;
  const size_t mid = lo + (hi - lo) / 2;
  qh_sort(v, tmp, lo, mid);
  qh_sort(v, tmp, mid, hi);
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) tmp[k++] = qh_less(v[j], v[i]) ? v[j++] : v[i++];
  while (i < mid) tmp[k++] = v[i++];
  while (j < hi) tmp[k++] = v[j++];
  memcpy(v + lo, tmp + lo, (hi - lo) * sizeof *v);
}

/** @brief Processes one split task (consumes its candidates). */
static datamunge_status qh_split(qh_state* st, qh_task* task, int capture, size_t* history) {
  datamunge_geometry_QuickhullResult* r = st->r;
  const datamunge_geometry_Point2D* pts = r->points;
  const size_t* c = task->candidates.data;
  const size_t m = task->candidates.size;
  size_t far = c[0];
  for (size_t j = 1; j < m; ++j) {
    const size_t i = c[j];
    DATAMUNGE_TRY(qh_tick(st, &r->area_comparisons));
    int sign = 0;
    DATAMUNGE_TRY(datamunge_geometry_cross_difference_sign(pts[task->a], pts[task->b], pts[i], pts[far], &sign));
    if (sign > 0) far = i;
  }
  qh_list left = {NULL, 0, 0}, right = {NULL, 0, 0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t k = 0; k < m && s == DATAMUNGE_OK; ++k) {
    const size_t i = c[k];
    int sign = 0;
    s = qh_orient(st, task->a, far, i, &sign);
    if (s != DATAMUNGE_OK) break;
    if (sign > 0) {
      s = qh_push(&left, i);
      continue;
    }
    s = qh_orient(st, far, task->b, i, &sign);
    if (s == DATAMUNGE_OK && sign > 0) s = qh_push(&right, i);
  }
  if (s == DATAMUNGE_OK && capture) {
    const size_t cost = 1 + m + left.size + right.size;
    const size_t cap = st->o.max_trace_entries;
    if (cost > SIZE_MAX - *history || (cap && (*history > cap || cost > cap - *history)))
      s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickhull: history policy");
    if (s == DATAMUNGE_OK) {
      *history += cost;
      if (r->step_count == st->step_cap) {
        const size_t ncap = st->step_cap ? st->step_cap * 2 : 8;
        datamunge_geometry_QuickhullStep* steps =
            (datamunge_geometry_QuickhullStep*)datamunge_realloc(r->steps, ncap * sizeof *steps);
        if (!steps)
          s = datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
        else {
          r->steps = steps;
          st->step_cap = ncap;
        }
      }
    }
    if (s == DATAMUNGE_OK) {
      datamunge_geometry_QuickhullStep* step = &r->steps[r->step_count];
      memset(step, 0, sizeof *step);
      step->a = task->a;
      step->b = task->b;
      step->farthest = far;
      s = qh_copy(&left, &step->left);
      if (s == DATAMUNGE_OK) s = qh_copy(&right, &step->right);
      if (s == DATAMUNGE_OK) s = qh_copy(&task->candidates, &step->candidates);
      step->left_count = left.size;
      step->right_count = right.size;
      step->candidate_count = m;
      if (s == DATAMUNGE_OK)
        ++r->step_count;
      else
        qh_step_free(step);
    }
  }
  if (s == DATAMUNGE_OK) s = qh_push_task(st, far, task->b, &right, 0);
  if (s == DATAMUNGE_OK) s = qh_push_task(st, far, 0, NULL, 1);
  if (s == DATAMUNGE_OK) s = qh_push_task(st, task->a, far, &left, 0);
  datamunge_free(left.data);
  datamunge_free(right.data);
  return s;
}

/** @brief The producer; the caller frees the result and pending tasks on failure. */
static datamunge_status qh_solve(qh_state* st, const datamunge_geometry_Point2D* in, size_t n0, int capture) {
  datamunge_geometry_QuickhullResult* r = st->r;
  if (st->o.max_points && n0 > st->o.max_points) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "quickhull: input policy");
  for (size_t i = 0; i < n0; ++i)
    if (!isfinite(in[i].x) || !isfinite(in[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quickhull: nonfinite coordinate");
  if (n0) {
    r->points = (datamunge_geometry_Point2D*)datamunge_alloc(n0 * sizeof *r->points);
    datamunge_geometry_Point2D* tmp = (datamunge_geometry_Point2D*)datamunge_alloc(n0 * sizeof *tmp);
    if (!r->points || !tmp) {
      datamunge_free(tmp);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "quickhull: out of memory");
    }
    memcpy(r->points, in, n0 * sizeof *in);
    qh_sort(r->points, tmp, 0, n0);
    datamunge_free(tmp);
    size_t kept = 1;
    for (size_t i = 1; i < n0; ++i)
      if (!datamunge_geometry_Point2D_equal(r->points[kept - 1], r->points[i])) r->points[kept++] = r->points[i];
    r->point_count = kept;
  }
  const size_t n = r->point_count;
  const datamunge_geometry_Point2D* pts = r->points;
  if (n < 3) {
    for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(qh_emit(st, pts[i]));
    return DATAMUNGE_OK;
  }
  qh_list above = {NULL, 0, 0}, below = {NULL, 0, 0};
  datamunge_status s = DATAMUNGE_OK;
  for (size_t i = 0; i < n && s == DATAMUNGE_OK; ++i) {
    int sign = 0;
    s = qh_orient(st, 0, n - 1, i, &sign);
    if (s == DATAMUNGE_OK && sign > 0) s = qh_push(&above, i);
    if (s == DATAMUNGE_OK && sign < 0) s = qh_push(&below, i);
  }
  if (s == DATAMUNGE_OK) s = qh_push_task(st, n - 1, 0, &below, 0);
  if (s == DATAMUNGE_OK) s = qh_push_task(st, n - 1, 0, NULL, 1);
  if (s == DATAMUNGE_OK) s = qh_push_task(st, 0, n - 1, &above, 0);
  datamunge_free(above.data);
  datamunge_free(below.data);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(qh_emit(st, pts[0]));
  size_t history = 0;
  while (st->pending_size) {
    qh_task task = st->pending[--st->pending_size];
    if (task.emit) {
      DATAMUNGE_TRY(qh_emit(st, pts[task.a]));
      continue;
    }
    if (!task.candidates.size) {
      datamunge_free(task.candidates.data);
      continue;
    }
    s = qh_split(st, &task, capture, &history);
    datamunge_free(task.candidates.data);
    DATAMUNGE_TRY(s);
  }
  if (r->hull_count > 2) {
    DATAMUNGE_TRY(qh_tick(st, &r->orientation_tests));
    int sign = 0;
    DATAMUNGE_TRY(datamunge_geometry_orientation_sign(r->hull[0], r->hull[1], r->hull[2], &sign));
    if (sign < 0)
      for (size_t i = 0, j = r->hull_count - 1; i < j; ++i, --j) {
        const datamunge_geometry_Point2D t = r->hull[i];
        r->hull[i] = r->hull[j];
        r->hull[j] = t;
      }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_quickhull_run(const datamunge_geometry_Point2D* points, size_t n,
                                                  const datamunge_geometry_QuickhullOptions* options, int capture,
                                                  datamunge_geometry_QuickhullResult* out) {
  memset(out, 0, sizeof *out);
  qh_state st;
  memset(&st, 0, sizeof st);
  st.r = out;
  st.o = options ? *options : datamunge_geometry_QuickhullOptions_default();
  const datamunge_status s = qh_solve(&st, points, n, capture);
  for (size_t i = 0; i < st.pending_size; ++i) datamunge_free(st.pending[i].candidates.data);
  datamunge_free(st.pending);
  if (s != DATAMUNGE_OK) datamunge_geometry_QuickhullResult_free(out);
  return s;
}
