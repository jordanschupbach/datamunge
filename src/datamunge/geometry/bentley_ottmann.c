/** @file bentley_ottmann.c
 *  @brief Bentley-Ottmann sweep with a sorted-array status and pinned crossing reinsertion. */
#include <datamunge/geometry/bentley_ottmann.h>

#include <datamunge/base/alloc.h>

#include "../base/u64map.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_geometry_Point2D bo_pt;
typedef datamunge_geometry_Segment bo_seg;

bool datamunge_geometry_proper_intersection(bo_pt A, bo_pt B, bo_pt C, bo_pt D, bo_pt* out) {
  const double d1 = datamunge_geometry_cross(C, D, A), d2 = datamunge_geometry_cross(C, D, B),
               d3 = datamunge_geometry_cross(A, B, C), d4 = datamunge_geometry_cross(A, B, D);
  if (((d1 > 0 && d2 < 0) || (d1 < 0 && d2 > 0)) && ((d3 > 0 && d4 < 0) || (d3 < 0 && d4 > 0))) {
    const double t = d1 / (d1 - d2);
    out->x = A.x + t * (B.x - A.x);
    out->y = A.y + t * (B.y - A.y);
    return true;
  }
  return false;
}

void datamunge_geometry_SweepResult_free(datamunge_geometry_SweepResult* result) {
  if (!result) return;
  datamunge_free(result->intersections);
  memset(result, 0, sizeof *result);
}

typedef struct bo_event {
  double x, y;
  int type; /* 0 left end, 1 crossing, 2 right end */
  int s, t;
} bo_event;

/* a pops before b: smaller (x, type, y), ties by (s, t). */
static int bo_first(const bo_event* a, const bo_event* b) {
  if (a->x != b->x) return a->x < b->x;
  if (a->type != b->type) return a->type < b->type;
  if (a->y != b->y) return a->y < b->y;
  if (a->s != b->s) return a->s < b->s;
  return a->t < b->t;
}

typedef struct bo_state {
  bo_seg* segs;
  int n;
  bo_event* heap;
  size_t hn, hcap;
  int* status; /* sorted active segments */
  size_t sn;
  size_t* pos; /* position of each active segment, SIZE_MAX if inactive */
  char* pinned;
  double pin_y;
  double sweep_x;
  datamunge_u64map scheduled, reported;
  datamunge_geometry_SweepResult* out;
  size_t out_cap;
} bo_state;

static datamunge_status bo_push(bo_state* st, bo_event e) {
  if (st->hn == st->hcap) {
    const size_t c = st->hcap ? st->hcap * 2 : 64;
    bo_event* g = (bo_event*)datamunge_realloc(st->heap, c * sizeof *g);
    if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "bentley_ottmann: out of memory");
    st->heap = g;
    st->hcap = c;
  }
  size_t i = st->hn++;
  st->heap[i] = e;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!bo_first(&st->heap[i], &st->heap[p])) break;
    const bo_event t = st->heap[i];
    st->heap[i] = st->heap[p];
    st->heap[p] = t;
    i = p;
  }
  return DATAMUNGE_OK;
}

static bo_event bo_pop(bo_state* st) {
  const bo_event top = st->heap[0];
  st->heap[0] = st->heap[--st->hn];
  size_t i = 0;
  for (;;) {
    const size_t l = 2 * i + 1;
    size_t s = i;
    if (l < st->hn && bo_first(&st->heap[l], &st->heap[s])) s = l;
    if (l + 1 < st->hn && bo_first(&st->heap[l + 1], &st->heap[s])) s = l + 1;
    if (s == i) break;
    const bo_event t = st->heap[i];
    st->heap[i] = st->heap[s];
    st->heap[s] = t;
    i = s;
  }
  return top;
}

static double bo_height(const bo_state* st, int i) {
  if (st->pinned[i]) return st->pin_y;
  const bo_seg* s = &st->segs[i];
  if (st->sweep_x == s->a.x) return s->a.y;
  const double t = (st->sweep_x - s->a.x) / (s->b.x - s->a.x);
  return s->a.y + t * (s->b.y - s->a.y);
}

static double bo_slope(const bo_state* st, int i) {
  return (st->segs[i].b.y - st->segs[i].a.y) / (st->segs[i].b.x - st->segs[i].a.x);
}

static int bo_below(const bo_state* st, int i, int j) {
  if (i == j) return 0;
  const double hi = bo_height(st, i), hj = bo_height(st, j);
  const double tol = 1e-12 * (1.0 + fabs(hi) + fabs(hj));
  if (fabs(hi - hj) > tol) return hi < hj;
  const double si = bo_slope(st, i), sj = bo_slope(st, j);
  if (si != sj) return si < sj;
  return i < j;
}

static void bo_insert(bo_state* st, int s) {
  size_t lo = 0, hi = st->sn;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (bo_below(st, st->status[mid], s))
      lo = mid + 1;
    else
      hi = mid;
  }
  memmove(st->status + lo + 1, st->status + lo, (st->sn - lo) * sizeof(int));
  st->status[lo] = s;
  ++st->sn;
  for (size_t k = lo; k < st->sn; ++k) st->pos[st->status[k]] = k;
}

static void bo_erase(bo_state* st, int s) {
  const size_t p = st->pos[s];
  memmove(st->status + p, st->status + p + 1, (st->sn - p - 1) * sizeof(int));
  --st->sn;
  st->pos[s] = SIZE_MAX;
  for (size_t k = p; k < st->sn; ++k) st->pos[st->status[k]] = k;
}

static int bo_prev(const bo_state* st, int s) { return st->pos[s] == 0 ? -1 : st->status[st->pos[s] - 1]; }

static int bo_next(const bo_state* st, int s) { return st->pos[s] + 1 >= st->sn ? -1 : st->status[st->pos[s] + 1]; }

static uint64_t bo_key(int a, int b) { return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b; }

static int bo_has(const datamunge_u64map* m, int a, int b) {
  size_t v = 0;
  return datamunge_u64map_find(m, bo_key(a, b), &v);
}

static datamunge_status bo_add(datamunge_u64map* m, int a, int b) {
  size_t v = 0;
  int ins = 0;
  return datamunge_u64map_emplace(m, bo_key(a, b), 0, &v, &ins);
}

static datamunge_status bo_report(bo_state* st, bo_pt p, int a, int b) {
  datamunge_geometry_SweepResult* o = st->out;
  if (o->intersection_count == st->out_cap) {
    const size_t c = st->out_cap ? st->out_cap * 2 : 16;
    datamunge_geometry_SegmentIntersection* g =
        (datamunge_geometry_SegmentIntersection*)datamunge_realloc(o->intersections, c * sizeof *g);
    if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "bentley_ottmann: out of memory");
    o->intersections = g;
    st->out_cap = c;
  }
  o->intersections[o->intersection_count].point = p;
  o->intersections[o->intersection_count].first = a;
  o->intersections[o->intersection_count].second = b;
  ++o->intersection_count;
  return DATAMUNGE_OK;
}

static datamunge_status bo_check(bo_state* st, int a, int b) {
  if (a < 0 || b < 0) return DATAMUNGE_OK;
  const int lo = b < a ? b : a, hi = a < b ? b : a;
  if (bo_has(&st->scheduled, lo, hi)) return DATAMUNGE_OK;
  ++st->out->intersection_tests;
  bo_pt p;
  if (datamunge_geometry_proper_intersection(st->segs[a].a, st->segs[a].b, st->segs[b].a, st->segs[b].b, &p) &&
      p.x >= st->sweep_x) {
    DATAMUNGE_TRY(bo_add(&st->scheduled, lo, hi));
    const bo_event e = {p.x, p.y, 1, lo, hi};
    DATAMUNGE_TRY(bo_push(st, e));
  }
  return DATAMUNGE_OK;
}

static int bo_through(const bo_state* st, int s, const bo_event* e, double tol) {
  return fabs(bo_height(st, s) - e->y) <= tol || s == e->s || s == e->t;
}

static datamunge_status bo_crossing(bo_state* st, const bo_event* e, int* block) {
  if (bo_has(&st->reported, e->s, e->t)) {
    --st->out->events;
    return DATAMUNGE_OK;
  }
  /* The C++ original requires e.s to be active; fall back to e.t, else drop the event. */
  int anchor = e->s;
  if (st->pos[anchor] == SIZE_MAX) anchor = e->t;
  if (st->pos[anchor] == SIZE_MAX) return DATAMUNGE_OK;
  const double tol = 1e-10 * (1.0 + fabs(e->y));
  size_t lo = st->pos[anchor], hi = st->pos[anchor];
  while (lo > 0 && bo_through(st, st->status[lo - 1], e, tol)) --lo;
  while (hi + 1 < st->sn && bo_through(st, st->status[hi + 1], e, tol)) ++hi;
  const size_t nb = hi - lo + 1;
  memcpy(block, st->status + lo, nb * sizeof(int));
  for (size_t a = 0; a < nb; ++a)
    for (size_t b = a + 1; b < nb; ++b) {
      const int k1 = block[b] < block[a] ? block[b] : block[a], k2 = block[a] < block[b] ? block[b] : block[a];
      if (bo_has(&st->reported, k1, k2)) continue;
      if (k1 == e->s && k2 == e->t) {
        DATAMUNGE_TRY(bo_add(&st->reported, k1, k2));
        const bo_pt p = {e->x, e->y};
        DATAMUNGE_TRY(bo_report(st, p, e->s, e->t));
        continue;
      }
      ++st->out->intersection_tests;
      bo_pt p;
      if (!datamunge_geometry_proper_intersection(st->segs[k1].a, st->segs[k1].b, st->segs[k2].a, st->segs[k2].b, &p))
        continue;
      DATAMUNGE_TRY(bo_add(&st->reported, k1, k2));
      DATAMUNGE_TRY(bo_add(&st->scheduled, k1, k2));
      DATAMUNGE_TRY(bo_report(st, p, k1, k2));
    }
  for (size_t k = 0; k < nb; ++k) bo_erase(st, block[k]);
  st->pin_y = e->y;
  for (size_t k = 0; k < nb; ++k) st->pinned[block[k]] = 1;
  for (size_t k = 0; k < nb; ++k) bo_insert(st, block[k]);
  int first = block[0], last = block[0];
  for (size_t k = 0; k < nb; ++k) {
    if (bo_below(st, block[k], first)) first = block[k];
    if (bo_below(st, last, block[k])) last = block[k];
  }
  for (size_t k = 0; k < nb; ++k) st->pinned[block[k]] = 0;
  DATAMUNGE_TRY(bo_check(st, first, bo_prev(st, first)));
  DATAMUNGE_TRY(bo_check(st, last, bo_next(st, last)));
  return DATAMUNGE_OK;
}

static datamunge_status bo_run(bo_state* st, int* block) {
  for (int i = 0; i < st->n; ++i) {
    const bo_event l = {st->segs[i].a.x, st->segs[i].a.y, 0, i, -1};
    const bo_event r = {st->segs[i].b.x, st->segs[i].b.y, 2, i, -1};
    DATAMUNGE_TRY(bo_push(st, l));
    DATAMUNGE_TRY(bo_push(st, r));
  }
  while (st->hn) {
    const bo_event e = bo_pop(st);
    ++st->out->events;
    st->sweep_x = e.x;
    if (e.type == 0) {
      bo_insert(st, e.s);
      st->out->max_status = st->out->max_status < st->sn ? st->sn : st->out->max_status;
      DATAMUNGE_TRY(bo_check(st, e.s, bo_prev(st, e.s)));
      DATAMUNGE_TRY(bo_check(st, e.s, bo_next(st, e.s)));
    } else if (e.type == 2) {
      if (st->pos[e.s] == SIZE_MAX) continue; /* not active (cannot happen for consistent orders) */
      const int lo = bo_prev(st, e.s), hi = bo_next(st, e.s);
      bo_erase(st, e.s);
      DATAMUNGE_TRY(bo_check(st, lo, hi));
    } else {
      DATAMUNGE_TRY(bo_crossing(st, &e, block));
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_bentley_ottmann_sweep(const datamunge_geometry_Segment* segments, size_t n,
                                                          datamunge_geometry_SweepResult* out) {
  memset(out, 0, sizeof *out);
  bo_state st;
  memset(&st, 0, sizeof st);
  st.n = (int)n;
  st.out = out;
  st.sweep_x = -INFINITY;
  datamunge_u64map_init(&st.scheduled);
  datamunge_u64map_init(&st.reported);
  const size_t m = n ? n : 1;
  st.segs = (bo_seg*)datamunge_calloc(m, sizeof(bo_seg));
  st.status = (int*)datamunge_calloc(m, sizeof(int));
  st.pos = (size_t*)datamunge_calloc(m, sizeof(size_t));
  st.pinned = (char*)datamunge_calloc(m, 1);
  int* block = (int*)datamunge_calloc(m, sizeof(int));
  datamunge_status rc = DATAMUNGE_OK;
  if (!st.segs || !st.status || !st.pos || !st.pinned || !block)
    rc = datamunge_error(DATAMUNGE_NO_MEMORY, "bentley_ottmann: out of memory");
  if (rc == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      bo_seg s = segments[i];
      if (s.b.x < s.a.x || (s.b.x == s.a.x && s.b.y < s.a.y)) {
        const bo_pt t = s.a;
        s.a = s.b;
        s.b = t;
      }
      st.segs[i] = s;
      st.pos[i] = SIZE_MAX;
    }
    rc = bo_run(&st, block);
  }
  datamunge_free(st.segs);
  datamunge_free(st.heap);
  datamunge_free(st.status);
  datamunge_free(st.pos);
  datamunge_free(st.pinned);
  datamunge_free(block);
  datamunge_u64map_free(&st.scheduled);
  datamunge_u64map_free(&st.reported);
  if (rc != DATAMUNGE_OK) datamunge_geometry_SweepResult_free(out);
  return rc;
}

datamunge_status datamunge_geometry_segment_intersections_brute(const datamunge_geometry_Segment* segments, size_t n,
                                                                datamunge_geometry_SegmentIntersection** out,
                                                                size_t* count) {
  *out = NULL;
  *count = 0;
  datamunge_geometry_SegmentIntersection* v = NULL;
  size_t k = 0, cap = 0;
  const int cnt = (int)n;
  for (int i = 0; i < cnt; ++i)
    for (int j = i + 1; j < cnt; ++j) {
      bo_pt p;
      if (!datamunge_geometry_proper_intersection(segments[i].a, segments[i].b, segments[j].a, segments[j].b, &p))
        continue;
      if (k == cap) {
        const size_t c = cap ? cap * 2 : 16;
        datamunge_geometry_SegmentIntersection* g =
            (datamunge_geometry_SegmentIntersection*)datamunge_realloc(v, c * sizeof *g);
        if (!g) {
          datamunge_free(v);
          return datamunge_error(DATAMUNGE_NO_MEMORY, "segment_intersections_brute: out of memory");
        }
        v = g;
        cap = c;
      }
      v[k].point = p;
      v[k].first = i;
      v[k].second = j;
      ++k;
    }
  *out = v;
  *count = k;
  return DATAMUNGE_OK;
}

/* Rescale to [0, 1] by the first smallest and last largest values (std::ranges::minmax). */
static void bo_rescale(const double* v, size_t n, double* out) {
  if (!n) return;
  double lo = v[0], hi = v[0];
  for (size_t i = 1; i < n; ++i) {
    if (v[i] < lo) lo = v[i];
    if (!(v[i] < hi)) hi = v[i];
  }
  for (size_t i = 0; i < n; ++i) out[i] = 0.5;
  if (hi > lo)
    for (size_t i = 0; i < n; ++i) out[i] = (v[i] - lo) / (hi - lo);
}

datamunge_status datamunge_geometry_parallel_coordinate_segments(const double* left, size_t left_count,
                                                                 const double* right, size_t right_count,
                                                                 double tie_break, datamunge_geometry_Segment** out) {
  *out = NULL;
  if (left_count != right_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "parallel_coordinate_segments: lengths differ");
  const size_t n = left_count, m = n ? n : 1;
  double* u = (double*)datamunge_calloc(m, sizeof(double));
  double* v = (double*)datamunge_calloc(m, sizeof(double));
  bo_seg* segs = (bo_seg*)datamunge_calloc(m, sizeof(bo_seg));
  if (!u || !v || !segs) {
    datamunge_free(u);
    datamunge_free(v);
    datamunge_free(segs);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "parallel_coordinate_segments: out of memory");
  }
  bo_rescale(left, n, u);
  bo_rescale(right, n, v);
  for (size_t i = 0; i < n; ++i) {
    const double offset = tie_break * (double)i;
    segs[i].a.x = 0.0;
    segs[i].a.y = u[i] + offset;
    segs[i].b.x = 1.0;
    segs[i].b.y = v[i] + offset;
  }
  datamunge_free(u);
  datamunge_free(v);
  *out = segs;
  return DATAMUNGE_OK;
}
