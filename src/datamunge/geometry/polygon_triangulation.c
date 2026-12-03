/** @file polygon_triangulation.c
 *  @brief Simple-boundary validation and exact ear clipping (polygon_triangulation.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/geometry/polygon_triangulation.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

int datamunge_geometry_point_in_triangle(datamunge_geometry_Point2D p, datamunge_geometry_Point2D a,
                                         datamunge_geometry_Point2D b, datamunge_geometry_Point2D c) {
  const double d1      = datamunge_geometry_cross(a, b, p);
  const double d2      = datamunge_geometry_cross(b, c, p);
  const double d3      = datamunge_geometry_cross(c, a, p);
  const int    has_neg = (d1 < 0.0) || (d2 < 0.0) || (d3 < 0.0);
  const int    has_pos = (d1 > 0.0) || (d2 > 0.0) || (d3 > 0.0);
  return !(has_neg && has_pos);
}

datamunge_geometry_PolygonTriangulationOptions datamunge_geometry_PolygonTriangulationOptions_default(void) {
  datamunge_geometry_PolygonTriangulationOptions o;
  o.max_predicates    = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_geometry_PolygonTriangulationTrace_free(datamunge_geometry_PolygonTriangulationTrace* t) {
  if (!t) return;
  datamunge_free(t->triangles);
  datamunge_free(t->initial_ring);
  datamunge_free(t->candidate_log);
  datamunge_free(t->clips);
  datamunge_free(t->ring_pool);
  memset(t, 0, sizeof *t);
}

/** @brief Inclusive coordinate-box containment after a collinearity test. */
static int on_box(datamunge_geometry_Point2D p, datamunge_geometry_Point2D a, datamunge_geometry_Point2D b) {
  const double minx = b.x < a.x ? b.x : a.x, maxx = a.x < b.x ? b.x : a.x;
  const double miny = b.y < a.y ? b.y : a.y, maxy = a.y < b.y ? b.y : a.y;
  return p.x >= minx && p.x <= maxx && p.y >= miny && p.y <= maxy;
}

/** @brief Adds retained entries without wrap or policy overrun. */
static datamunge_status admit(size_t* n, size_t add, size_t cap) {
  if (add > (size_t)-1 - *n || (cap && (*n > cap || add > cap - *n)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "polygon triangulation history policy");
  *n += add;
  return DATAMUNGE_OK;
}

/** @brief Kernel state. */
typedef struct Ear {
  const datamunge_geometry_Point2D*              p;        /**< Vertices. */
  datamunge_geometry_PolygonTriangulationOptions o;        /**< Caps. */
  datamunge_geometry_PolygonTriangulationTrace*  t;        /**< Output. */
  size_t                                         tri_cap;  /**< Face storage. */
  size_t                                         cand_cap; /**< Candidate storage. */
  size_t                                         clip_cap; /**< Clip storage. */
  size_t                                         pool_n;   /**< Pool entries used. */
  size_t                                         pool_cap; /**< Pool storage. */
} Ear;

/** @brief Admits and performs one exact orientation predicate. */
static datamunge_status orient(Ear* e, size_t a, size_t b, size_t c, int* out) {
  if (e->t->orientations == (size_t)-1 || (e->o.max_predicates && e->t->orientations >= e->o.max_predicates))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "triangulation predicate policy");
  ++e->t->orientations;
  return datamunge_geometry_orientation_sign(e->p[a], e->p[b], e->p[c], out);
}

/** @brief Ensures room for one more @p size-byte item in (*items, count, *cap). */
static datamunge_status reserve_one(void** items, size_t count, size_t* cap, size_t size) {
  if (count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    void*        grown;
    if (next > (size_t)-1 / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
    grown = datamunge_realloc(*items, next * size);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
    *items = grown;
    *cap   = next;
  }
  return DATAMUNGE_OK;
}

/** @brief Appends face (a, b, c). */
static datamunge_status push_triangle(Ear* e, size_t a, size_t b, size_t c) {
  void* items = e->t->triangles;
  DATAMUNGE_TRY(reserve_one(&items, e->t->triangle_count, &e->tri_cap, sizeof *e->t->triangles));
  e->t->triangles                         = (datamunge_geometry_Triangle*)items;
  e->t->triangles[e->t->triangle_count].a = a;
  e->t->triangles[e->t->triangle_count].b = b;
  e->t->triangles[e->t->triangle_count].c = c;
  ++e->t->triangle_count;
  return DATAMUNGE_OK;
}

/** @brief Merge sort of vertex indices by (x, y) for duplicate detection. */
static void sort_indices(size_t* idx, size_t* tmp, size_t n, const datamunge_geometry_Point2D* p) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi  = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        const datamunge_geometry_Point2D a = p[idx[i]], b = p[idx[j]];
        const int                        less = b.x < a.x || (!(a.x < b.x) && b.y < a.y);
        tmp[k++]                              = less ? idx[j++] : idx[i++];
      }
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
    if (width > n / 2) break;
  }
}

/** @brief Validation and clipping; on error the caller frees the trace. */
static datamunge_status run(Ear* e, size_t n, int capture, size_t* ring) {
  const datamunge_geometry_Point2D* p        = e->p;
  datamunge_geometry_PolygonTriangulationTrace* t = e->t;
  size_t                            retained = 0, i, j, least, m;
  int                               winding;
  /* Simple boundary: adjacent edges. */
  for (i = 0; i < n; ++i) {
    const size_t prev = (i + n - 1) % n, next = (i + 1) % n;
    int          s;
    DATAMUNGE_TRY(orient(e, prev, i, next, &s));
    if (s == 0 && !on_box(p[i], p[prev], p[next]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangulation overlapping adjacent edges");
  }
  /* Nonadjacent edges. */
  for (i = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j) {
      const size_t in = (i + 1) % n, jn = (j + 1) % n;
      int          a, b, c, d;
      if (in == j || jn == i) continue;
      DATAMUNGE_TRY(orient(e, i, in, j, &a));
      DATAMUNGE_TRY(orient(e, i, in, jn, &b));
      DATAMUNGE_TRY(orient(e, j, jn, i, &c));
      DATAMUNGE_TRY(orient(e, j, jn, in, &d));
      if ((a * b < 0 && c * d < 0) || (a == 0 && on_box(p[j], p[i], p[in])) || (b == 0 && on_box(p[jn], p[i], p[in])) ||
          (c == 0 && on_box(p[i], p[j], p[jn])) || (d == 0 && on_box(p[in], p[j], p[jn])))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangulation self-intersection/touch");
    }
  least = 0;
  for (i = 1; i < n; ++i)
    if (p[i].x < p[least].x || (!(p[least].x < p[i].x) && p[i].y < p[least].y)) least = i;
  DATAMUNGE_TRY(orient(e, (least + n - 1) % n, least, (least + 1) % n, &winding));
  if (winding == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangulation zero-area boundary");
  for (i = 0; i < n; ++i) ring[i] = i;
  if (n > 3 && winding < 0) {
    for (i = 0; i < n; ++i) ring[i] = n - 1 - i;
    t->reversed = 1;
  }
  if (capture) {
    DATAMUNGE_TRY(admit(&retained, n, e->o.max_trace_entries));
    t->initial_ring = (size_t*)datamunge_alloc(n * sizeof *ring);
    if (!t->initial_ring) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
    memcpy(t->initial_ring, ring, n * sizeof *ring);
    t->initial_ring_count = n;
  }
  m = n;
  while (m > 3) {
    int clipped = 0;
    for (i = 0; i < m; ++i) {
      const size_t                            a = ring[(i + m - 1) % m], b = ring[i], c = ring[(i + 1) % m];
      datamunge_geometry_PolygonEarCandidate ec;
      size_t                                  k;
      memset(&ec, 0, sizeof ec);
      ec.ring_size  = m;
      ec.triangle.a = a;
      ec.triangle.b = b;
      ec.triangle.c = c;
      DATAMUNGE_TRY(orient(e, a, b, c, &ec.orientation));
      ++t->candidates;
      if (ec.orientation > 0) {
        for (k = 0; k < m; ++k) {
          const size_t q = ring[k];
          int          u, v, w;
          if (q == a || q == b || q == c) continue;
          ++ec.containment_tests;
          ++t->containment_tests;
          DATAMUNGE_TRY(orient(e, a, b, q, &u));
          DATAMUNGE_TRY(orient(e, b, c, q, &v));
          DATAMUNGE_TRY(orient(e, c, a, q, &w));
          if (u >= 0 && v >= 0 && w >= 0) {
            ec.has_blocker = 1;
            ec.blocker     = q;
            break;
          }
        }
        if (!ec.has_blocker) {
          ec.clipped = 1;
          DATAMUNGE_TRY(push_triangle(e, a, b, c));
          memmove(ring + i, ring + i + 1, (m - i - 1) * sizeof *ring);
          --m;
          clipped = 1;
          if (capture) {
            void* items = t->clips;
            DATAMUNGE_TRY(admit(&retained, 1, e->o.max_trace_entries));
            DATAMUNGE_TRY(admit(&retained, m, e->o.max_trace_entries));
            DATAMUNGE_TRY(reserve_one(&items, t->clip_count, &e->clip_cap, sizeof *t->clips));
            t->clips = (datamunge_geometry_PolygonEarClip*)items;
            if (m > (size_t)-1 - e->pool_n) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
            while (e->pool_n + m > e->pool_cap) {
              const size_t next = e->pool_cap ? 2 * e->pool_cap : 64;
              size_t*      grown;
              if (next > (size_t)-1 / sizeof *grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
              grown = (size_t*)datamunge_realloc(t->ring_pool, next * sizeof *grown);
              if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
              t->ring_pool = grown;
              e->pool_cap  = next;
            }
            memcpy(t->ring_pool + e->pool_n, ring, m * sizeof *ring);
            t->clips[t->clip_count].triangle        = ec.triangle;
            t->clips[t->clip_count].remaining       = NULL; /* fixed up at the end */
            t->clips[t->clip_count].remaining_count = m;
            ++t->clip_count;
            e->pool_n += m;
          }
        }
      }
      if (capture) {
        void* items = t->candidate_log;
        DATAMUNGE_TRY(admit(&retained, 1, e->o.max_trace_entries));
        DATAMUNGE_TRY(reserve_one(&items, t->candidate_log_count, &e->cand_cap, sizeof *t->candidate_log));
        t->candidate_log                           = (datamunge_geometry_PolygonEarCandidate*)items;
        t->candidate_log[t->candidate_log_count++] = ec;
      }
      if (clipped) break;
    }
    if (!clipped) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "validated polygon ear search stalled");
  }
  {
    int s;
    DATAMUNGE_TRY(orient(e, ring[0], ring[1], ring[2], &s));
    if (s == 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "triangulation final triangle degenerate");
  }
  DATAMUNGE_TRY(push_triangle(e, ring[0], ring[1], ring[2]));
  {
    size_t off = 0, c;
    for (c = 0; c < t->clip_count; ++c) {
      t->clips[c].remaining = t->ring_pool + off;
      off += t->clips[c].remaining_count;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_triangulate_polygon_run(const datamunge_geometry_Point2D* polygon, size_t n,
                                                            const datamunge_geometry_PolygonTriangulationOptions* options,
                                                            int capture,
                                                            datamunge_geometry_PolygonTriangulationTrace* out) {
  Ear              e;
  size_t*          idx;
  size_t           i;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  for (i = 0; i < n; ++i)
    if (!isfinite(polygon[i].x) || !isfinite(polygon[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangulation finite coordinates required");
  if (n < 3) return DATAMUNGE_OK;
  if (n > (size_t)-1 / 2 / sizeof *idx) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
  idx = (size_t*)datamunge_alloc(2 * n * sizeof *idx);
  if (!idx) return datamunge_error(DATAMUNGE_NO_MEMORY, "triangulation: out of memory");
  for (i = 0; i < n; ++i) idx[i] = i;
  sort_indices(idx, idx + n, n, polygon);
  for (i = 1; i < n; ++i)
    if (polygon[idx[i]].x == polygon[idx[i - 1]].x && polygon[idx[i]].y == polygon[idx[i - 1]].y) {
      datamunge_free(idx);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangulation duplicate vertex");
    }
  memset(&e, 0, sizeof e);
  e.p = polygon;
  e.o = options ? *options : datamunge_geometry_PolygonTriangulationOptions_default();
  e.t = out;
  st  = run(&e, n, capture != 0, idx); /* idx reused as the ring */
  datamunge_free(idx);
  if (st != DATAMUNGE_OK) datamunge_geometry_PolygonTriangulationTrace_free(out);
  return st;
}
