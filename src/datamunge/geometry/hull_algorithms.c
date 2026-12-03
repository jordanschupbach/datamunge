/** @file hull_algorithms.c
 *  @brief Chan's algorithm with binary-search tangents, convex layers and random point clouds
 *         (hull_algorithms.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/graham_scan.h>
#include <datamunge/geometry/hull_algorithms.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_geometry_Point2D Pt;

datamunge_geometry_ChanOptions datamunge_geometry_ChanOptions_default(void) {
  datamunge_geometry_ChanOptions o;
  o.initial_m       = 4;
  o.square_guess    = 1;
  o.binary_tangent  = 1;
  o.record_geometry = 0;
  return o;
}

void datamunge_geometry_TangentSearch_free(datamunge_geometry_TangentSearch* t) {
  if (!t) return;
  datamunge_free(t->probes);
  memset(t, 0, sizeof *t);
}

/** @brief Frees the arrays of one round. */
static void round_free(datamunge_geometry_ChanRound* r) {
  datamunge_free(r->group_hull_points);
  datamunge_free(r->group_hull_offsets);
  datamunge_free(r->wrap_path);
}

void datamunge_geometry_ChanResult_free(datamunge_geometry_ChanResult* r) {
  size_t i;
  if (!r) return;
  for (i = 0; i < r->round_count; ++i) round_free(&r->rounds[i]);
  datamunge_free(r->rounds);
  datamunge_free(r->hull);
  memset(r, 0, sizeof *r);
}

/* ------------------------------------------------------------------ point hash set */

/** @brief Open-addressing map from points (== equality, -0 folded into +0) to int values;
 *         first insertion wins. */
typedef struct PointSet {
  Pt*            keys; /**< Keys. */
  int*           vals; /**< Values. */
  unsigned char* used; /**< Occupied slots. */
  size_t         cap;  /**< Slots (power of two). */
  size_t         size; /**< Entries. */
} PointSet;

/** @brief Hash of a point's coordinate bit patterns (with -0 folded into +0). */
static size_t point_hash(Pt p) {
  double   x = p.x + 0.0, y = p.y + 0.0;
  uint64_t hx, hy, h;
  memcpy(&hx, &x, sizeof hx);
  memcpy(&hy, &y, sizeof hy);
  h = hx * 0x9E3779B97F4A7C15ULL ^ (hy + 0x632BE59BD9B4E019ULL + (hx << 6) + (hx >> 2));
  h ^= h >> 29;
  return (size_t)(h * 0xBF58476D1CE4E5B9ULL);
}

/** @brief Empty set with room for @p n entries. */
static datamunge_status set_init(PointSet* s, size_t n) {
  size_t cap = 16;
  while (cap < 2 * n + 2) {
    if (cap > (size_t)-1 / 4 / sizeof(Pt)) return datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
    cap *= 2;
  }
  s->keys = (Pt*)datamunge_alloc(cap * sizeof *s->keys);
  s->vals = (int*)datamunge_alloc(cap * sizeof *s->vals);
  s->used = (unsigned char*)datamunge_calloc(cap, 1);
  s->cap  = cap;
  s->size = 0;
  if (!s->keys || !s->vals || !s->used) {
    datamunge_free(s->keys);
    datamunge_free(s->vals);
    datamunge_free(s->used);
    memset(s, 0, sizeof *s);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Releases @p s. */
static void set_free(PointSet* s) {
  datamunge_free(s->keys);
  datamunge_free(s->vals);
  datamunge_free(s->used);
  memset(s, 0, sizeof *s);
}

/** @brief Slot holding @p p, or the empty slot where it would go. */
static size_t set_slot(const PointSet* s, Pt p) {
  size_t i = point_hash(p) & (s->cap - 1);
  while (s->used[i] && !(s->keys[i].x == p.x && s->keys[i].y == p.y)) i = (i + 1) & (s->cap - 1);
  return i;
}

/** @brief Doubles the table. */
static datamunge_status set_grow(PointSet* s) {
  PointSet next;
  size_t   i;
  DATAMUNGE_TRY(set_init(&next, s->cap));
  for (i = 0; i < s->cap; ++i)
    if (s->used[i]) {
      size_t j = point_hash(s->keys[i]) & (next.cap - 1);
      while (next.used[j]) j = (j + 1) & (next.cap - 1);
      next.used[j] = 1;
      next.keys[j] = s->keys[i];
      next.vals[j] = s->vals[i];
      ++next.size;
    }
  set_free(s);
  *s = next;
  return DATAMUNGE_OK;
}

/** @brief Inserts p -> v unless present; *inserted reports which. */
static datamunge_status set_emplace(PointSet* s, Pt p, int v, int* inserted) {
  size_t i;
  if ((s->size + 1) * 4 > s->cap * 3) DATAMUNGE_TRY(set_grow(s));
  i = set_slot(s, p);
  if (s->used[i]) {
    *inserted = 0;
    return DATAMUNGE_OK;
  }
  s->used[i] = 1;
  s->keys[i] = p;
  s->vals[i] = v;
  ++s->size;
  *inserted = 1;
  return DATAMUNGE_OK;
}

/** @brief Whether @p p is present (value in *v when non-NULL). */
static int set_find(const PointSet* s, Pt p, int* v) {
  const size_t i = set_slot(s, p);
  if (!s->used[i]) return 0;
  if (v) *v = s->vals[i];
  return 1;
}

/** @brief First occurrences of @p points in order (expected O(n)).
 *  @param out Receives a datamunge_alloc array (never NULL on success). */
static datamunge_status unique_in_order(const Pt* points, size_t n, Pt** out, size_t* count) {
  PointSet         seen;
  size_t           i, used = 0;
  datamunge_status st = DATAMUNGE_OK;
  *out                = (Pt*)datamunge_alloc((n ? n : 1) * sizeof(Pt));
  if (!*out) return datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
  st = set_init(&seen, n);
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    int inserted = 0;
    st           = set_emplace(&seen, points[i], 0, &inserted);
    if (st == DATAMUNGE_OK && inserted) (*out)[used++] = points[i];
  }
  set_free(&seen);
  if (st != DATAMUNGE_OK) {
    datamunge_free(*out);
    *out = NULL;
    return st;
  }
  *count = used;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ tangents */

/** @brief Growable int list (probes); a NULL list records nothing. */
typedef struct IntList {
  int*   items; /**< Storage. */
  size_t count; /**< Used. */
  size_t cap;   /**< Allocated. */
} IntList;

/** @brief Appends @p v to @p l (no-op for NULL). */
static datamunge_status int_push(IntList* l, int v) {
  if (!l) return DATAMUNGE_OK;
  if (l->count == l->cap) {
    const size_t next = l->cap ? 2 * l->cap : 16;
    int*         grown;
    if (next > (size_t)-1 / sizeof(int)) return datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
    grown = (int*)datamunge_realloc(l->items, next * sizeof(int));
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
    l->items = grown;
    l->cap   = next;
  }
  l->items[l->count++] = v;
  return DATAMUNGE_OK;
}

/** @brief Whether candidate @p q beats @p best as the next wrap vertex from @p cur: more
 *         clockwise, or collinear and farther. */
static int better_wrap(Pt cur, Pt best, Pt q, long long* tests) {
  double o;
  ++*tests;
  o = datamunge_geometry_cross(cur, best, q);
  return o < 0 ||
         (o == 0 && datamunge_geometry_squared_distance(cur, q) > datamunge_geometry_squared_distance(cur, best));
}

/** @brief Tangent of a small or degenerate polygon by scanning every vertex. */
static int tangent_scan(const Pt* poly, int k, Pt p, long long* tests) {
  int best = 0, i;
  for (i = 1; i < k; ++i)
    if (better_wrap(p, poly[best], poly[i], tests)) best = i;
  return best;
}

/** @brief Binary-search tangent state. */
typedef struct Tangent {
  const Pt*  poly;  /**< Polygon. */
  int        k;     /**< Its size. */
  Pt         p;     /**< Outside point. */
  long long* tests; /**< Orientation counter. */
} Tangent;

/** @brief Vertex @p i taken cyclically. */
static Pt tv(const Tangent* t, int i) { return t->poly[((i % t->k) + t->k) % t->k]; }
/** @brief Vertex i is more clockwise than j seen from p. */
static int before(const Tangent* t, int i, int j) {
  ++*t->tests;
  return datamunge_geometry_cross(t->p, tv(t, j), tv(t, i)) < 0;
}
/** @brief Edge i turns clockwise as seen from p. */
static int down(const Tangent* t, int i) { return before(t, i + 1, i); }
/** @brief Vertex i is the minimum. */
static int is_min(const Tangent* t, int i) { return !down(t, i) && down(t, i - 1); }

/** @brief The tangent search; probes go to @p probes when non-NULL. */
static datamunge_status tangent_core(const Pt* polygon, int k, Pt p, IntList* probes, long long* tests, int* index) {
  Tangent t;
  int     a = 0, b = k, found = -1, i, n0, n1;
  *index = -1;
  if (k == 0) return DATAMUNGE_OK;
  if (k <= 3) {
    for (i = 0; i < k; ++i) DATAMUNGE_TRY(int_push(probes, i));
    *index = tangent_scan(polygon, k, p, tests);
    return DATAMUNGE_OK;
  }
  t.poly  = polygon;
  t.k     = k;
  t.p     = p;
  t.tests = tests;
  DATAMUNGE_TRY(int_push(probes, 0));
  if (is_min(&t, 0)) found = 0;
  while (found < 0 && b - a > 2) {
    const int c = (a + b) / 2;
    int       down_a, down_c;
    DATAMUNGE_TRY(int_push(probes, c));
    if (is_min(&t, c)) {
      found = c;
      break;
    }
    down_a = down(&t, a);
    down_c = down(&t, c);
    if (down_a) {
      if (!down_c)
        b = c;
      else if (before(&t, c, a))
        a = c;
      else
        b = c;
    } else {
      if (down_c)
        a = c;
      else if (before(&t, c, a))
        b = c;
      else
        a = c;
    }
  }
  if (found < 0) {
    found = a % k;
    for (i = a + 1; i <= b; ++i) {
      DATAMUNGE_TRY(int_push(probes, i % k));
      if (better_wrap(p, tv(&t, found), tv(&t, i), tests)) found = i % k;
    }
  }
  /* Of two vertices collinear with p, take the farther; both neighbours of the original found. */
  n0 = found - 1;
  n1 = found + 1;
  if (better_wrap(p, tv(&t, found), tv(&t, n0), tests)) found = ((n0 % k) + k) % k;
  if (better_wrap(p, tv(&t, found), tv(&t, n1), tests)) found = ((n1 % k) + k) % k;
  *index = found;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_convex_polygon_tangent(const datamunge_geometry_Point2D* polygon, size_t k,
                                                           datamunge_geometry_Point2D p,
                                                           datamunge_geometry_TangentSearch* out) {
  IntList          probes = {NULL, 0, 0};
  datamunge_status st;
  memset(out, 0, sizeof *out);
  out->index = -1;
  st         = tangent_core(polygon, (int)k, p, &probes, &out->orientation_tests, &out->index);
  if (st != DATAMUNGE_OK) {
    datamunge_free(probes.items);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->probes      = probes.items;
  out->probe_count = probes.count;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Chan's algorithm */

/** @brief Makes @p poly counterclockwise (reverses when the shoelace area is negative). */
static void make_ccw(Pt* poly, size_t n) {
  double a = 0;
  size_t i;
  if (n < 3) return;
  for (i = 0; i < n; ++i) {
    const Pt p = poly[i], q = poly[(i + 1) % n];
    a += p.x * q.y - q.x * p.y;
  }
  if (a < 0)
    for (i = 0; i < n / 2; ++i) {
      const Pt t       = poly[i];
      poly[i]          = poly[n - 1 - i];
      poly[n - 1 - i]  = t;
    }
}

/** @brief Chan's algorithm on distinct points @p pts (n >= 3). */
static datamunge_status chan_rounds(const Pt* pts, long long n, const datamunge_geometry_ChanOptions* o,
                                    datamunge_geometry_ChanResult* out) {
  Pt*              pool    = (Pt*)datamunge_alloc((size_t)n * sizeof(Pt));
  Pt*              path    = (Pt*)datamunge_alloc((size_t)n * sizeof(Pt));
  size_t*          offsets = NULL;
  size_t           round_cap = 0;
  int              start = 0, i;
  long long        m;
  datamunge_status st = DATAMUNGE_OK;
  if (!pool || !path) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
    goto done;
  }
  for (i = 1; i < n; ++i)
    if (pts[i].y < pts[start].y || (pts[i].y == pts[start].y && pts[i].x < pts[start].x)) start = i;
  {
    const long long t = o->initial_m < 3 ? 3 : o->initial_m;
    m                 = n < t ? n : t;
  }
  for (;;) {
    datamunge_geometry_ChanRound round;
    int                          g, start_group = -1, start_index = -1, cg, ci;
    size_t                       used = 0, path_n = 0;
    long long                    step;
    memset(&round, 0, sizeof round);
    round.m      = m;
    round.groups = (int)((n + m - 1) / m);
    datamunge_free(offsets);
    offsets = (size_t*)datamunge_alloc(((size_t)round.groups + 1) * sizeof *offsets);
    if (!offsets) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
      goto done;
    }
    for (g = 0; g < round.groups; ++g) {
      const long long                lo = g * m, hi = n < (g + 1) * m ? n : (g + 1) * m;
      datamunge_geometry_GrahamTrace gt;
      size_t                         j;
      st = datamunge_geometry_graham_scan_counted(pts + lo, (size_t)(hi - lo), &round.hull_tests, &gt);
      if (st != DATAMUNGE_OK) goto done;
      offsets[g] = used;
      memcpy(pool + used, gt.hull, gt.hull_count * sizeof(Pt));
      used += gt.hull_count;
      round.group_hull_vertices += (int)gt.hull_count;
      if (start >= lo && start < hi)
        for (j = 0; j < gt.hull_count; ++j)
          if (datamunge_geometry_Point2D_equal(gt.hull[j], pts[start])) start_group = g, start_index = (int)j;
      datamunge_geometry_GrahamTrace_free(&gt);
    }
    offsets[round.groups] = used;
    cg                    = start_group;
    ci                    = start_index;
    for (step = 0; step < m; ++step) {
      const Pt cur = pool[offsets[cg] + (size_t)ci];
      int      bg = -1, bi = -1;
      Pt       best = {0.0, 0.0};
      path[path_n++] = cur;
      ++round.wrap_steps;
      for (g = 0; g < round.groups; ++g) {
        const Pt* h  = pool + offsets[g];
        const int hn = (int)(offsets[g + 1] - offsets[g]);
        int       t  = -1;
        if (g == cg) {
          if (hn < 2) continue;
          t = (ci + 1) % hn;
        } else if (o->binary_tangent) {
          long long tests = 0;
          st              = tangent_core(h, hn, cur, NULL, &tests, &t);
          if (st != DATAMUNGE_OK) goto done;
          round.wrap_tests += tests;
        } else {
          t = tangent_scan(h, hn, cur, &round.wrap_tests);
        }
        if (bg < 0 || better_wrap(cur, best, h[t], &round.wrap_tests)) {
          bg   = g;
          bi   = t;
          best = h[t];
        }
      }
      cg = bg;
      ci = bi;
      if (datamunge_geometry_Point2D_equal(best, pts[start])) {
        round.completed = 1;
        break;
      }
    }
    out->orientation_tests += round.hull_tests + round.wrap_tests;
    if (o->record_geometry) {
      round.group_hull_points  = (Pt*)datamunge_alloc((used ? used : 1) * sizeof(Pt));
      round.group_hull_offsets = (size_t*)datamunge_alloc(((size_t)round.groups + 1) * sizeof(size_t));
      round.wrap_path          = (Pt*)datamunge_alloc((path_n ? path_n : 1) * sizeof(Pt));
      if (!round.group_hull_points || !round.group_hull_offsets || !round.wrap_path) {
        round_free(&round);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
        goto done;
      }
      memcpy(round.group_hull_points, pool, used * sizeof(Pt));
      memcpy(round.group_hull_offsets, offsets, ((size_t)round.groups + 1) * sizeof(size_t));
      memcpy(round.wrap_path, path, path_n * sizeof(Pt));
      round.wrap_path_count = path_n;
    }
    if (out->round_count == round_cap) {
      const size_t                  next = round_cap ? 2 * round_cap : 8;
      datamunge_geometry_ChanRound* grown =
          (datamunge_geometry_ChanRound*)datamunge_realloc(out->rounds, next * sizeof *grown);
      if (!grown) {
        round_free(&round);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "hull: out of memory");
        goto done;
      }
      out->rounds = grown;
      round_cap   = next;
    }
    out->rounds[out->round_count++] = round;
    if (round.completed || m >= n) {
      out->hull       = path;
      out->hull_count = path_n;
      path            = NULL;
      make_ccw(out->hull, out->hull_count);
      goto done;
    }
    {
      const long long next = o->square_guess ? m * m : 2 * m;
      m                    = next < n ? next : n;
    }
  }
done:
  datamunge_free(pool);
  datamunge_free(path);
  datamunge_free(offsets);
  return st;
}

datamunge_status datamunge_geometry_chans_algorithm_trace(const datamunge_geometry_Point2D* points, size_t n,
                                                          const datamunge_geometry_ChanOptions* options,
                                                          datamunge_geometry_ChanResult* out) {
  const datamunge_geometry_ChanOptions o = options ? *options : datamunge_geometry_ChanOptions_default();
  Pt*                                  pts = NULL;
  size_t                               nu  = 0;
  datamunge_status                     st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(unique_in_order(points, n, &pts, &nu));
  out->distinct_points = (int)nu;
  if (nu < 3) {
    /* sorted_unique of at most two distinct points: swap when the second is lexicographically less. */
    if (nu == 2 && (pts[1].x < pts[0].x || (pts[1].x == pts[0].x && pts[1].y < pts[0].y))) {
      const Pt t = pts[0];
      pts[0]     = pts[1];
      pts[1]     = t;
    }
    if (nu == 2 && datamunge_geometry_Point2D_equal(pts[0], pts[1])) nu = 1;
    if (nu == 0) {
      datamunge_free(pts);
      pts = NULL;
    }
    out->hull       = pts;
    out->hull_count = nu;
    return DATAMUNGE_OK;
  }
  st = chan_rounds(pts, (long long)nu, &o, out);
  datamunge_free(pts);
  if (st != DATAMUNGE_OK) datamunge_geometry_ChanResult_free(out);
  return st;
}

datamunge_status datamunge_geometry_convex_layers(const datamunge_geometry_Point2D* points, size_t n, int* out) {
  Pt*              rest  = NULL;
  size_t           count = 0, i;
  PointSet         depth;
  datamunge_status st;
  int              d;
  DATAMUNGE_TRY(unique_in_order(points, n, &rest, &count));
  st = set_init(&depth, count);
  if (st != DATAMUNGE_OK) {
    datamunge_free(rest);
    return st;
  }
  for (d = 0; count > 0 && st == DATAMUNGE_OK; ++d) {
    datamunge_geometry_ChanResult r;
    PointSet                      on;
    size_t                        kept = 0;
    st = datamunge_geometry_chans_algorithm_trace(rest, count, NULL, &r);
    if (st != DATAMUNGE_OK) break;
    st = set_init(&on, r.hull_count);
    for (i = 0; i < r.hull_count && st == DATAMUNGE_OK; ++i) {
      int inserted = 0;
      st           = set_emplace(&on, r.hull[i], 0, &inserted);
      if (st == DATAMUNGE_OK) st = set_emplace(&depth, r.hull[i], d, &inserted);
    }
    datamunge_geometry_ChanResult_free(&r);
    if (st == DATAMUNGE_OK) {
      for (i = 0; i < count; ++i)
        if (!set_find(&on, rest[i], NULL)) rest[kept++] = rest[i];
      /* NaN points never compare equal to their hull copies, so they would never be peeled. */
      if (kept == count) st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "convex_layers: nonfinite coordinate");
      count = kept;
    }
    set_free(&on);
  }
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i)
    if (!set_find(&depth, points[i], &out[i]))
      st = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "convex_layers: point not found");
  set_free(&depth);
  datamunge_free(rest);
  return st;
}

/* ------------------------------------------------------------------ random clouds */

/** @brief round(v * 2^20) / 2^20. */
static double snap(double v) { return round(v * 1048576.0) / 1048576.0; }

datamunge_status datamunge_geometry_random_point_cloud(int n, datamunge_geometry_PointCloud cloud, uint64_t seed,
                                                       datamunge_geometry_Point2D** out, size_t* count) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            src;
  const size_t                       size = (size_t)(n < 0 ? 0 : n);
  Pt*                                pts;
  size_t                             i;
  datamunge_status                   st = DATAMUNGE_OK;
  *out   = NULL;
  *count = 0;
  if (size == 0) return DATAMUNGE_OK;
  pts = (Pt*)datamunge_alloc(size * sizeof *pts);
  if (!pts) return datamunge_error(DATAMUNGE_NO_MEMORY, "random_point_cloud: out of memory");
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  src = datamunge_random_MersenneTwister64_source(&engine);
  if (cloud == DATAMUNGE_GEOMETRY_POINT_CLOUD_PARABOLA) {
    for (i = 0; i < size; ++i) pts[i].x = (double)(-n / 2 + (int)i);
    for (i = size - 1; i > 0 && st == DATAMUNGE_OK; --i) { /* Fisher-Yates */
      uint64_t j = 0;
      st         = datamunge_random_uniform_u64(&src, 0, i, &j);
      if (st == DATAMUNGE_OK) {
        const double t = pts[i].x;
        pts[i].x       = pts[j].x;
        pts[j].x       = t;
      }
    }
    for (i = 0; i < size; ++i) pts[i].y = pts[i].x * pts[i].x;
  } else {
    for (i = 0; i < size && st == DATAMUNGE_OK; ++i) {
      double a = 0, b = 0;
      switch (cloud) {
        case DATAMUNGE_GEOMETRY_POINT_CLOUD_SQUARE:
          st = datamunge_random_uniform01(&src, &a);
          if (st == DATAMUNGE_OK) st = datamunge_random_uniform01(&src, &b);
          pts[i].x = snap(a);
          pts[i].y = snap(b);
          break;
        case DATAMUNGE_GEOMETRY_POINT_CLOUD_DISK: {
          const double two_pi = 2 * 3.141592653589793;
          double       r, t;
          st = datamunge_random_uniform01(&src, &a);
          if (st == DATAMUNGE_OK) st = datamunge_random_uniform01(&src, &b);
          r        = sqrt(a);
          t        = two_pi * b;
          pts[i].x = snap(r * cos(t));
          pts[i].y = snap(r * sin(t));
          break;
        }
        default:
          st = datamunge_random_normal(&src, &a);
          if (st == DATAMUNGE_OK) st = datamunge_random_normal(&src, &b);
          pts[i].x = snap(a);
          pts[i].y = snap(b);
          break;
      }
    }
  }
  if (st != DATAMUNGE_OK) {
    datamunge_free(pts);
    return st;
  }
  *out   = pts;
  *count = size;
  return DATAMUNGE_OK;
}
