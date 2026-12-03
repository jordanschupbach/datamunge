/** @file delaunay.c
 *  @brief Exact-sign Bowyer-Watson cavities with symbolic hull faces (C port of delaunay.cpp).
 *
 *  The std::map/std::set containers become private hash tables plus explicit sorts in key
 *  order, so every result and error is unchanged. delaunay_uniform_cloud implements the
 *  uniform real draw as specified by the C++ standard ([rand.util.canonical] with two 32-bit
 *  MersenneTwister32 words, then a + (b - a) * u), so the cloud is the original one.
 */
#include <datamunge/geometry/delaunay.h>
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/incircle.h>
#include <datamunge/geometry/orientation.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

typedef datamunge_geometry_Point2D pt;
typedef datamunge_geometry_Triangle tri;
typedef datamunge_geometry_DelaunayEdge edge;
typedef datamunge_geometry_DelaunayTrace dtrace;

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Delaunay count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status cap(size_t count, size_t limit) {
  if (limit && count > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Delaunay resource limit exceeded");
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ hash map of 3-word keys */

typedef struct kmap {
  uint64_t* keys; /* 3 per slot */
  size_t* values;
  unsigned char* used;
  size_t capacity, size;
} kmap;

static void kmap_free(kmap* m) {
  datamunge_free(m->keys);
  datamunge_free(m->values);
  datamunge_free(m->used);
  memset(m, 0, sizeof *m);
}

static size_t kmap_slot(const uint64_t* k, size_t mask) {
  uint64_t h = 0x9e3779b97f4a7c15ULL;
  for (int i = 0; i < 3; ++i) {
    h ^= k[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
  }
  return (size_t)h & mask;
}

/* Returns the slot holding @p k, or the empty slot where it would go. */
static size_t kmap_probe(const kmap* m, const uint64_t* k) {
  const size_t mask = m->capacity - 1;
  size_t i = kmap_slot(k, mask);
  while (m->used[i] && memcmp(&m->keys[3 * i], k, 3 * sizeof(uint64_t)) != 0) i = (i + 1) & mask;
  return i;
}

static datamunge_status kmap_grow(kmap* m) {
  kmap g;
  g.capacity = m->capacity ? 2 * m->capacity : 64;
  g.size = m->size;
  g.keys = (uint64_t*)datamunge_alloc(3 * g.capacity * sizeof(uint64_t));
  g.values = (size_t*)datamunge_alloc(g.capacity * sizeof(size_t));
  g.used = (unsigned char*)datamunge_calloc(g.capacity, 1);
  if (!g.keys || !g.values || !g.used) {
    kmap_free(&g);
    return oom();
  }
  for (size_t i = 0; i < m->capacity; ++i)
    if (m->used[i]) {
      const size_t j = kmap_probe(&g, &m->keys[3 * i]);
      g.used[j] = 1;
      memcpy(&g.keys[3 * j], &m->keys[3 * i], 3 * sizeof(uint64_t));
      g.values[j] = m->values[i];
    }
  kmap_free(m);
  *m = g;
  return DATAMUNGE_OK;
}

/* Inserts k -> value unless present; *slot receives the key's slot, *inserted whether it was new. */
static datamunge_status kmap_emplace(kmap* m, const uint64_t* k, size_t value, size_t* slot, int* inserted) {
  if ((m->size + 1) * 4 > m->capacity * 3) DATAMUNGE_TRY(kmap_grow(m));
  const size_t i = kmap_probe(m, k);
  *slot = i;
  *inserted = !m->used[i];
  if (*inserted) {
    m->used[i] = 1;
    memcpy(&m->keys[3 * i], k, 3 * sizeof(uint64_t));
    m->values[i] = value;
    ++m->size;
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ helpers */

static datamunge_status validate(const pt* p, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(p[i].x) || !isfinite(p[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay requires finite coordinates");
  return DATAMUNGE_OK;
}

static uint64_t dbits(double v) {
  v += 0.0; /* -0.0 and +0.0 are one key (std::map<pair<double,double>> equivalence) */
  uint64_t u;
  memcpy(&u, &v, sizeof u);
  return u;
}

/* Earliest ids in input order (unique) and per-record representatives. */
static datamunge_status normalize(const pt* p, size_t n, size_t* unique, size_t* unique_count, size_t* rep) {
  kmap m;
  memset(&m, 0, sizeof m);
  size_t u = 0;
  for (size_t i = 0; i < n; ++i) {
    const uint64_t k[3] = {dbits(p[i].x), dbits(p[i].y), 0};
    size_t slot = 0;
    int inserted = 0;
    const datamunge_status st = kmap_emplace(&m, k, i, &slot, &inserted);
    if (st != DATAMUNGE_OK) {
      kmap_free(&m);
      return st;
    }
    rep[i] = m.values[slot];
    if (inserted) unique[u++] = i;
  }
  kmap_free(&m);
  *unique_count = u;
  return DATAMUNGE_OK;
}

static tri rotate(tri t) {
  if (t.b < t.a && t.b < t.c) {
    const tri r = {t.b, t.c, t.a};
    return r;
  }
  if (t.c < t.a && t.c < t.b) {
    const tri r = {t.c, t.a, t.b};
    return r;
  }
  return t;
}

static int tri_less(const tri* x, const tri* y) {
  if (x->a != y->a) return x->a < y->a;
  if (x->b != y->b) return x->b < y->b;
  return x->c < y->c;
}

static void sort_tris(tri* v, tri* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_tris(v, tmp, h);
  sort_tris(v + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = tri_less(&v[j], &v[i]) ? v[j++] : v[i++];
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof(tri));
}

/* Cavity edge record: canonical key, stored directed edge, multiplicity. */
typedef struct cav_edge {
  size_t lo, hi;
  edge e;
  unsigned count;
} cav_edge;

static void sort_cav(cav_edge* v, cav_edge* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_cav(v, tmp, h);
  sort_cav(v + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) {
    const int lt = v[j].lo != v[i].lo ? v[j].lo < v[i].lo : v[j].hi < v[i].hi;
    tmp[k++] = lt ? v[j++] : v[i++];
  }
  while (i < h) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof(cav_edge));
}

static datamunge_status conflict(tri t, size_t i, const pt* p, size_t n, datamunge_geometry_DelaunayWork* w, int* out) {
  if (t.c < n) {
    DATAMUNGE_TRY(add(w->incircle_tests, 1, &w->incircle_tests));
    int s = 0;
    DATAMUNGE_TRY(datamunge_geometry_incircle_sign(p[t.a], p[t.b], p[t.c], p[i], &s));
    *out = s > 0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(add(w->hull_side_tests, 1, &w->hull_side_tests));
  int side = 0;
  DATAMUNGE_TRY(datamunge_geometry_orientation_sign(p[t.a], p[t.b], p[i], &side));
  if (side) {
    *out = side > 0;
    return DATAMUNGE_OK;
  }
  const pt a = p[t.a], b = p[t.b], q = p[i];
  const double minx = b.x < a.x ? b.x : a.x, maxx = a.x < b.x ? b.x : a.x;
  const double miny = b.y < a.y ? b.y : a.y, maxy = a.y < b.y ? b.y : a.y;
  *out = q.x >= minx && q.x <= maxx && q.y >= miny && q.y <= maxy && !datamunge_geometry_Point2D_equal(q, a) &&
         !datamunge_geometry_Point2D_equal(q, b);
  return DATAMUNGE_OK;
}

/* Growable arrays. */
#define GROW(ptr, size, cap, type)                                                   \
  do {                                                                               \
    if ((size) == (cap)) {                                                           \
      const size_t c_ = (cap) ? 2 * (cap) : 16;                                      \
      type* d_ = (type*)datamunge_realloc((ptr), c_ * sizeof(type));                 \
      if (!d_) return oom();                                                         \
      (ptr) = d_;                                                                    \
      (cap) = c_;                                                                    \
    }                                                                                \
  } while (0)

typedef struct solver {
  const pt* p;
  size_t n;
  bool record;
  size_t test_limit, entry_limit;
  dtrace* out;
  tri* faces;
  size_t face_count, face_cap;
  tri* next;
  size_t next_count, next_cap;
  unsigned char* bad;
  size_t bad_cap;
  cav_edge* cav;
  size_t cav_count, cav_cap;
  cav_edge* cav_tmp;
  size_t cav_tmp_cap;
  kmap edges;
  size_t step_cap, face_pool_count, face_pool_cap, edge_pool_count, edge_pool_cap;
  /* record-mode offsets of each step into the pools */
  size_t* offsets;
  size_t offsets_cap;
} solver;

static datamunge_status push_next(solver* s, tri t) {
  GROW(s->next, s->next_count, s->next_cap, tri);
  s->next[s->next_count++] = t;
  return DATAMUNGE_OK;
}

static datamunge_status pool_face(solver* s, tri t) {
  if (!s->record) return DATAMUNGE_OK;
  GROW(s->out->face_pool, s->face_pool_count, s->face_pool_cap, tri);
  s->out->face_pool[s->face_pool_count++] = t;
  return DATAMUNGE_OK;
}

static datamunge_status pool_edge(solver* s, edge e) {
  if (!s->record) return DATAMUNGE_OK;
  GROW(s->out->edge_pool, s->edge_pool_count, s->edge_pool_cap, edge);
  s->out->edge_pool[s->edge_pool_count++] = e;
  return DATAMUNGE_OK;
}

static datamunge_status insert_site(solver* s, size_t i, size_t* entries) {
  dtrace* out = s->out;
  const size_t n = s->n, infinity = n;
  size_t total = 0;
  if (s->bad_cap < s->face_count) {
    unsigned char* b = (unsigned char*)datamunge_realloc(s->bad, s->face_count);
    if (!b) return oom();
    s->bad = b;
    s->bad_cap = s->face_count;
  }
  memset(s->bad, 0, s->face_count);
  s->cav_count = 0;
  if (s->edges.capacity) {
    memset(s->edges.used, 0, s->edges.capacity);
    s->edges.size = 0;
  }
  const size_t removed_begin = s->face_pool_count;
  size_t removed = 0;
  for (size_t j = 0; j < s->face_count; ++j) {
    int hit = 0;
    DATAMUNGE_TRY(conflict(s->faces[j], i, s->p, n, &out->work, &hit));
    if (!hit) continue;
    s->bad[j] = 1;
    ++removed;
    DATAMUNGE_TRY(pool_face(s, s->faces[j]));
    const tri t = s->faces[j];
    const edge es[3] = {{t.a, t.b}, {t.b, t.c}, {t.c, t.a}};
    for (int k = 0; k < 3; ++k) {
      const edge e = es[k];
      const size_t lo = e.second < e.first ? e.second : e.first, hi = e.first < e.second ? e.second : e.first;
      const uint64_t key[3] = {lo, hi, 0};
      size_t slot = 0;
      int inserted = 0;
      DATAMUNGE_TRY(kmap_emplace(&s->edges, key, s->cav_count, &slot, &inserted));
      if (inserted) {
        GROW(s->cav, s->cav_count, s->cav_cap, cav_edge);
        cav_edge* c = &s->cav[s->cav_count++];
        c->lo = lo;
        c->hi = hi;
        c->e = e;
        c->count = 1;
      } else {
        cav_edge* c = &s->cav[s->edges.values[slot]];
        if (c->count != 1 || c->e.first != e.second || c->e.second != e.first)
          return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Delaunay nonmanifold cavity");
        ++c->count;
      }
    }
  }
  if (!removed) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Delaunay distinct point has no cavity");
  s->next_count = 0;
  for (size_t j = 0; j < s->face_count; ++j)
    if (!s->bad[j]) DATAMUNGE_TRY(push_next(s, s->faces[j]));
  if (s->cav_tmp_cap < s->cav_count) {
    cav_edge* t = (cav_edge*)datamunge_realloc(s->cav_tmp, s->cav_count * sizeof(cav_edge));
    if (!t) return oom();
    s->cav_tmp = t;
    s->cav_tmp_cap = s->cav_count;
  }
  sort_cav(s->cav, s->cav_tmp, s->cav_count);
  size_t boundary = 0;
  const size_t edge_begin = s->edge_pool_count;
  for (size_t k = 0; k < s->cav_count; ++k)
    if (s->cav[k].count == 1) {
      ++boundary;
      DATAMUNGE_TRY(pool_edge(s, s->cav[k].e));
    }
  const size_t added_begin = s->face_pool_count;
  for (size_t k = 0; k < s->cav_count; ++k) {
    if (s->cav[k].count != 1) continue;
    const edge e = s->cav[k].e;
    tri t;
    if (e.first == infinity) {
      t.a = e.second;
      t.b = i;
      t.c = infinity;
    } else if (e.second == infinity) {
      t.a = i;
      t.b = e.first;
      t.c = infinity;
    } else {
      t.a = e.first;
      t.b = e.second;
      t.c = i;
    }
    if (t.c != infinity) {
      int o = 0;
      DATAMUNGE_TRY(datamunge_geometry_orientation_sign(s->p[t.a], s->p[t.b], s->p[t.c], &o));
      if (o <= 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Delaunay non-CCW new finite face");
    }
    DATAMUNGE_TRY(pool_face(s, t));
    DATAMUNGE_TRY(push_next(s, t));
  }
  const size_t added = boundary;
  DATAMUNGE_TRY(add(out->work.insertions, 1, &out->work.insertions));
  DATAMUNGE_TRY(add(out->work.removed_faces, removed, &out->work.removed_faces));
  DATAMUNGE_TRY(add(out->work.boundary_edges, boundary, &out->work.boundary_edges));
  DATAMUNGE_TRY(add(out->work.created_faces, added, &out->work.created_faces));
  if (s->record) {
    DATAMUNGE_TRY(add(boundary, added, &total));
    DATAMUNGE_TRY(add(removed, total, &total));
    DATAMUNGE_TRY(add(1, total, &total));
    DATAMUNGE_TRY(add(*entries, total, entries));
    DATAMUNGE_TRY(cap(*entries, s->entry_limit));
    GROW(out->steps, out->step_count, s->step_cap, datamunge_geometry_DelaunayInsertion);
    datamunge_geometry_DelaunayInsertion* ev = &out->steps[out->step_count++];
    memset(ev, 0, sizeof *ev);
    ev->input_index = i;
    ev->faces_before = s->face_count;
    ev->faces_after = s->next_count;
    ev->removed_count = removed;
    ev->boundary_count = boundary;
    ev->added_count = added;
    /* pool offsets; pointers are fixed once the pools stop moving */
    if (s->offsets_cap < 3 * out->step_count) {
      const size_t c = 6 * out->step_count;
      size_t* o = (size_t*)datamunge_realloc(s->offsets, c * sizeof(size_t));
      if (!o) return oom();
      s->offsets = o;
      s->offsets_cap = c;
    }
    s->offsets[3 * (out->step_count - 1)] = removed_begin;
    s->offsets[3 * (out->step_count - 1) + 1] = edge_begin;
    s->offsets[3 * (out->step_count - 1) + 2] = added_begin;
  }
  tri* t = s->faces;
  s->faces = s->next;
  s->next = t;
  const size_t c = s->face_cap;
  s->face_cap = s->next_cap;
  s->next_cap = c;
  s->face_count = s->next_count;
  return DATAMUNGE_OK;
}

static datamunge_status solve(solver* s, size_t point_limit) {
  dtrace* out = s->out;
  const pt* p = s->p;
  const size_t n = s->n;
  DATAMUNGE_TRY(validate(p, n));
  DATAMUNGE_TRY(cap(n, point_limit));
  if (s->record && n) {
    out->points = (pt*)datamunge_alloc(n * sizeof(pt));
    if (!out->points) return oom();
    memcpy(out->points, p, n * sizeof(pt));
    out->point_count = n;
  }
  if (n) {
    out->representatives = (size_t*)datamunge_alloc(n * sizeof(size_t));
    out->representative_for_input = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!out->representatives || !out->representative_for_input) return oom();
    DATAMUNGE_TRY(normalize(p, n, out->representatives, &out->representative_count, out->representative_for_input));
    out->input_count = n;
  }
  const size_t* ids = out->representatives;
  const size_t m = out->representative_count;
  if (m < 3) return DATAMUNGE_OK;
  size_t third = 2;
  int sign = 0;
  for (; third < m; ++third) {
    DATAMUNGE_TRY(add(out->work.seed_orientation_tests, 1, &out->work.seed_orientation_tests));
    DATAMUNGE_TRY(datamunge_geometry_orientation_sign(p[ids[0]], p[ids[1]], p[ids[third]], &sign));
    if (sign) break;
  }
  if (!sign) return DATAMUNGE_OK;
  out->has_seed = true;
  out->seed.a = ids[0];
  out->seed.b = ids[1];
  out->seed.c = ids[third];
  if (sign < 0) {
    const size_t t = out->seed.b;
    out->seed.b = out->seed.c;
    out->seed.c = t;
  }
  const tri seed = out->seed;
  const size_t infinity = n;
  const tri init[4] = {seed, {seed.b, seed.a, infinity}, {seed.c, seed.b, infinity}, {seed.a, seed.c, infinity}};
  for (int k = 0; k < 4; ++k) {
    GROW(s->faces, s->face_count, s->face_cap, tri);
    s->faces[s->face_count++] = init[k];
  }
  size_t entries = 0, total_tests = 0;
  for (size_t u = 0; u < m; ++u) {
    const size_t i = ids[u];
    if (i == seed.a || i == seed.b || i == seed.c) continue;
    DATAMUNGE_TRY(add(total_tests, s->face_count, &total_tests));
    DATAMUNGE_TRY(cap(total_tests, s->test_limit));
    DATAMUNGE_TRY(insert_site(s, i, &entries));
  }
  size_t count = 0;
  for (size_t j = 0; j < s->face_count; ++j)
    if (s->faces[j].c != infinity) ++count;
  if (count) {
    out->triangles = (tri*)datamunge_alloc(count * sizeof(tri));
    tri* tmp = (tri*)datamunge_alloc(count * sizeof(tri));
    if (!out->triangles || !tmp) {
      datamunge_free(tmp);
      return oom();
    }
    for (size_t j = 0; j < s->face_count; ++j)
      if (s->faces[j].c != infinity) out->triangles[out->triangle_count++] = rotate(s->faces[j]);
    sort_tris(out->triangles, tmp, count);
    datamunge_free(tmp);
  }
  return DATAMUNGE_OK;
}

void datamunge_geometry_DelaunayTrace_free(dtrace* t) {
  if (!t) return;
  datamunge_free(t->points);
  datamunge_free(t->representatives);
  datamunge_free(t->representative_for_input);
  datamunge_free(t->triangles);
  datamunge_free(t->steps);
  datamunge_free(t->face_pool);
  datamunge_free(t->edge_pool);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_geometry_delaunay_run(const pt* points, size_t n, bool record, size_t max_points,
                                                 size_t max_tests, size_t max_entries, dtrace* out) {
  memset(out, 0, sizeof *out);
  solver s;
  memset(&s, 0, sizeof s);
  s.p = points;
  s.n = n;
  s.record = record;
  s.test_limit = max_tests;
  s.entry_limit = max_entries;
  dtrace t;
  memset(&t, 0, sizeof t);
  s.out = &t;
  const datamunge_status st = solve(&s, max_points);
  datamunge_free(s.faces);
  datamunge_free(s.next);
  datamunge_free(s.bad);
  datamunge_free(s.cav);
  datamunge_free(s.cav_tmp);
  kmap_free(&s.edges);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.offsets);
    datamunge_geometry_DelaunayTrace_free(&t);
    return st;
  }
  for (size_t k = 0; k < t.step_count; ++k) {
    datamunge_geometry_DelaunayInsertion* ev = &t.steps[k];
    ev->removed = ev->removed_count ? t.face_pool + s.offsets[3 * k] : NULL;
    ev->boundary = ev->boundary_count ? t.edge_pool + s.offsets[3 * k + 1] : NULL;
    ev->added = ev->added_count ? t.face_pool + s.offsets[3 * k + 2] : NULL;
  }
  datamunge_free(s.offsets);
  *out = t;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ analysis */

static double minimum_angle(pt a, pt b, pt c) {
  double scale = fabs(a.x);
  const double rest[5] = {fabs(a.y), fabs(b.x), fabs(b.y), fabs(c.x), fabs(c.y)};
  for (int k = 0; k < 5; ++k)
    if (scale < rest[k]) scale = rest[k];
  const int exponent = scale ? ilogb(scale) : 0;
  const pt original[3] = {a, b, c};
  long double q[3][2];
  for (int i = 0; i < 3; ++i) {
    q[i][0] = scalbnl((long double)original[i].x, -exponent);
    q[i][1] = scalbnl((long double)original[i].y, -exponent);
  }
  long double minimum = 180;
  for (int i = 0; i < 3; ++i) {
    const int j = (i + 1) % 3, k = (i + 2) % 3;
    const long double ux = q[j][0] - q[i][0], uy = q[j][1] - q[i][1], vx = q[k][0] - q[i][0], vy = q[k][1] - q[i][1];
    const long double angle = atan2l(fabsl(ux * vy - uy * vx), ux * vx + uy * vy) * 180 / acosl(-1.L);
    minimum = angle < minimum ? angle : minimum;
  }
  return (double)minimum;
}

static datamunge_status analyze(const pt* points, size_t n, const tri* triangles, size_t count, size_t max_tests,
                                const size_t* rep, size_t unique_count, const size_t* unique, kmap* seen,
                                kmap* edges, unsigned char* used,
                                datamunge_geometry_DelaunayAnalysis* out) {
  tri* canonical = count ? (tri*)datamunge_alloc(count * sizeof(tri)) : NULL;
  if (count && !canonical) return oom();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const tri t = triangles[k];
    if (t.a >= n || t.b >= n || t.c >= n) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay analysis index out of bounds");
      break;
    }
    int o = 0;
    if ((st = datamunge_geometry_orientation_sign(points[t.a], points[t.b], points[t.c], &o)) != DATAMUNGE_OK) break;
    if (o <= 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay analysis requires nondegenerate CCW faces");
      break;
    }
    const size_t a = rep[t.a], b = rep[t.b], c = rep[t.c];
    const tri r = {a, b, c};
    const tri face = rotate(r);
    const uint64_t fk[3] = {face.a, face.b, face.c};
    size_t slot = 0;
    int inserted = 0;
    if ((st = kmap_emplace(seen, fk, 0, &slot, &inserted)) != DATAMUNGE_OK) break;
    if (!inserted) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay analysis duplicate face");
      break;
    }
    canonical[k] = face;
    const size_t pairs[3][2] = {{a, b}, {b, c}, {c, a}};
    for (int e = 0; e < 3 && st == DATAMUNGE_OK; ++e) {
      const size_t x = pairs[e][0], y = pairs[e][1];
      const uint64_t ek[3] = {y < x ? y : x, x < y ? y : x, 0};
      if ((st = kmap_emplace(edges, ek, 0, &slot, &inserted)) != DATAMUNGE_OK) break;
      if (++edges->values[slot] > 2) st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay analysis nonmanifold edge");
    }
    if (st != DATAMUNGE_OK) break;
    if (!used[a]) ++out->used_points;
    used[a] = 1;
    if (!used[b]) ++out->used_points;
    used[b] = 1;
    if (!used[c]) ++out->used_points;
    used[c] = 1;
    const double angle = minimum_angle(points[a], points[b], points[c]);
    if (isnan(out->minimum_angle_degrees) || angle < out->minimum_angle_degrees) out->minimum_angle_degrees = angle;
  }
  if (st == DATAMUNGE_OK) {
    out->edges = edges->size;
    for (size_t i = 0; i < edges->capacity; ++i)
      if (edges->used[i] && edges->values[i] == 1) ++out->boundary_edges;
    size_t tests = 0;
    if (count) {
      const size_t f = unique_count - 3;
      if (f && count > SIZE_MAX / f) st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Delaunay count overflow");
      else tests = count * f;
    }
    if (st == DATAMUNGE_OK) st = cap(tests, max_tests);
  }
  for (size_t k = 0; k < count && st == DATAMUNGE_OK; ++k) {
    const tri t = canonical[k];
    for (size_t u = 0; u < unique_count && st == DATAMUNGE_OK; ++u) {
      const size_t i = unique[u];
      if (i == t.a || i == t.b || i == t.c) continue;
      if ((st = add(out->circle_tests, 1, &out->circle_tests)) != DATAMUNGE_OK) break;
      int s = 0;
      if ((st = datamunge_geometry_incircle_sign(points[t.a], points[t.b], points[t.c], points[i], &s)) != DATAMUNGE_OK)
        break;
      st = add(out->interior_violations, s > 0, &out->interior_violations);
    }
  }
  datamunge_free(canonical);
  return st;
}

datamunge_status datamunge_geometry_delaunay_analyze(const pt* points, size_t n, const tri* triangles, size_t count,
                                                     size_t max_tests, datamunge_geometry_DelaunayAnalysis* out) {
  DATAMUNGE_TRY(validate(points, n));
  size_t* unique = NULL;
  size_t* rep = NULL;
  unsigned char* used = NULL;
  size_t unique_count = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (n) {
    unique = (size_t*)datamunge_alloc(n * sizeof(size_t));
    rep = (size_t*)datamunge_alloc(n * sizeof(size_t));
    used = (unsigned char*)datamunge_calloc(n, 1);
    if (!unique || !rep || !used) st = oom();
    else st = normalize(points, n, unique, &unique_count, rep);
  }
  datamunge_geometry_DelaunayAnalysis r;
  memset(&r, 0, sizeof r);
  r.distinct_points = unique_count;
  r.triangles = count;
  r.minimum_angle_degrees = NAN;
  kmap seen, edges;
  memset(&seen, 0, sizeof seen);
  memset(&edges, 0, sizeof edges);
  if (st == DATAMUNGE_OK) st = analyze(points, n, triangles, count, max_tests, rep, unique_count, unique, &seen, &edges, used, &r);
  kmap_free(&seen);
  kmap_free(&edges);
  datamunge_free(unique);
  datamunge_free(rep);
  datamunge_free(used);
  if (st != DATAMUNGE_OK) return st;
  *out = r;
  return DATAMUNGE_OK;
}

/* Standard-specified generate_canonical<double, 53> over 32-bit words, scaled to [0, extent). */
static double canonical_uniform(datamunge_random_MersenneTwister32* e, double extent) {
  const double r = 4294967296.0;
  double sum = 0, scale = 1;
  for (int k = 0; k < 2; ++k) {
    sum += (double)datamunge_random_MersenneTwister32_next(e) * scale;
    scale *= r;
  }
  double u = sum / scale;
  if (u >= 1) u = nextafter(1.0, 0.0);
  return u * (extent - 0.0) + 0.0;
}

datamunge_status datamunge_geometry_delaunay_uniform_cloud(size_t count, uint32_t seed, double extent,
                                                           size_t max_points, pt** out) {
  *out = NULL;
  if (!isfinite(extent) || extent <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Delaunay cloud extent must be finite and positive");
  DATAMUNGE_TRY(cap(count, max_points));
  if (!count) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(pt)) return oom();
  pt* p = (pt*)datamunge_alloc(count * sizeof(pt));
  if (!p) return oom();
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, seed);
  for (size_t i = 0; i < count; ++i) {
    double* coordinate[2] = {&p[i].x, &p[i].y};
    for (int k = 0; k < 2; ++k) *coordinate[k] = canonical_uniform(&engine, extent);
  }
  *out = p;
  return DATAMUNGE_OK;
}
