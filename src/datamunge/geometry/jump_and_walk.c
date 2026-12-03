/** @file jump_and_walk.c
 *  @brief Checked mesh incidence and the sampled exact-sign walk (jump_and_walk.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/geometry/jump_and_walk.h>
#include <datamunge/geometry/orientation.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "../base/u64map.h"

datamunge_status datamunge_geometry_locator_edge_key(size_t u, size_t v, uint64_t* out) {
  if (u > UINT32_MAX || v > UINT32_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator packed endpoint");
  if (u > v) {
    const size_t t = u;
    u              = v;
    v              = t;
  }
  *out = ((uint64_t)u << 32) | (uint64_t)v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_locator_other_face(const int faces[2], size_t triangle_count, int from, int* out) {
  if (from < 0 || (size_t)from >= triangle_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator from face");
  if (faces[0] == from) {
    *out = faces[1];
    return DATAMUNGE_OK;
  }
  if (faces[1] == from) {
    *out = faces[0];
    return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator edge not incident to from");
}

void datamunge_geometry_LocatorTable_free(datamunge_geometry_LocatorTable* table) {
  if (!table) return;
  datamunge_free(table->edges);
  datamunge_free(table->sorted_keys);
  datamunge_free(table->sorted_index);
  memset(table, 0, sizeof *table);
}

/** @brief Sorts (keys, index) by key (distinct keys) with a bottom-up merge sort. */
static void sort_keys(uint64_t* keys, size_t* index, uint64_t* tk, size_t* ti, size_t n) {
  size_t width;
  for (width = 1; width < n; width *= 2) {
    size_t lo;
    for (lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi  = lo + 2 * width < n ? lo + 2 * width : n;
      size_t       i = lo, j = mid, k = lo;
      while (i < mid && j < hi) {
        if (keys[j] < keys[i]) {
          tk[k]   = keys[j];
          ti[k++] = index[j++];
        } else {
          tk[k]   = keys[i];
          ti[k++] = index[i++];
        }
      }
      while (i < mid) {
        tk[k]   = keys[i];
        ti[k++] = index[i++];
      }
      while (j < hi) {
        tk[k]   = keys[j];
        ti[k++] = index[j++];
      }
    }
    memcpy(keys, tk, n * sizeof *keys);
    memcpy(index, ti, n * sizeof *index);
    if (width > n / 2) break;
  }
}

datamunge_status datamunge_geometry_locator_build(const datamunge_geometry_Point2D* points, size_t n,
                                                  const datamunge_geometry_Triangle* ts, size_t m, size_t max_records,
                                                  datamunge_geometry_LocatorTable* out) {
  const size_t     maximum = (size_t)-1;
  datamunge_u64map map;
  datamunge_status st = DATAMUNGE_OK;
  double           max_abs = 1;
  size_t           i;
  uint64_t*        tk = NULL;
  size_t*          ti = NULL;
  memset(out, 0, sizeof *out);
  for (i = 0; i < n; ++i) {
    const double ax = fabs(points[i].x), ay = fabs(points[i].y);
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator nonfinite point");
    /* std::max({max_abs, |x|, |y|}): first largest by operator<. */
    if (max_abs < ax) max_abs = ax;
    if (max_abs < ay) max_abs = ay;
  }
  if (m > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator triangle ids");
  for (i = 0; i < m; ++i) {
    const datamunge_geometry_Triangle* t = &ts[i];
    int                                s;
    if (t->a >= n || t->b >= n || t->c >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator face index");
    if (t->a > UINT32_MAX || t->b > UINT32_MAX || t->c > UINT32_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator packed point id");
    DATAMUNGE_TRY(datamunge_geometry_orientation_sign(points[t->a], points[t->b], points[t->c], &s));
    if (s <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator requires strict CCW faces");
  }
  if (m > maximum - n || m > maximum / 3) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator complete shape overflow");
  if (max_records && n + m > max_records) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator complete mesh ceiling");
  out->triangle_count = m;
  out->max_abs        = max_abs;
  if (m == 0) return DATAMUNGE_OK;
  out->edges = (datamunge_geometry_LocatorEdge*)datamunge_alloc(3 * m * sizeof *out->edges);
  if (!out->edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "locator: out of memory");
  datamunge_u64map_init(&map);
  for (i = 0; i < m && st == DATAMUNGE_OK; ++i) {
    const datamunge_geometry_Triangle* t     = &ts[i];
    const size_t                       vs[3] = {t->a, t->b, t->c};
    int                                k;
    for (k = 0; k < 3; ++k) {
      const size_t u = vs[k], v = vs[(k + 1) % 3];
      uint64_t     code     = 0;
      size_t       existing = 0;
      int          inserted = 0;
      (void)datamunge_geometry_locator_edge_key(u, v, &code); /* ids checked above */
      st = datamunge_u64map_emplace(&map, code, out->edge_count, &existing, &inserted);
      if (st != DATAMUNGE_OK) break;
      if (inserted) {
        out->edges[out->edge_count].key        = code;
        out->edges[out->edge_count].faces[0]   = (int)i;
        out->edges[out->edge_count++].faces[1] = -1;
      } else {
        datamunge_geometry_LocatorEdge*    e = &out->edges[existing];
        const datamunge_geometry_Triangle* o;
        size_t                             ov[3];
        int                                j, opposite = 0;
        if (e->faces[1] >= 0) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator nonmanifold edge");
          break;
        }
        o     = &ts[e->faces[0]];
        ov[0] = o->a;
        ov[1] = o->b;
        ov[2] = o->c;
        for (j = 0; j < 3; ++j)
          if (ov[j] == v && ov[(j + 1) % 3] == u) opposite = 1;
        if (!opposite) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator shared edge direction");
          break;
        }
        e->faces[1] = (int)i;
      }
    }
  }
  datamunge_u64map_free(&map);
  if (st == DATAMUNGE_OK) {
    const size_t c    = out->edge_count;
    out->sorted_keys  = (uint64_t*)datamunge_alloc(c * sizeof *out->sorted_keys);
    out->sorted_index = (size_t*)datamunge_alloc(c * sizeof *out->sorted_index);
    tk                = (uint64_t*)datamunge_alloc(c * sizeof *tk);
    ti                = (size_t*)datamunge_alloc(c * sizeof *ti);
    if (!out->sorted_keys || !out->sorted_index || !tk || !ti) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "locator: out of memory");
    } else {
      for (i = 0; i < c; ++i) {
        out->sorted_keys[i]  = out->edges[i].key;
        out->sorted_index[i] = i;
      }
      sort_keys(out->sorted_keys, out->sorted_index, tk, ti, c);
    }
    datamunge_free(tk);
    datamunge_free(ti);
  }
  if (st != DATAMUNGE_OK) datamunge_geometry_LocatorTable_free(out);
  return st;
}

datamunge_status datamunge_geometry_locator_table_neighbor(void* user, size_t u, size_t v, int from, int* out) {
  const datamunge_geometry_LocatorTable* t = (const datamunge_geometry_LocatorTable*)user;
  uint64_t                               code;
  size_t                                 lo = 0, hi;
  if (from < 0 || (size_t)from >= t->triangle_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator from face");
  DATAMUNGE_TRY(datamunge_geometry_locator_edge_key(u, v, &code));
  hi = t->edge_count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (t->sorted_keys[mid] < code)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == t->edge_count || t->sorted_keys[lo] != code) {
    *out = -1;
    return DATAMUNGE_OK;
  }
  return datamunge_geometry_locator_other_face(t->edges[t->sorted_index[lo]].faces, t->triangle_count, from, out);
}

void datamunge_geometry_LocateTrace_free(datamunge_geometry_LocateTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->samples);
  datamunge_free(trace->steps);
  datamunge_free(trace->tests);
  memset(trace, 0, sizeof *trace);
}

/** @brief Overflow-checked counter increment. */
static datamunge_status increment(size_t* n) {
  if (*n == (size_t)-1) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator counter overflow");
  ++*n;
  return DATAMUNGE_OK;
}

/** @brief The legacy xorshift64 step. */
static uint64_t xorshift(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

/** @brief Grows (*items, count, *cap) of @p size-byte records for one more. */
static datamunge_status reserve_one(void** items, size_t count, size_t* cap, size_t size) {
  if (count == *cap) {
    const size_t next = *cap ? 2 * *cap : 16;
    void*        grown;
    if (next > (size_t)-1 / size) return datamunge_error(DATAMUNGE_NO_MEMORY, "locator: out of memory");
    grown = datamunge_realloc(*items, next * size);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "locator: out of memory");
    *items = grown;
    *cap   = next;
  }
  return DATAMUNGE_OK;
}

/** @brief Walk state. */
typedef struct Walk {
  datamunge_geometry_LocateTrace*  out;     /**< Result. */
  datamunge_geometry_LocateOptions o;       /**< Options. */
  int                              record;  /**< Trace mode. */
  size_t                           records; /**< Admitted records. */
  size_t                           cap[3];  /**< Sample/step/test storage. */
} Walk;

/** @brief Admits one record before its operation. */
static datamunge_status admit(Walk* w) {
  if (w->record && w->o.max_events && w->records >= w->o.max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator actual record ceiling");
  return increment(&w->records);
}

/** @brief The kernel; the caller frees the trace on failure. */
static datamunge_status walk(Walk* w, const datamunge_geometry_Point2D* points, const datamunge_geometry_Triangle* tris,
                             size_t n, double max_abs, datamunge_geometry_Point2D q, uint64_t seed,
                             datamunge_geometry_LocatorNeighbor neighbor, void* user) {
  datamunge_geometry_LocateTrace*    out = w->out;
  datamunge_geometry_LocateAnalysis* a   = &out->analysis;
  datamunge_geometry_LocateWork*     wk  = &a->work;
  uint64_t                           state = seed ? seed : 0x9E3779B97F4A7C15ULL;
  size_t                             bound, count = 1, s, step;
  long double                        scale, qx, qy, best = INFINITY;
  double                             sc = max_abs;
  int                                current = 0;
  if (n == 0) return DATAMUNGE_OK;
  if (!w->o.max_steps && n > ((size_t)-1 - 16) / 4)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator default step overflow");
  bound = w->o.max_steps ? w->o.max_steps : 4 * n + 16;
  while ((uint64_t)count * count * count < n) ++count;
  if (sc < fabs(q.x)) sc = fabs(q.x);
  if (sc < fabs(q.y)) sc = fabs(q.y);
  scale = sc;
  qx    = (long double)q.x / scale;
  qy    = (long double)q.y / scale;
  for (s = 0; s < count; ++s) {
    int                                t;
    const datamunge_geometry_Triangle* tr;
    long double                        cx, cy, score;
    DATAMUNGE_TRY(admit(w));
    t = (int)(xorshift(&state) % n);
    DATAMUNGE_TRY(increment(&wk->random_draws));
    tr = &tris[t];
    cx = ((long double)points[tr->a].x / scale + (long double)points[tr->b].x / scale +
          (long double)points[tr->c].x / scale) /
         3;
    cy = ((long double)points[tr->a].y / scale + (long double)points[tr->b].y / scale +
          (long double)points[tr->c].y / scale) /
         3;
    score = (cx - qx) * (cx - qx) + (cy - qy) * (cy - qy);
    if (score < best) {
      best    = score;
      current = t;
    }
    DATAMUNGE_TRY(increment(&wk->samples));
    if (w->record) {
      void* items = out->samples;
      DATAMUNGE_TRY(reserve_one(&items, out->sample_count, &w->cap[0], sizeof *out->samples));
      out->samples                                   = (datamunge_geometry_LocateSample*)items;
      out->samples[out->sample_count].triangle       = t;
      out->samples[out->sample_count].score          = score;
      out->samples[out->sample_count].best_triangle  = current;
      out->samples[out->sample_count++].best_score   = best;
    }
  }
  a->start_triangle = current;
  for (step = 0; step < bound; ++step) {
    int                                first, moved = 0, offset;
    const datamunge_geometry_Triangle* tr;
    size_t                             vs[3];
    DATAMUNGE_TRY(admit(w));
    first = (int)(xorshift(&state) % 3);
    DATAMUNGE_TRY(increment(&wk->random_draws));
    DATAMUNGE_TRY(increment(&wk->steps));
    if (w->record) {
      void* items = out->steps;
      DATAMUNGE_TRY(reserve_one(&items, out->step_count, &w->cap[1], sizeof *out->steps));
      out->steps                                = (datamunge_geometry_LocateStep*)items;
      out->steps[out->step_count].triangle      = current;
      out->steps[out->step_count++].first_edge  = first;
    }
    tr    = &tris[current];
    vs[0] = tr->a;
    vs[1] = tr->b;
    vs[2] = tr->c;
    for (offset = 0; offset < 3; ++offset) {
      const int    k = (first + offset) % 3;
      const size_t u = vs[k], v = vs[(k + 1) % 3];
      int          sign, next = -2;
      DATAMUNGE_TRY(admit(w));
      DATAMUNGE_TRY(datamunge_geometry_orientation_sign(points[u], points[v], q, &sign));
      DATAMUNGE_TRY(increment(&wk->edge_tests));
      if (sign < 0) {
        DATAMUNGE_TRY(neighbor(user, u, v, current, &next));
        DATAMUNGE_TRY(increment(&wk->neighbor_lookups));
      }
      if (w->record) {
        void*                          items = out->tests;
        datamunge_geometry_LocateTest* t;
        DATAMUNGE_TRY(reserve_one(&items, out->test_count, &w->cap[2], sizeof *out->tests));
        out->tests  = (datamunge_geometry_LocateTest*)items;
        t           = &out->tests[out->test_count++];
        t->step     = step;
        t->triangle = current;
        t->edge     = k;
        t->u        = u;
        t->v        = v;
        t->sign     = sign;
        t->neighbor = next;
      }
      if (sign < 0) {
        if (next < 0) {
          a->stop = DATAMUNGE_GEOMETRY_LOCATE_BOUNDARY;
          return DATAMUNGE_OK;
        }
        current = next;
        DATAMUNGE_TRY(increment(&wk->crossings));
        moved = 1;
        break;
      }
    }
    if (!moved) {
      a->stop     = DATAMUNGE_GEOMETRY_LOCATE_LOCATED;
      a->triangle = current;
      return DATAMUNGE_OK;
    }
  }
  a->stop = DATAMUNGE_GEOMETRY_LOCATE_STEP_LIMIT;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_locator_execute(const datamunge_geometry_Point2D* points,
                                                    const datamunge_geometry_Triangle* tris, size_t m, double max_abs,
                                                    datamunge_geometry_Point2D q, uint64_t seed,
                                                    datamunge_geometry_LocateOptions options, int record,
                                                    datamunge_geometry_LocatorNeighbor neighbor, void* user,
                                                    datamunge_geometry_LocateTrace* out) {
  Walk             w;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  if (!isfinite(q.x) || !isfinite(q.y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator nonfinite query");
  out->analysis.query          = q;
  out->analysis.seed           = seed;
  out->analysis.start_triangle = -1;
  out->analysis.triangle       = -1;
  out->analysis.stop           = DATAMUNGE_GEOMETRY_LOCATE_EMPTY;
  memset(&w, 0, sizeof w);
  w.out    = out;
  w.o      = options;
  w.record = record != 0;
  st       = walk(&w, points, tris, m, max_abs, q, seed, neighbor, user);
  if (st != DATAMUNGE_OK) datamunge_geometry_LocateTrace_free(out);
  return st;
}

datamunge_status datamunge_geometry_locate_triangle(const datamunge_geometry_Point2D* points, size_t n,
                                                    const datamunge_geometry_Triangle* tris, size_t m,
                                                    datamunge_geometry_Point2D q, uint64_t seed, int* out) {
  datamunge_geometry_LocatorTable  table;
  datamunge_geometry_LocateTrace   trace;
  datamunge_geometry_LocateOptions o = {0, 1000000};
  datamunge_status                 st;
  DATAMUNGE_TRY(datamunge_geometry_locator_build(points, n, tris, m, 1000000, &table));
  st = datamunge_geometry_locator_execute(points, tris, m, table.max_abs, q, seed, o, 0,
                                          datamunge_geometry_locator_table_neighbor, &table, &trace);
  datamunge_geometry_LocatorTable_free(&table);
  DATAMUNGE_TRY(st);
  if (trace.analysis.stop == DATAMUNGE_GEOMETRY_LOCATE_STEP_LIMIT)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "locator walk step limit");
  *out = trace.analysis.triangle;
  return DATAMUNGE_OK;
}
