/** @file geometric_hashing.c
 *  @brief Checked geometric hashing build, recognition and event capture. */
#include <datamunge/geometry/geometric_hashing.h>

#include <datamunge/base/alloc.h>

#include "../base/u64map.h"

#include <limits.h>
#include <math.h>
#include <string.h>

typedef datamunge_geometry_Point2D gh_pt;
typedef datamunge_geometry_GeoHashEvent gh_event;

static datamunge_status gh_point(gh_pt p) {
  if (!isfinite(p.x) || !isfinite(p.y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric hashing: finite points required");
  return DATAMUNGE_OK;
}

static datamunge_status gh_points(const gh_pt* p, size_t n) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geometric hashing: point id capacity");
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(gh_point(p[i]));
  return DATAMUNGE_OK;
}

static datamunge_status gh_quant(double quant) {
  if (!isfinite(quant) || quant <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric hashing: positive finite quant required");
  return DATAMUNGE_OK;
}

static datamunge_status gh_finite(double value) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "geometric hashing: nonfinite intermediate");
  return DATAMUNGE_OK;
}

static datamunge_status gh_inc(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geometric hashing: work capacity");
  ++*value;
  return DATAMUNGE_OK;
}

static datamunge_status gh_frame(gh_pt p, gh_pt b0, gh_pt b1, datamunge_geometry_GeoHashFrame* out) {
  const double dx = b1.x - b0.x, dy = b1.y - b0.y;
  const double L2 = dx * dx + dy * dy;
  DATAMUNGE_TRY(gh_finite(L2));
  memset(out, 0, sizeof *out);
  out->length_squared = L2;
  if (L2 < 1e-18) return DATAMUNGE_OK;
  const double ax = p.x - b0.x, ay = p.y - b0.y;
  DATAMUNGE_TRY(gh_finite(ax));
  DATAMUNGE_TRY(gh_finite(ay));
  const double nu = ax * dx + ay * dy, nv = ay * dx - ax * dy;
  DATAMUNGE_TRY(gh_finite(nu));
  DATAMUNGE_TRY(gh_finite(nv));
  const double u = nu / L2, v = nv / L2;
  DATAMUNGE_TRY(gh_finite(u));
  DATAMUNGE_TRY(gh_finite(v));
  out->u = u;
  out->v = v;
  out->valid = true;
  return DATAMUNGE_OK;
}

static datamunge_status gh_bin(double u, double v, double quant, datamunge_geometry_GeoHashBin* out) {
  const double fu = floor(u / quant), fv = floor(v / quant);
  DATAMUNGE_TRY(gh_finite(fu));
  DATAMUNGE_TRY(gh_finite(fv));
  const double low = (double)INT32_MIN, high = (double)INT32_MAX;
  if (fu < low || fu > high || fv < low || fv > high)
    return datamunge_error(DATAMUNGE_OVERFLOW, "geometric hashing: signed bin capacity");
  out->u = (int32_t)fu;
  out->v = (int32_t)fv;
  out->key = ((uint64_t)(uint32_t)out->u << 32) | (uint32_t)out->v;
  return DATAMUNGE_OK;
}

typedef struct gh_rec {
  datamunge_geometry_GeoHashEvents* out;
  size_t cap, capacity;
} gh_rec;

static datamunge_status gh_record(gh_rec* r, const gh_event* e) {
  if (!r->out) return DATAMUNGE_OK;
  if ((r->cap && r->out->count >= r->cap) || r->out->count == SIZE_MAX / sizeof(gh_event))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geometric hashing: complete event quota/capacity");
  if (r->out->count == r->capacity) {
    const size_t c = r->capacity ? r->capacity * 2 : 64;
    gh_event* grown = (gh_event*)datamunge_realloc(r->out->events, c * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
    r->out->events = grown;
    r->capacity = c;
  }
  r->out->events[r->out->count++] = *e;
  return DATAMUNGE_OK;
}

static gh_event gh_blank(datamunge_geometry_GeoHashEventKind kind) {
  gh_event e;
  memset(&e, 0, sizeof e);
  e.kind = kind;
  e.first = e.second = e.point = e.model_i = e.model_j = -1;
  return e;
}

static gh_event gh_frame_event(datamunge_geometry_GeoHashEventKind kind, int i, int j, int k,
                               const datamunge_geometry_GeoHashFrame* f) {
  gh_event e = gh_blank(kind);
  e.first = i;
  e.second = j;
  e.point = k;
  e.accepted = f->valid;
  e.u = f->u;
  e.v = f->v;
  e.squared_distance = f->length_squared;
  return e;
}

void datamunge_geometry_GeoHashTable_free(datamunge_geometry_GeoHashTable* table) {
  if (!table) return;
  datamunge_free(table->keys);
  datamunge_free(table->offsets);
  datamunge_free(table->entries);
  table->keys = NULL;
  table->offsets = NULL;
  table->entries = NULL;
  table->bin_count = 0;
}

void datamunge_geometry_GeoHashEvents_free(datamunge_geometry_GeoHashEvents* events) {
  if (!events) return;
  datamunge_free(events->events);
  events->events = NULL;
  events->count = 0;
}

/* Insertion stream: record r goes to bin bins[r]; bins are numbered by first insertion. */
typedef struct gh_stream {
  size_t* bin;
  datamunge_geometry_GeoHashBasis* basis;
  size_t n, cap;
  uint64_t* keys;   /* per bin */
  size_t* lengths;  /* per bin */
  size_t bins, bin_cap;
} gh_stream;

static datamunge_status gh_build_kernel(const gh_pt* model, size_t n, double quant, gh_stream* s, datamunge_u64map* map,
                                        datamunge_geometry_GeoHashWork* work, gh_rec* rec) {
  const int count = (int)n;
  for (int i = 0; i < count; ++i)
    for (int j = 0; j < count; ++j) {
      if (i == j) continue;
      for (int k = 0; k < count; ++k) {
        if (k == i || k == j) continue;
        datamunge_geometry_GeoHashFrame f;
        DATAMUNGE_TRY(gh_frame(model[k], model[i], model[j], &f));
        DATAMUNGE_TRY(gh_inc(&work->frame_attempts));
        {
          const gh_event e = gh_frame_event(DATAMUNGE_GEOMETRY_GEO_HASH_BUILD_FRAME, i, j, k, &f);
          DATAMUNGE_TRY(gh_record(rec, &e));
        }
        if (!f.valid) {
          DATAMUNGE_TRY(gh_inc(&work->degenerate_frames));
          continue;
        }
        datamunge_geometry_GeoHashBin b;
        DATAMUNGE_TRY(gh_bin(f.u, f.v, quant, &b));
        size_t id = 0;
        int inserted = 0;
        DATAMUNGE_TRY(datamunge_u64map_emplace(map, b.key, s->bins, &id, &inserted));
        if (inserted) {
          if (s->bins == s->bin_cap) {
            const size_t c = s->bin_cap ? s->bin_cap * 2 : 64;
            uint64_t* k2 = (uint64_t*)datamunge_realloc(s->keys, c * sizeof *k2);
            if (!k2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
            s->keys = k2;
            size_t* l2 = (size_t*)datamunge_realloc(s->lengths, c * sizeof *l2);
            if (!l2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
            s->lengths = l2;
            s->bin_cap = c;
          }
          s->keys[s->bins] = b.key;
          s->lengths[s->bins] = 0;
          id = s->bins++;
        }
        if (s->n == s->cap) {
          const size_t c = s->cap ? s->cap * 2 : 64;
          size_t* b2 = (size_t*)datamunge_realloc(s->bin, c * sizeof *b2);
          if (!b2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
          s->bin = b2;
          datamunge_geometry_GeoHashBasis* p2 =
              (datamunge_geometry_GeoHashBasis*)datamunge_realloc(s->basis, c * sizeof *p2);
          if (!p2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
          s->basis = p2;
          s->cap = c;
        }
        s->bin[s->n] = id;
        s->basis[s->n].first = i;
        s->basis[s->n].second = j;
        ++s->n;
        ++s->lengths[id];
        DATAMUNGE_TRY(gh_inc(&work->insertions));
        gh_event e = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_INSERT);
        e.first = i;
        e.second = j;
        e.point = k;
        e.key = b.key;
        e.count = s->lengths[id];
        DATAMUNGE_TRY(gh_record(rec, &e));
      }
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_build_geometric_hash(const datamunge_geometry_Point2D* model, size_t n,
                                                         double quant, size_t max_records,
                                                         datamunge_geometry_GeoHashTable* table,
                                                         datamunge_geometry_GeoHashWork* work,
                                                         datamunge_geometry_GeoHashEvents* events) {
  memset(table, 0, sizeof *table);
  memset(work, 0, sizeof *work);
  if (events) memset(events, 0, sizeof *events);
  DATAMUNGE_TRY(gh_quant(quant));
  DATAMUNGE_TRY(gh_points(model, n));
  table->quant = quant;
  gh_stream s;
  memset(&s, 0, sizeof s);
  datamunge_u64map map;
  datamunge_u64map_init(&map);
  gh_rec rec = {events, max_records, 0};
  datamunge_status st = gh_build_kernel(model, n, quant, &s, &map, work, &rec);
  datamunge_u64map_free(&map);
  if (st == DATAMUNGE_OK) {
    table->keys = (uint64_t*)datamunge_calloc(s.bins ? s.bins : 1, sizeof(uint64_t));
    table->offsets = (size_t*)datamunge_calloc(s.bins + 1, sizeof(size_t));
    table->entries = (datamunge_geometry_GeoHashBasis*)datamunge_calloc(s.n ? s.n : 1,
                                                                        sizeof(datamunge_geometry_GeoHashBasis));
    if (!table->keys || !table->offsets || !table->entries)
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
  }
  if (st == DATAMUNGE_OK) {
    table->bin_count = s.bins;
    for (size_t b = 0; b < s.bins; ++b) {
      table->keys[b] = s.keys[b];
      table->offsets[b + 1] = table->offsets[b] + s.lengths[b];
    }
    /* Stable counting placement: entries keep their insertion order within each bin. */
    for (size_t b = 0; b < s.bins; ++b) s.lengths[b] = table->offsets[b];
    for (size_t r = 0; r < s.n; ++r) table->entries[s.lengths[s.bin[r]]++] = s.basis[r];
  }
  datamunge_free(s.bin);
  datamunge_free(s.basis);
  datamunge_free(s.keys);
  datamunge_free(s.lengths);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_GeoHashTable_free(table);
    memset(work, 0, sizeof *work);
    datamunge_geometry_GeoHashEvents_free(events);
  }
  return st;
}

/* Insertion-ordered tally of packed model bases. */
typedef struct gh_tally {
  datamunge_u64map map;
  uint64_t* keys;
  int* votes;
  size_t n, cap;
} gh_tally;

static datamunge_status gh_recognize_kernel(const datamunge_geometry_GeoHashTable* table, const gh_pt* model,
                                            const gh_pt* scene, size_t m_size, double tol, int min_votes,
                                            const datamunge_u64map* bins, gh_tally* tally,
                                            datamunge_geometry_GeoMatch* best, datamunge_geometry_GeoHashWork* work,
                                            gh_rec* rec, size_t model_size) {
  const int m = (int)m_size;
  for (int a = 0; a < m; ++a)
    for (int b = 0; b < m; ++b) {
      if (a == b) continue;
      datamunge_u64map_free(&tally->map);
      datamunge_u64map_init(&tally->map);
      tally->n = 0;
      for (int k = 0; k < m; ++k) {
        if (k == a || k == b) continue;
        datamunge_geometry_GeoHashFrame f;
        DATAMUNGE_TRY(gh_frame(scene[k], scene[a], scene[b], &f));
        DATAMUNGE_TRY(gh_inc(&work->frame_attempts));
        {
          const gh_event e = gh_frame_event(DATAMUNGE_GEOMETRY_GEO_HASH_SCENE_FRAME, a, b, k, &f);
          DATAMUNGE_TRY(gh_record(rec, &e));
        }
        if (!f.valid) {
          DATAMUNGE_TRY(gh_inc(&work->degenerate_frames));
          continue;
        }
        datamunge_geometry_GeoHashBin bn;
        DATAMUNGE_TRY(gh_bin(f.u, f.v, table->quant, &bn));
        size_t bin_id = 0;
        const int hit = datamunge_u64map_find(bins, bn.key, &bin_id);
        DATAMUNGE_TRY(gh_inc(&work->bin_lookups));
        {
          gh_event e = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_LOOKUP);
          e.first = a;
          e.second = b;
          e.point = k;
          e.key = bn.key;
          e.accepted = hit != 0;
          DATAMUNGE_TRY(gh_record(rec, &e));
        }
        if (!hit) continue;
        DATAMUNGE_TRY(gh_inc(&work->bin_hits));
        for (size_t t = table->offsets[bin_id]; t < table->offsets[bin_id + 1]; ++t) {
          const datamunge_geometry_GeoHashBasis mb = table->entries[t];
          const uint64_t key = ((uint64_t)(uint32_t)mb.first << 32) | (uint32_t)mb.second;
          size_t idx = 0;
          int inserted = 0;
          DATAMUNGE_TRY(datamunge_u64map_emplace(&tally->map, key, tally->n, &idx, &inserted));
          if (inserted) {
            if (tally->n == tally->cap) {
              const size_t c = tally->cap ? tally->cap * 2 : 64;
              uint64_t* k2 = (uint64_t*)datamunge_realloc(tally->keys, c * sizeof *k2);
              if (!k2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
              tally->keys = k2;
              int* v2 = (int*)datamunge_realloc(tally->votes, c * sizeof *v2);
              if (!v2) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
              tally->votes = v2;
              tally->cap = c;
            }
            tally->keys[tally->n] = key;
            tally->votes[tally->n] = 0;
            idx = tally->n++;
          }
          int* votes = &tally->votes[idx];
          if (*votes == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geometric hashing: vote count capacity");
          ++*votes;
          DATAMUNGE_TRY(gh_inc(&work->vote_updates));
          gh_event v = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_VOTE);
          v.first = a;
          v.second = b;
          v.point = k;
          v.model_i = mb.first;
          v.model_j = mb.second;
          v.key = key;
          v.count = (size_t)*votes;
          DATAMUNGE_TRY(gh_record(rec, &v));
        }
      }
      for (size_t t = 0; t < tally->n; ++t) {
        const uint64_t key = tally->keys[t];
        const int votes = tally->votes[t];
        DATAMUNGE_TRY(gh_inc(&work->candidate_comparisons));
        gh_event e = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_CANDIDATE);
        e.first = a;
        e.second = b;
        e.key = key;
        e.count = (size_t)votes;
        e.accepted = votes > best->votes;
        e.model_i = (int)(key >> 32);
        e.model_j = (int32_t)(uint32_t)key;
        DATAMUNGE_TRY(gh_record(rec, &e));
        if (votes <= best->votes) continue;
        best->votes = votes;
        best->scene_a = a;
        best->scene_b = b;
        best->model_i = e.model_i;
        best->model_j = e.model_j;
        DATAMUNGE_TRY(gh_inc(&work->best_updates));
      }
    }
  if (best->votes < min_votes) return DATAMUNGE_OK;
  const gh_pt mi = model[best->model_i], mj = model[best->model_j];
  const gh_pt sa = scene[best->scene_a], sb = scene[best->scene_b];
  const double mdx = mj.x - mi.x, mdy = mj.y - mi.y, sdx = sb.x - sa.x, sdy = sb.y - sa.y;
  const double mL2 = mdx * mdx + mdy * mdy;
  DATAMUNGE_TRY(gh_finite(mL2));
  if (mL2 < 1e-18) return DATAMUNGE_OK;
  const double nc = sdx * mdx + sdy * mdy, ns = sdy * mdx - sdx * mdy;
  DATAMUNGE_TRY(gh_finite(nc));
  DATAMUNGE_TRY(gh_finite(ns));
  const double cs = nc / mL2, sn = ns / mL2;
  DATAMUNGE_TRY(gh_finite(cs));
  DATAMUNGE_TRY(gh_finite(sn));
  const double scale2 = cs * cs + sn * sn;
  DATAMUNGE_TRY(gh_finite(scale2));
  best->scale = sqrt(scale2);
  best->angle = atan2(sn, cs);
  best->translation.x = sa.x - (cs * mi.x - sn * mi.y);
  best->translation.y = sa.y - (sn * mi.x + cs * mi.y);
  DATAMUNGE_TRY(gh_finite(best->translation.x));
  DATAMUNGE_TRY(gh_finite(best->translation.y));
  best->found = true;
  DATAMUNGE_TRY(gh_inc(&work->recoveries));
  {
    gh_event e = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_RECOVER);
    e.first = best->scene_a;
    e.second = best->scene_b;
    e.model_i = best->model_i;
    e.model_j = best->model_j;
    e.count = (size_t)best->votes;
    e.accepted = true;
    e.cs = cs;
    e.sn = sn;
    e.scale = best->scale;
    e.angle = best->angle;
    e.translation = best->translation;
    DATAMUNGE_TRY(gh_record(rec, &e));
  }
  for (size_t i = 0; i < model_size; ++i) {
    const gh_pt p = model[i];
    DATAMUNGE_TRY(gh_inc(&work->model_points_checked));
    const double tx = cs * p.x - sn * p.y + best->translation.x, ty = sn * p.x + cs * p.y + best->translation.y;
    DATAMUNGE_TRY(gh_finite(tx));
    DATAMUNGE_TRY(gh_finite(ty));
    for (int j = 0; j < m; ++j) {
      const gh_pt q = scene[j];
      const double dx = tx - q.x, dy = ty - q.y;
      const double d2 = dx * dx + dy * dy;
      DATAMUNGE_TRY(gh_finite(d2));
      DATAMUNGE_TRY(gh_inc(&work->distance_checks));
      const bool accepted = d2 <= tol * tol;
      gh_event d = gh_blank(DATAMUNGE_GEOMETRY_GEO_HASH_DISTANCE);
      d.first = (int)i;
      d.second = j;
      d.x = tx;
      d.y = ty;
      d.squared_distance = d2;
      d.accepted = accepted;
      DATAMUNGE_TRY(gh_record(rec, &d));
      if (accepted) {
        if (best->inliers == INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "geometric hashing: inlier capacity");
        ++best->inliers;
        break;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_recognize(const datamunge_geometry_GeoHashTable* table,
                                              const datamunge_geometry_Point2D* model, size_t n,
                                              const datamunge_geometry_Point2D* scene, size_t m, double tol,
                                              int min_votes, size_t max_records, datamunge_geometry_GeoMatch* match,
                                              datamunge_geometry_GeoHashWork* work,
                                              datamunge_geometry_GeoHashEvents* events) {
  memset(match, 0, sizeof *match);
  match->model_i = match->model_j = match->scene_a = match->scene_b = -1;
  memset(work, 0, sizeof *work);
  if (events) memset(events, 0, sizeof *events);
  DATAMUNGE_TRY(gh_quant(table->quant));
  DATAMUNGE_TRY(gh_points(model, n));
  DATAMUNGE_TRY(gh_points(scene, m));
  if (!isfinite(tol) || tol < 0 || !isfinite(tol * tol) || min_votes < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "geometric hashing: finite nonnegative squared tolerance and positive votes required");
  const size_t total = table->bin_count ? table->offsets[table->bin_count] : 0;
  for (size_t t = 0; t < total; ++t) {
    const int i = table->entries[t].first, j = table->entries[t].second;
    if (i < 0 || j < 0 || i == j || (size_t)i >= n || (size_t)j >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric hashing: invalid table model basis");
  }
  datamunge_u64map bins;
  datamunge_u64map_init(&bins);
  gh_tally tally;
  memset(&tally, 0, sizeof tally);
  datamunge_u64map_init(&tally.map);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t b = 0; b < table->bin_count && st == DATAMUNGE_OK; ++b) {
    size_t existing = 0;
    int inserted = 0;
    st = datamunge_u64map_emplace(&bins, table->keys[b], b, &existing, &inserted);
  }
  gh_rec rec = {events, max_records, 0};
  if (st == DATAMUNGE_OK)
    st = gh_recognize_kernel(table, model, scene, m, tol, min_votes, &bins, &tally, match, work, &rec, n);
  datamunge_u64map_free(&bins);
  datamunge_u64map_free(&tally.map);
  datamunge_free(tally.keys);
  datamunge_free(tally.votes);
  if (st != DATAMUNGE_OK) {
    memset(match, 0, sizeof *match);
    match->model_i = match->model_j = match->scene_a = match->scene_b = -1;
    memset(work, 0, sizeof *work);
    datamunge_geometry_GeoHashEvents_free(events);
  }
  return st;
}

datamunge_status datamunge_geometry_geometric_hash_frame(datamunge_geometry_Point2D p, datamunge_geometry_Point2D b0,
                                                         datamunge_geometry_Point2D b1,
                                                         datamunge_geometry_GeoHashFrame* out) {
  DATAMUNGE_TRY(gh_point(p));
  DATAMUNGE_TRY(gh_point(b0));
  DATAMUNGE_TRY(gh_point(b1));
  return gh_frame(p, b0, b1, out);
}

datamunge_status datamunge_geometry_geometric_hash_bin(double u, double v, double quant,
                                                       datamunge_geometry_GeoHashBin* out) {
  DATAMUNGE_TRY(gh_quant(quant));
  if (!isfinite(u) || !isfinite(v))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geometric hashing: finite invariant coordinates required");
  return gh_bin(u, v, quant, out);
}

datamunge_status datamunge_geometry_geometric_transform(const datamunge_geometry_Point2D* points, size_t n,
                                                        double scale, double angle,
                                                        datamunge_geometry_Point2D translation,
                                                        datamunge_geometry_Point2D** out) {
  *out = NULL;
  DATAMUNGE_TRY(gh_points(points, n));
  DATAMUNGE_TRY(gh_point(translation));
  if (!isfinite(scale) || scale <= 0 || !isfinite(angle))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "geometric hashing: positive finite scale and finite angle required");
  const double c = scale * cos(angle), d = scale * sin(angle);
  DATAMUNGE_TRY(gh_finite(c));
  DATAMUNGE_TRY(gh_finite(d));
  gh_pt* res = (gh_pt*)datamunge_calloc(n ? n : 1, sizeof(gh_pt));
  if (!res) return datamunge_error(DATAMUNGE_NO_MEMORY, "geometric hashing: out of memory");
  for (size_t i = 0; i < n; ++i) {
    const gh_pt p = points[i];
    const double x = c * p.x - d * p.y + translation.x, y = d * p.x + c * p.y + translation.y;
    if (!isfinite(x) || !isfinite(y)) {
      datamunge_free(res);
      return datamunge_error(DATAMUNGE_OVERFLOW, "geometric hashing: nonfinite intermediate");
    }
    res[i].x = x;
    res[i].y = y;
  }
  *out = res;
  return DATAMUNGE_OK;
}
