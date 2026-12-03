/* Cosine random-hyperplane LSH: seeded planes, signatures and shared query producer. */
#include <datamunge/algorithms/lsh.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include "../base/u64map.h"

#include <math.h>
#include <string.h>

typedef datamunge_algorithms_LSHQueryAnalysis Analysis;
typedef datamunge_algorithms_LSHQueryTrace Trace;
typedef datamunge_algorithms_CosineLSH Index;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status invalid(const char* msg) {
  return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", msg), DATAMUNGE_INVALID_ARGUMENT;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "LSH: geometry overflow"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc = nc > SIZE_MAX / 2 ? need : nc * 2;
  if (nc > SIZE_MAX / elem) return no_memory();
  void* p = datamunge_realloc(*data, nc * elem);
  if (!p) return no_memory();
  *data = p;
  *cap = nc;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_validate_row(const double* x, size_t size, size_t dim) {
  if (size != dim) return invalid("LSH: dimension mismatch");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(x[i])) return invalid("LSH: nonfinite coordinate");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_validate_index(const double* data, size_t rows, size_t dim, size_t tables,
                                                         size_t bits) {
  if (bits > 64 || (rows && !dim)) return invalid("LSH: nonempty rows and width at most64 required");
  for (size_t r = 0; r < rows; ++r) DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_row(data + r * dim, dim, dim));
  size_t t = 0;
  DATAMUNGE_TRY(product(rows, dim, &t));
  DATAMUNGE_TRY(product(tables, bits, &t));
  DATAMUNGE_TRY(product(t, dim, &t));
  return product(tables, rows, &t);
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_planes(size_t count, uint64_t seed, double* out) {
  if (!count) return DATAMUNGE_OK;
  datamunge_random_MersenneTwister64* engine =
      (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof(datamunge_random_MersenneTwister64));
  if (!engine) return no_memory();
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < count && !st; ++k) {
    if ((st = datamunge_random_normal(&source, &out[k]))) break;
    if (!isfinite(out[k])) st = datamunge_error(DATAMUNGE_OVERFLOW, "LSH: nonfinite generated plane");
  }
  datamunge_free(engine);
  return st;
}

static datamunge_status plane_dot(const double* x, const double* h, size_t dim, bool* scaled, double* out) {
  double dot = 0;
  for (size_t i = 0; i < dim; ++i) dot += h[i] * x[i];
  *scaled = false;
  if (isfinite(dot)) {
    *out = dot;
    return DATAMUNGE_OK;
  }
  *scaled = true;
  double scale = 0;
  for (size_t i = 0; i < dim; ++i) scale = scale < fabs(x[i]) ? fabs(x[i]) : scale;
  dot = 0;
  if (scale)
    for (size_t i = 0; i < dim; ++i) dot += h[i] * (x[i] / scale);
  if (!isfinite(dot)) return datamunge_error(DATAMUNGE_OVERFLOW, "LSH: nonfinite scaled plane sum");
  *out = dot;
  return DATAMUNGE_OK;
}

typedef struct capture {
  Trace* trace;
  size_t quota;
  size_t projection_cap, bucket_cap, candidate_cap;
} capture;

static datamunge_status admit(capture* c, size_t count) {
  Trace* t = c->trace;
  if (!t) return DATAMUNGE_OK;
  if (count > SIZE_MAX - t->captured_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LSH: capture overflow");
  if (c->quota && count > c->quota - (t->captured_entries < c->quota ? t->captured_entries : c->quota))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LSH: capture quota");
  t->captured_entries += count;
  return DATAMUNGE_OK;
}

static datamunge_status hash(const double* planes, size_t table, size_t bits, size_t dim, const double* x,
                             Analysis* work, capture* c, uint64_t* out) {
  uint64_t sig = 0;
  for (size_t bit = 0; bit < bits; ++bit) {
    bool scaled = false;
    double dot = 0;
    DATAMUNGE_TRY(plane_dot(x, planes + bit * dim, dim, &scaled, &dot));
    if (dot >= 0) sig |= (uint64_t)1 << bit;
    if (work) ++work->projections;
    if (c && c->trace) {
      DATAMUNGE_TRY(admit(c, 1));
      Trace* t = c->trace;
      DATAMUNGE_TRY(
          reserve((void**)&t->projections, &c->projection_cap, t->projection_count + 1, sizeof *t->projections));
      datamunge_algorithms_LSHProjection p = {table, bit, dot, dot >= 0, scaled};
      t->projections[t->projection_count++] = p;
    }
  }
  *out = sig;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_signature(const double* planes, size_t bits, size_t dim, const double* x,
                                                    uint64_t* out) {
  return hash(planes, 0, bits, dim, x, NULL, NULL, out);
}

datamunge_status datamunge_algorithms_lsh_cosine(const double* a, size_t a_size, const double* b, size_t b_size,
                                                 double* out) {
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_row(a, a_size, b_size));
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_row(b, b_size, a_size));
  double dot = 0, na = 0, nb = 0;
  for (size_t i = 0; i < a_size; ++i) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const double denom = sqrt(na) * sqrt(nb);
  if (isfinite(dot) && isfinite(denom) && denom > 0) {
    *out = dot / denom;
    return DATAMUNGE_OK;
  }
  double sa = 0, sb = 0;
  for (size_t i = 0; i < a_size; ++i) sa = sa < fabs(a[i]) ? fabs(a[i]) : sa;
  for (size_t i = 0; i < b_size; ++i) sb = sb < fabs(b[i]) ? fabs(b[i]) : sb;
  if (!sa || !sb) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  dot = na = nb = 0;
  for (size_t i = 0; i < a_size; ++i) {
    const double x = a[i] / sa, y = b[i] / sb;
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const double result = dot / (sqrt(na) * sqrt(nb));
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "LSH: nonfinite scaled cosine");
  *out = result < -1. ? -1. : (1. < result ? 1. : result);
  return DATAMUNGE_OK;
}

static datamunge_status query_body(const double* data, size_t rows, size_t dim, const double* planes, size_t tables,
                                   size_t bits, datamunge_algorithms_LSHLookup lookup, void* context, const double* q,
                                   size_t q_size, capture* c, Analysis* out, char* seen) {
  Trace* trace = c->trace;
  if (trace) {
    DATAMUNGE_TRY(admit(c, q_size));
    trace->query = (double*)datamunge_alloc(q_size ? q_size * sizeof(double) : 1);
    if (!trace->query) return no_memory();
    if (q_size) memcpy(trace->query, q, q_size * sizeof(double));
    trace->query_size = q_size;
  }
  out->seen_entries = rows;
  for (size_t t = 0; t < tables; ++t) {
    uint64_t key = 0;
    DATAMUNGE_TRY(hash(planes + t * bits * dim, t, bits, dim, q, out, c, &key));
    const size_t* members = NULL;
    size_t count = 0;
    bool found = false;
    DATAMUNGE_TRY(lookup(context, t, key, &members, &count, &found));
    if (!found) count = 0;
    if (trace) {
      DATAMUNGE_TRY(admit(c, 1));
      if (found) DATAMUNGE_TRY(admit(c, count));
      DATAMUNGE_TRY(reserve((void**)&trace->buckets, &c->bucket_cap, trace->bucket_count + 1, sizeof *trace->buckets));
      datamunge_algorithms_LSHBucketProbe* p = &trace->buckets[trace->bucket_count++];
      memset(p, 0, sizeof *p);
      p->table = t;
      p->signature = key;
      p->members = (size_t*)datamunge_alloc(count ? count * sizeof(size_t) : 1);
      if (!p->members) return no_memory();
      if (count) memcpy(p->members, members, count * sizeof(size_t));
      p->member_count = count;
    }
    if (!found) continue;
    for (size_t k = 0; k < count; ++k) {
      const size_t id = members[k];
      ++out->bucket_visits;
      const bool duplicate = seen[id] != 0;
      double similarity = 0;
      bool record = false;
      if (!duplicate) {
        seen[id] = 1;
        ++out->examined;
        DATAMUNGE_TRY(datamunge_algorithms_lsh_cosine(q, q_size, data + id * dim, dim, &similarity));
        record = similarity > out->similarity;
        if (record) {
          out->similarity = similarity;
          out->best = id;
        }
      }
      if (trace) {
        DATAMUNGE_TRY(admit(c, 1));
        DATAMUNGE_TRY(reserve((void**)&trace->candidates, &c->candidate_cap, trace->candidate_count + 1,
                              sizeof *trace->candidates));
        datamunge_algorithms_LSHCandidate cand = {t, id, duplicate, similarity, record};
        trace->candidates[trace->candidate_count++] = cand;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_lsh_query_with(const double* data, size_t rows, size_t dim, const double* planes,
                                                     size_t tables, size_t bits, datamunge_algorithms_LSHLookup lookup,
                                                     void* context, const double* q, size_t q_size,
                                                     size_t max_entries, Analysis* out, Trace* trace) {
  memset(out, 0, sizeof *out);
  out->best = SIZE_MAX;
  out->similarity = -2;
  if (trace) memset(trace, 0, sizeof *trace);
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_row(q, q_size, dim));
  capture c = {trace, max_entries, 0, 0, 0};
  char* seen = (char*)datamunge_calloc(rows ? rows : 1, 1);
  datamunge_status st =
      seen ? query_body(data, rows, dim, planes, tables, bits, lookup, context, q, q_size, &c, out, seen) : no_memory();
  datamunge_free(seen);
  if (st && trace) datamunge_algorithms_LSHQueryTrace_free(trace);
  if (!st && trace) trace->analysis = *out;
  return st;
}

/* ------------------------------------------------------------------ C index */

typedef struct bucket_list {
  size_t* ids;
  size_t count, cap;
} bucket_list;

struct datamunge_algorithms_LSHBuckets {
  datamunge_u64map* maps; /* per table: signature -> list index */
  bucket_list* lists;
  size_t list_count, list_cap;
  size_t tables;
};

static void buckets_free(datamunge_algorithms_LSHBuckets* b) {
  if (!b) return;
  for (size_t t = 0; t < b->tables; ++t) datamunge_u64map_free(&b->maps[t]);
  for (size_t k = 0; k < b->list_count; ++k) datamunge_free(b->lists[k].ids);
  datamunge_free(b->maps);
  datamunge_free(b->lists);
  datamunge_free(b);
}

static datamunge_status insert(datamunge_algorithms_LSHBuckets* b, size_t table, uint64_t key, size_t id) {
  size_t index = 0;
  int inserted = 0;
  DATAMUNGE_TRY(reserve((void**)&b->lists, &b->list_cap, b->list_count + 1, sizeof *b->lists));
  DATAMUNGE_TRY(datamunge_u64map_emplace(&b->maps[table], key, b->list_count, &index, &inserted));
  if (inserted) memset(&b->lists[b->list_count++], 0, sizeof *b->lists);
  bucket_list* l = &b->lists[index];
  DATAMUNGE_TRY(reserve((void**)&l->ids, &l->cap, l->count + 1, sizeof *l->ids));
  l->ids[l->count++] = id;
  return DATAMUNGE_OK;
}

static datamunge_status index_lookup(void* context, size_t table, uint64_t key, const size_t** members, size_t* count,
                                     bool* found) {
  const datamunge_algorithms_LSHBuckets* b = (const datamunge_algorithms_LSHBuckets*)context;
  size_t index = 0;
  *found = datamunge_u64map_find(&b->maps[table], key, &index) != 0;
  *members = *found ? b->lists[index].ids : NULL;
  *count = *found ? b->lists[index].count : 0;
  return DATAMUNGE_OK;
}

static datamunge_status build(Index* out) {
  out->buckets = (datamunge_algorithms_LSHBuckets*)datamunge_calloc(1, sizeof *out->buckets);
  if (!out->buckets) return no_memory();
  datamunge_algorithms_LSHBuckets* b = out->buckets;
  b->maps = (datamunge_u64map*)datamunge_alloc((out->tables ? out->tables : 1) * sizeof *b->maps);
  if (!b->maps) return no_memory();
  b->tables = out->tables;
  for (size_t t = 0; t < out->tables; ++t) datamunge_u64map_init(&b->maps[t]);
  const size_t stride = out->bits * out->dim;
  for (size_t i = 0; i < out->rows; ++i)
    for (size_t t = 0; t < out->tables; ++t) {
      uint64_t key = 0;
      DATAMUNGE_TRY(hash(out->planes + t * stride, t, out->bits, out->dim, out->data + i * out->dim, NULL, NULL, &key));
      DATAMUNGE_TRY(insert(b, t, key, i));
    }
  return DATAMUNGE_OK;
}

static datamunge_status copy_data(Index* out, const double* data, size_t rows, size_t dim) {
  out->rows = rows;
  out->dim = dim;
  const size_t n = rows * dim;
  out->data = (double*)datamunge_alloc(n ? n * sizeof(double) : 1);
  if (!out->data) return no_memory();
  if (n) memcpy(out->data, data, n * sizeof(double));
  return DATAMUNGE_OK;
}

static datamunge_status create(const double* data, size_t rows, size_t dim, size_t tables, size_t bits, uint64_t seed,
                               Index* out) {
  if (!rows) dim = 0;
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_index(data, rows, dim, tables, bits));
  DATAMUNGE_TRY(copy_data(out, data, rows, dim));
  out->tables = tables;
  out->bits = bits;
  const size_t count = tables * bits * dim;
  if (count > SIZE_MAX / sizeof(double)) return no_memory();
  out->planes = (double*)datamunge_alloc(count ? count * sizeof(double) : 1);
  if (!out->planes) return no_memory();
  DATAMUNGE_TRY(datamunge_algorithms_lsh_planes(count, seed, out->planes));
  return build(out);
}

datamunge_status datamunge_algorithms_CosineLSH_create(const double* data, size_t rows, size_t dim, size_t tables,
                                                       size_t bits, uint64_t seed, Index* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = create(data, rows, dim, tables, bits, seed, out);
  if (st) datamunge_algorithms_CosineLSH_free(out);
  return st;
}

static datamunge_status create_from_planes(const double* data, size_t rows, size_t dim, const double* planes,
                                           size_t plane_count, Index* out) {
  if (!rows) dim = 0;
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_index(data, rows, dim, 0, plane_count));
  for (size_t k = 0; k < plane_count * dim; ++k)
    if (!isfinite(planes[k])) return invalid("LSH: invalid saved plane");
  DATAMUNGE_TRY(copy_data(out, data, rows, dim));
  out->tables = 1;
  out->bits = plane_count;
  const size_t count = plane_count * dim;
  out->planes = (double*)datamunge_alloc(count ? count * sizeof(double) : 1);
  if (!out->planes) return no_memory();
  if (count) memcpy(out->planes, planes, count * sizeof(double));
  return build(out);
}

datamunge_status datamunge_algorithms_CosineLSH_create_from_planes(const double* data, size_t rows, size_t dim,
                                                                   const double* planes, size_t plane_count,
                                                                   Index* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = create_from_planes(data, rows, dim, planes, plane_count, out);
  if (st) datamunge_algorithms_CosineLSH_free(out);
  return st;
}

datamunge_status datamunge_algorithms_CosineLSH_signature(const Index* index, const double* x, size_t size,
                                                          size_t table, uint64_t* out) {
  DATAMUNGE_TRY(datamunge_algorithms_lsh_validate_row(x, size, index->dim));
  if (table >= index->tables) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "LSH: table outside index");
  return hash(index->planes + table * index->bits * index->dim, table, index->bits, index->dim, x, NULL, NULL, out);
}

datamunge_status datamunge_algorithms_CosineLSH_query_analysis(const Index* index, const double* q, size_t size,
                                                               Analysis* out) {
  return datamunge_algorithms_lsh_query_with(index->data, index->rows, index->dim, index->planes, index->tables,
                                             index->bits, index_lookup, index->buckets, q, size, 0, out, NULL);
}

datamunge_status datamunge_algorithms_CosineLSH_query_trace(const Index* index, const double* q, size_t size,
                                                            size_t max_entries, Trace* out) {
  Analysis a;
  return datamunge_algorithms_lsh_query_with(index->data, index->rows, index->dim, index->planes, index->tables,
                                             index->bits, index_lookup, index->buckets, q, size, max_entries, &a, out);
}

datamunge_status datamunge_algorithms_lsh_collision_probability(double theta, double* out) {
  const double pi = 3.14159265358979323846;
  if (!isfinite(theta) || theta < 0 || theta > pi) return invalid("LSH: angle must be finite in[0,pi]");
  *out = 1 - theta / pi;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CosineLSH_free(Index* p) {
  if (!p) return;
  datamunge_free(p->data);
  datamunge_free(p->planes);
  buckets_free(p->buckets);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_LSHQueryTrace_free(Trace* p) {
  if (!p) return;
  datamunge_free(p->query);
  datamunge_free(p->projections);
  for (size_t k = 0; k < p->bucket_count; ++k) datamunge_free(p->buckets[k].members);
  datamunge_free(p->buckets);
  datamunge_free(p->candidates);
  memset(p, 0, sizeof *p);
}
