/** @file blast.c
 *  @brief Indexed exact-word seeding and checked ungapped X-drop extension (see blast.h).
 */
#include <datamunge/algorithms/blast.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "BLAST: out of memory"); }

static datamunge_status validate_words(size_t nq, size_t nd, int word_size) {
  if (word_size <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BLAST word_size must be positive");
  if (nq > (size_t)INT_MAX || nd > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "BLAST byte coordinates exceed INT_MAX");
  return DATAMUNGE_OK;
}

static datamunge_status validate_scoring(int match, int mismatch, int xdrop) {
  if (match <= 0 || mismatch >= 0 || xdrop < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BLAST requires match>0, mismatch<0 and xdrop>=0");
  return DATAMUNGE_OK;
}

/* ---- seeding: database word starts sorted by (word bytes, offset) ---- */

/* Seed consumer; a non-OK status (already reported) aborts the visit. */
typedef datamunge_status (*seed_fn)(void* ctx, datamunge_algorithms_BlastSeed seed);

static int word_cmp(const char* db, int w, int a, int b) {
  const int c = memcmp(db + a, db + b, (size_t)w);
  return c ? c : (a < b ? -1 : (a > b ? 1 : 0));
}

/* Bottom-up merge sort of database offsets (total order, so the result is unique). */
static void sort_words(int* idx, int* tmp, size_t n, const char* db, int w) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, k = lo;
      while (a < mid && b < hi) tmp[k++] = word_cmp(db, w, idx[b], idx[a]) < 0 ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/* Visits seeds by query offset, then database offset. */
static datamunge_status visit_seeds(const char* q, int nq, const char* db, int nd, int w, seed_fn emit, void* ctx) {
  if (w > nq || w > nd) return DATAMUNGE_OK;
  const size_t n = (size_t)(nd - w) + 1;
  int* idx = datamunge_alloc(n * sizeof *idx);
  int* tmp = datamunge_alloc(n * sizeof *tmp);
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) idx[i] = (int)i;
  sort_words(idx, tmp, n, db, w);
  datamunge_status st = DATAMUNGE_OK;
  for (int qi = 0; qi <= nq - w && st == DATAMUNGE_OK; ++qi) {
    /* First database word >= the query word. */
    size_t lo = 0, hi = n;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (memcmp(db + idx[mid], q + qi, (size_t)w) < 0) lo = mid + 1;
      else hi = mid;
    }
    for (size_t k = lo; k < n && memcmp(db + idx[k], q + qi, (size_t)w) == 0; ++k) {
      const datamunge_algorithms_BlastSeed s = {qi, idx[k]};
      st = emit(ctx, s);
      if (st != DATAMUNGE_OK) break;
    }
  }
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}

typedef struct seed_list {
  datamunge_algorithms_BlastSeed* a;
  size_t n, cap;
} seed_list;

static datamunge_status collect_seed(void* ctx, datamunge_algorithms_BlastSeed seed) {
  seed_list* l = ctx;
  if (l->n == l->cap) {
    const size_t cap = l->cap ? 2 * l->cap : 64;
    datamunge_algorithms_BlastSeed* a = datamunge_realloc(l->a, cap * sizeof *a);
    if (!a) return no_memory();
    l->a = a;
    l->cap = cap;
  }
  l->a[l->n++] = seed;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_blast_seeds(const char* query, size_t query_size, const char* db, size_t db_size,
                                                  int word_size, datamunge_algorithms_BlastSeed** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(validate_words(query_size, db_size, word_size));
  seed_list l = {NULL, 0, 0};
  const datamunge_status st = visit_seeds(query, (int)query_size, db, (int)db_size, word_size, collect_seed, &l);
  if (st != DATAMUNGE_OK) {
    datamunge_free(l.a);
    return st;
  }
  *out = l.a;
  *count = l.n;
  return DATAMUNGE_OK;
}

/* ---- extension ---- */

typedef struct step_list {
  datamunge_algorithms_BlastExtensionStep* a;
  size_t n, cap;
} step_list;

static bool push_step(step_list* l, const datamunge_algorithms_BlastExtensionStep* s) {
  if (l->n == l->cap) {
    const size_t cap = l->cap ? 2 * l->cap : 64;
    datamunge_algorithms_BlastExtensionStep* a = datamunge_realloc(l->a, cap * sizeof *a);
    if (!a) return false;
    l->a = a;
    l->cap = cap;
  }
  l->a[l->n++] = *s;
  return true;
}

static datamunge_status extend(const char* q, int nq, const char* db, int nd, datamunge_algorithms_BlastSeed seed, int w,
                               int match, int mismatch, int xdrop, step_list* steps, datamunge_algorithms_HSP* out) {
  int64_t gains[2] = {0, 0};
  int lengths[2] = {0, 0};
  for (int side = 0; side < 2; ++side) {
    const bool left = side == 1;
    int available;
    if (left) {
      available = seed.query_start < seed.db_start ? seed.query_start : seed.db_start;
    } else {
      const int a = nq - seed.query_start - w, b = nd - seed.db_start - w;
      available = a < b ? a : b;
    }
    int64_t running = 0;
    for (int offset = 0; offset < available; ++offset) {
      const int qi = left ? seed.query_start - 1 - offset : seed.query_start + w + offset;
      const int di = left ? seed.db_start - 1 - offset : seed.db_start + w + offset;
      const int delta = q[qi] == db[di] ? match : mismatch;
      running += delta;
      if (running > gains[side]) {
        gains[side] = running;
        lengths[side] = offset + 1;
      }
      const bool stopped = gains[side] - running > xdrop;
      if (steps) {
        const datamunge_algorithms_BlastExtensionStep s = {left, qi, di, delta, running, gains[side], stopped};
        if (!push_step(steps, &s)) return no_memory();
      }
      if (stopped) break;
    }
  }
  const int64_t score = (int64_t)w * match + gains[0] + gains[1];
  if (score > INT_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "BLAST HSP score exceeds INT_MAX");
  out->query_start = seed.query_start - lengths[1];
  out->db_start = seed.db_start - lengths[1];
  out->length = w + lengths[0] + lengths[1];
  out->score = (int)score;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BlastExtensionTrace_free(datamunge_algorithms_BlastExtensionTrace* t) {
  if (!t) return;
  datamunge_free(t->steps);
  t->steps = NULL;
  t->step_count = 0;
}

datamunge_status datamunge_algorithms_blast_extend_trace(const char* query, size_t query_size, const char* db,
                                                         size_t db_size, datamunge_algorithms_BlastSeed seed,
                                                         int word_size, int match, int mismatch, int xdrop,
                                                         datamunge_algorithms_BlastExtensionTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(validate_words(query_size, db_size, word_size));
  DATAMUNGE_TRY(validate_scoring(match, mismatch, xdrop));
  const int nq = (int)query_size, nd = (int)db_size;
  if (seed.query_start < 0 || seed.db_start < 0 || word_size > nq || word_size > nd ||
      seed.query_start > nq - word_size || seed.db_start > nd - word_size ||
      memcmp(query + seed.query_start, db + seed.db_start, (size_t)word_size) != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BLAST trace requires an in-range exact seed");
  step_list steps = {NULL, 0, 0};
  out->seed = seed;
  const datamunge_status st = extend(query, nq, db, nd, seed, word_size, match, mismatch, xdrop, &steps, &out->hsp);
  if (st != DATAMUNGE_OK) {
    datamunge_free(steps.a);
    memset(out, 0, sizeof *out);
    return st;
  }
  out->steps = steps.a;
  out->step_count = steps.n;
  return DATAMUNGE_OK;
}

/* ---- search ---- */

typedef struct search {
  const char *q, *db;
  int nq, nd, w, match, mismatch, xdrop, min_score;
  datamunge_algorithms_HSP* hsps;
  size_t n, cap;
  size_t* best_on_diagonal; /* index by db_start - query_start + nq; SIZE_MAX if none */
} search;

static datamunge_status consume(void* ctx, datamunge_algorithms_BlastSeed seed) {
  search* s = ctx;
  datamunge_algorithms_HSP hsp;
  DATAMUNGE_TRY(extend(s->q, s->nq, s->db, s->nd, seed, s->w, s->match, s->mismatch, s->xdrop, NULL, &hsp));
  if (hsp.score < s->min_score) return DATAMUNGE_OK;
  size_t* slot = &s->best_on_diagonal[(size_t)((int64_t)hsp.db_start - hsp.query_start + s->nq)];
  if (*slot == SIZE_MAX) {
    if (s->n == s->cap) {
      const size_t cap = s->cap ? 2 * s->cap : 64;
      datamunge_algorithms_HSP* a = datamunge_realloc(s->hsps, cap * sizeof *a);
      if (!a) return no_memory();
      s->hsps = a;
      s->cap = cap;
    }
    *slot = s->n;
    s->hsps[s->n++] = hsp;
  } else if (hsp.score > s->hsps[*slot].score) {
    s->hsps[*slot] = hsp;
  }
  return DATAMUNGE_OK;
}

static int cmp_hsp(const void* x, const void* y) {
  const datamunge_algorithms_HSP* a = x;
  const datamunge_algorithms_HSP* b = y;
  if (a->score != b->score) return a->score > b->score ? -1 : 1;
  if (a->query_start != b->query_start) return a->query_start < b->query_start ? -1 : 1;
  if (a->db_start != b->db_start) return a->db_start < b->db_start ? -1 : 1;
  if (a->length != b->length) return a->length < b->length ? -1 : 1;
  return 0;
}

datamunge_status datamunge_algorithms_blast_search(const char* query, size_t query_size, const char* db, size_t db_size,
                                                   int word_size, int match, int mismatch, int xdrop, int min_score,
                                                   datamunge_algorithms_HSP** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(validate_words(query_size, db_size, word_size));
  DATAMUNGE_TRY(validate_scoring(match, mismatch, xdrop));
  search s;
  memset(&s, 0, sizeof s);
  s.q = query;
  s.db = db;
  s.nq = (int)query_size;
  s.nd = (int)db_size;
  s.w = word_size;
  s.match = match;
  s.mismatch = mismatch;
  s.xdrop = xdrop;
  s.min_score = min_score;
  const size_t diagonals = query_size + db_size + 1;
  s.best_on_diagonal = datamunge_alloc(diagonals * sizeof *s.best_on_diagonal);
  if (!s.best_on_diagonal) return no_memory();
  for (size_t i = 0; i < diagonals; ++i) s.best_on_diagonal[i] = SIZE_MAX;
  const datamunge_status st = visit_seeds(query, s.nq, db, s.nd, word_size, consume, &s);
  datamunge_free(s.best_on_diagonal);
  if (st != DATAMUNGE_OK) {
    datamunge_free(s.hsps);
    return st;
  }
  if (s.n > 1) qsort(s.hsps, s.n, sizeof *s.hsps, cmp_hsp);
  *out = s.hsps;
  *count = s.n;
  return DATAMUNGE_OK;
}
