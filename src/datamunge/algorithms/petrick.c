/** @file petrick.c
 *  @brief Distributive expansion over sorted id sets, stable size ordering (merge sort) and
 *         subset absorption (see petrick.h). */
#include <datamunge/algorithms/petrick.h>
#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Growable compressed term list. */
typedef struct pk_list {
  int* ids;
  size_t* offsets;
  size_t count, ids_size, ids_cap, off_cap;
} pk_list;

static datamunge_status pk_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Petrick: out of memory"); }

/** @brief Grows a buffer of @p elem-byte elements to hold at least @p need. */
static datamunge_status pk_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t grow = *cap ? *cap : 16;
  while (grow < need) {
    if (grow > SIZE_MAX / 2) return pk_oom();
    grow *= 2;
  }
  if (grow > SIZE_MAX / elem) return pk_oom();
  void* q = datamunge_realloc(*p, grow * elem);
  if (!q) return pk_oom();
  *p = q;
  *cap = grow;
  return DATAMUNGE_OK;
}

/** @brief Appends a term of @p n ids. */
static datamunge_status pk_push(pk_list* l, const int* ids, size_t n) {
  if (l->count == 0) {
    DATAMUNGE_TRY(pk_grow((void**)&l->offsets, &l->off_cap, 1, sizeof(size_t)));
    l->offsets[0] = 0;
  }
  if (n > SIZE_MAX - l->ids_size) return pk_oom();
  DATAMUNGE_TRY(pk_grow((void**)&l->ids, &l->ids_cap, l->ids_size + n, sizeof(int)));
  DATAMUNGE_TRY(pk_grow((void**)&l->offsets, &l->off_cap, l->count + 2, sizeof(size_t)));
  if (n) memcpy(l->ids + l->ids_size, ids, n * sizeof(int));
  l->ids_size += n;
  l->offsets[++l->count] = l->ids_size;
  return DATAMUNGE_OK;
}

static void pk_list_free(pk_list* l) {
  datamunge_free(l->ids);
  datamunge_free(l->offsets);
  memset(l, 0, sizeof *l);
}

static size_t pk_size(const pk_list* l, size_t k) { return l->offsets[k + 1] - l->offsets[k]; }
static const int* pk_at(const pk_list* l, size_t k) { return l->ids + l->offsets[k]; }

/** @brief Adds @p add to a cumulative counter under @p cap. */
static datamunge_status pk_admit(size_t* n, size_t add, size_t cap) {
  if (add > SIZE_MAX - *n || (cap && (*n > cap || add > cap - *n)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Petrick work/history policy");
  *n += add;
  return DATAMUNGE_OK;
}

/** @brief Whether sorted @p a includes every element of sorted @p b. */
static bool pk_includes(const int* a, size_t na, const int* b, size_t nb) {
  size_t i = 0, j = 0;
  while (j < nb) {
    if (i == na || b[j] < a[i]) return false;
    if (!(a[i] < b[j])) ++j;
    ++i;
  }
  return true;
}

/** @brief Stable merge sort of term indices by size. */
static void pk_sort(size_t* idx, size_t* tmp, size_t n, const pk_list* l) {
  if (n < 2) return;
  const size_t mid = n / 2;
  pk_sort(idx, tmp, mid, l);
  pk_sort(idx + mid, tmp, n - mid, l);
  size_t i = 0, j = mid, k = 0;
  while (i < mid && j < n) {
    if (pk_size(l, idx[j]) < pk_size(l, idx[i])) tmp[k++] = idx[j++];
    else tmp[k++] = idx[i++];
  }
  while (i < mid) tmp[k++] = idx[i++];
  while (j < n) tmp[k++] = idx[j++];
  memcpy(idx, tmp, n * sizeof *idx);
}

/** @brief Moves a growable list into a public term list. */
static void pk_publish(pk_list* l, datamunge_algorithms_PetrickTerms* out) {
  out->ids = l->ids;
  out->offsets = l->offsets;
  out->count = l->count;
  memset(l, 0, sizeof *l);
}

void datamunge_algorithms_PetrickTrace_free(datamunge_algorithms_PetrickTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->minimal_covers.ids);
  datamunge_free(trace->minimal_covers.offsets);
  datamunge_free(trace->stages);
  datamunge_free(trace->stage_terms.ids);
  datamunge_free(trace->stage_terms.offsets);
  memset(trace, 0, sizeof *trace);
}

/** @brief Shared expansion; records stages when @p capture. */
static datamunge_status pk_solve(const int* const* chart, const size_t* sizes, size_t count,
                                 datamunge_algorithms_PetrickOptions o, bool capture,
                                 datamunge_algorithms_PetrickTrace* r) {
  for (size_t c = 0; c < count; ++c)
    for (size_t k = 0; k < sizes[c]; ++k)
      if (chart[c][k] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Petrick ids must be nonnegative");
  datamunge_status st = DATAMUNGE_OK;
  pk_list terms = {0}, next = {0}, reduced = {0}, history = {0}, best = {0};
  size_t *idx = NULL, *tmp = NULL, idx_cap = 0, tmp_cap = 0, stage_cap = 0;
  int* scratch = NULL;
  size_t scratch_cap = 0;
  size_t retained = 0;
  if ((st = pk_push(&terms, NULL, 0)) != DATAMUNGE_OK) goto done;
  for (size_t ci = 0; ci < count; ++ci) {
    const int* clause = chart[ci];
    const size_t csize = sizes[ci];
    datamunge_algorithms_PetrickStage stage = {ci, 0, 0, 0, 0};
    next.count = next.ids_size = 0;
    for (size_t ti = 0; ti < terms.count; ++ti)
      for (size_t k = 0; k < csize; ++k) {
        if ((st = pk_admit(&r->generated, 1, o.max_candidates)) != DATAMUNGE_OK) goto done;
        ++stage.generated;
        /* Insert clause[k] into the sorted term. */
        const int* t = pk_at(&terms, ti);
        const size_t n = pk_size(&terms, ti);
        if ((st = pk_grow((void**)&scratch, &scratch_cap, n + 1, sizeof(int))) != DATAMUNGE_OK) goto done;
        const int pi = clause[k];
        size_t m = 0, j = 0;
        while (j < n && t[j] < pi) scratch[m++] = t[j++];
        if (!(j < n && t[j] == pi)) scratch[m++] = pi;
        while (j < n) scratch[m++] = t[j++];
        if ((st = pk_push(&next, scratch, m)) != DATAMUNGE_OK) goto done;
      }
    if ((st = pk_grow((void**)&idx, &idx_cap, next.count, sizeof(size_t))) != DATAMUNGE_OK) goto done;
    if ((st = pk_grow((void**)&tmp, &tmp_cap, next.count, sizeof(size_t))) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < next.count; ++k) idx[k] = k;
    pk_sort(idx, tmp, next.count, &next);
    reduced.count = reduced.ids_size = 0;
    for (size_t k = 0; k < next.count; ++k) {
      const int* t = pk_at(&next, idx[k]);
      const size_t n = pk_size(&next, idx[k]);
      bool absorbed = false;
      for (size_t s = 0; s < reduced.count; ++s)
        if (pk_includes(t, n, pk_at(&reduced, s), pk_size(&reduced, s))) {
          absorbed = true;
          break;
        }
      if (absorbed) ++stage.absorbed;
      else if ((st = pk_push(&reduced, t, n)) != DATAMUNGE_OK) goto done;
    }
    { /* terms = reduced */
      const pk_list swap = terms;
      terms = reduced;
      reduced = swap;
    }
    if (capture) {
      if ((st = pk_admit(&retained, 1, o.max_trace_entries)) != DATAMUNGE_OK) goto done;
      stage.term_begin = history.count;
      for (size_t k = 0; k < terms.count; ++k) {
        if ((st = pk_admit(&retained, 1, o.max_trace_entries)) != DATAMUNGE_OK) goto done;
        if ((st = pk_admit(&retained, pk_size(&terms, k), o.max_trace_entries)) != DATAMUNGE_OK) goto done;
        if ((st = pk_push(&history, pk_at(&terms, k), pk_size(&terms, k))) != DATAMUNGE_OK) goto done;
      }
      stage.term_count = terms.count;
      if ((st = pk_grow((void**)&r->stages, &stage_cap, r->stage_count + 1, sizeof stage)) != DATAMUNGE_OK)
        goto done;
      r->stages[r->stage_count++] = stage;
    }
    if (terms.count == 0) break;
  }
  {
    size_t min = SIZE_MAX;
    for (size_t k = 0; k < terms.count; ++k)
      if (pk_size(&terms, k) < min) min = pk_size(&terms, k);
    for (size_t k = 0; k < terms.count; ++k)
      if (pk_size(&terms, k) == min && (st = pk_push(&best, pk_at(&terms, k), min)) != DATAMUNGE_OK) goto done;
  }
  pk_publish(&best, &r->minimal_covers);
  pk_publish(&history, &r->stage_terms);
done:
  pk_list_free(&terms);
  pk_list_free(&next);
  pk_list_free(&reduced);
  pk_list_free(&history);
  pk_list_free(&best);
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(scratch);
  return st;
}

/** @brief Runs the solver into @p out, zeroing it on failure. */
static datamunge_status pk_run(const int* const* clauses, const size_t* sizes, size_t count,
                               datamunge_algorithms_PetrickOptions options, bool capture,
                               datamunge_algorithms_PetrickTrace* out) {
  memset(out, 0, sizeof *out);
  const datamunge_status st = pk_solve(clauses, sizes, count, options, capture, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PetrickTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_petrick(const int* const* clauses, const size_t* sizes, size_t count,
                                              datamunge_algorithms_PetrickTrace* out) {
  const datamunge_algorithms_PetrickOptions defaults = {1000000u, 1000000u};
  return pk_run(clauses, sizes, count, defaults, false, out);
}

datamunge_status datamunge_algorithms_petrick_trace(const int* const* clauses, const size_t* sizes, size_t count,
                                                    datamunge_algorithms_PetrickOptions options,
                                                    datamunge_algorithms_PetrickTrace* out) {
  return pk_run(clauses, sizes, count, options, true, out);
}
