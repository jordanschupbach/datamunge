/** @file bitonic_sort.c
 *  @brief The canonical bitonic visitor, its topology, sorting and integer traces (see bitonic_sort.h).
 */
#include <datamunge/algorithms/bitonic_sort.h>
#include <datamunge/base/alloc.h>

#include <string.h>

/* Comparator consumer; returns false to abort (allocation failure). */
typedef bool (*emit_fn)(void* ctx, size_t first, size_t second, bool ascending, size_t stage);

typedef struct visit {
  emit_fn emit;
  void* ctx;
  bool ok;
} visit;

static size_t merge_visit(size_t lo, size_t n, bool ascending, size_t stage, visit* v) {
  if (n <= 1 || !v->ok) return stage;
  size_t stride = 1;
  while (stride <= (n - 1) / 2) stride *= 2;
  for (size_t i = 0; i < n - stride && v->ok; ++i) v->ok = v->emit(v->ctx, lo + i, lo + i + stride, ascending, stage);
  const size_t left = merge_visit(lo, stride, ascending, stage + 1, v);
  const size_t right = merge_visit(lo + stride, n - stride, ascending, stage + 1, v);
  return left < right ? right : left;
}

static size_t sort_visit(size_t lo, size_t n, bool ascending, size_t stage, visit* v) {
  if (n <= 1) return stage;
  const size_t half = n / 2;
  const size_t left = sort_visit(lo, half, !ascending, stage, v);
  const size_t right = sort_visit(lo + half, n - half, ascending, stage, v);
  return merge_visit(lo, n, ascending, left < right ? right : left, v);
}

/* ---- network ---- */

typedef struct collect {
  datamunge_algorithms_BitonicComparator* a;
  size_t n, cap;
} collect;

static bool collect_emit(void* ctx, size_t first, size_t second, bool ascending, size_t stage) {
  collect* c = ctx;
  if (c->n == c->cap) {
    const size_t cap = c->cap ? 2 * c->cap : 64;
    datamunge_algorithms_BitonicComparator* a = datamunge_realloc(c->a, cap * sizeof *a);
    if (!a) return false;
    c->a = a;
    c->cap = cap;
  }
  datamunge_algorithms_BitonicComparator* k = &c->a[c->n++];
  k->first = first;
  k->second = second;
  k->ascending = ascending;
  k->stage = stage;
  return true;
}

datamunge_status datamunge_algorithms_bitonic_network(size_t wires, datamunge_algorithms_BitonicComparator** out,
                                                      size_t* count, size_t* stages) {
  *out = NULL;
  *count = 0;
  *stages = 0;
  collect c = {NULL, 0, 0};
  visit v = {collect_emit, &c, true};
  const size_t depth = sort_visit(0, wires, true, 0, &v);
  datamunge_algorithms_BitonicComparator* sorted = NULL;
  size_t* start = NULL;
  if (v.ok && c.n) {
    /* Stable counting sort by stage. */
    sorted = datamunge_alloc(c.n * sizeof *sorted);
    start = datamunge_calloc(depth + 1, sizeof *start);
    v.ok = sorted && start;
    if (v.ok) {
      for (size_t i = 0; i < c.n; ++i) ++start[c.a[i].stage + 1];
      for (size_t s = 0; s < depth; ++s) start[s + 1] += start[s];
      for (size_t i = 0; i < c.n; ++i) sorted[start[c.a[i].stage]++] = c.a[i];
    }
  }
  datamunge_free(c.a);
  datamunge_free(start);
  if (!v.ok) {
    datamunge_free(sorted);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "bitonic_network: out of memory");
  }
  *out = sorted;
  *count = c.n;
  *stages = depth;
  return DATAMUNGE_OK;
}

/* ---- sorting ---- */

static bool sort_int_emit(void* ctx, size_t first, size_t second, bool ascending, size_t stage) {
  int* a = ctx;
  (void)stage;
  if (ascending == (a[first] > a[second])) {
    const int t = a[first];
    a[first] = a[second];
    a[second] = t;
  }
  return true;
}

static bool sort_double_emit(void* ctx, size_t first, size_t second, bool ascending, size_t stage) {
  double* a = ctx;
  (void)stage;
  if (ascending == (a[first] > a[second])) {
    const double t = a[first];
    a[first] = a[second];
    a[second] = t;
  }
  return true;
}

size_t datamunge_algorithms_bitonic_sort_int(int* values, size_t n) {
  visit v = {sort_int_emit, values, true};
  return sort_visit(0, n, true, 0, &v);
}

size_t datamunge_algorithms_bitonic_sort_double(double* values, size_t n) {
  visit v = {sort_double_emit, values, true};
  return sort_visit(0, n, true, 0, &v);
}

/* ---- traces ---- */

typedef struct recorder {
  int* a;
  datamunge_algorithms_BitonicStep* steps;
  size_t n, cap;
} recorder;

static bool record_emit(void* ctx, size_t first, size_t second, bool ascending, size_t stage) {
  recorder* r = ctx;
  if (r->n == r->cap) {
    const size_t cap = r->cap ? 2 * r->cap : 64;
    datamunge_algorithms_BitonicStep* s = datamunge_realloc(r->steps, cap * sizeof *s);
    if (!s) return false;
    r->steps = s;
    r->cap = cap;
  }
  datamunge_algorithms_BitonicStep* s = &r->steps[r->n++];
  s->first_before = r->a[first];
  s->second_before = r->a[second];
  s->swapped = ascending == (r->a[first] > r->a[second]);
  if (s->swapped) {
    const int t = r->a[first];
    r->a[first] = r->a[second];
    r->a[second] = t;
  }
  s->comparator.first = first;
  s->comparator.second = second;
  s->comparator.ascending = ascending;
  s->comparator.stage = stage;
  s->first_after = r->a[first];
  s->second_after = r->a[second];
  return true;
}

void datamunge_algorithms_BitonicTrace_free(datamunge_algorithms_BitonicTrace* t) {
  if (!t) return;
  datamunge_free(t->output);
  datamunge_free(t->steps);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_bitonic_sort_trace(const int* values, size_t n,
                                                         datamunge_algorithms_BitonicTrace* out) {
  memset(out, 0, sizeof *out);
  recorder r = {NULL, NULL, 0, 0};
  if (n) {
    r.a = datamunge_alloc(n * sizeof *r.a);
    if (!r.a) return datamunge_error(DATAMUNGE_NO_MEMORY, "bitonic_sort_trace: out of memory");
    memcpy(r.a, values, n * sizeof *r.a);
  }
  visit v = {record_emit, &r, true};
  const size_t depth = sort_visit(0, n, true, 0, &v);
  if (!v.ok) {
    datamunge_free(r.a);
    datamunge_free(r.steps);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "bitonic_sort_trace: out of memory");
  }
  out->output = r.a;
  out->size = n;
  out->steps = r.steps;
  out->step_count = r.n;
  out->stages = depth;
  return DATAMUNGE_OK;
}
