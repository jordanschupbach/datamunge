/* Checked stable two-run merge and a shared tuple-heap ordinary/deduplicating K-way merge. */
#include <datamunge/algorithms/merge.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_MergeRun Run;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add(size_t* count, size_t amount) {
  if (amount > SIZE_MAX - *count)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge count overflow"), DATAMUNGE_LENGTH_ERROR;
  *count += amount;
  return DATAMUNGE_OK;
}

static bool is_sorted(const int* p, size_t n) {
  for (size_t i = 1; i < n; ++i)
    if (p[i] < p[i - 1]) return false;
  return true;
}

static datamunge_status validate(const Run* lists, size_t k, size_t* total) {
  *total = 0;
  for (size_t l = 0; l < k; ++l) {
    if (!is_sorted(lists[l].data, lists[l].size)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge unsorted run");
    DATAMUNGE_TRY(add(total, lists[l].size));
  }
  if (*total > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge output size");
  return DATAMUNGE_OK;
}

typedef struct node {
  int value;
  size_t list, index;
} node;

typedef struct heap {
  node* data;
  size_t size;
  datamunge_algorithms_MergeWork* work;
} heap;

/* Counted tuple order: a before b. */
static datamunge_status less(heap* h, const node* a, const node* b, bool* out) {
  DATAMUNGE_TRY(add(&h->work->node_comparisons, 1));
  *out = a->value != b->value ? a->value < b->value : a->list != b->list ? a->list < b->list : a->index < b->index;
  return DATAMUNGE_OK;
}

static datamunge_status heap_push(heap* h, node x) {
  size_t i = h->size++;
  while (i > 0) {
    const size_t parent = (i - 1) / 2;
    bool lt = false;
    DATAMUNGE_TRY(less(h, &x, &h->data[parent], &lt));
    if (!lt) break;
    h->data[i] = h->data[parent];
    i = parent;
  }
  h->data[i] = x;
  return DATAMUNGE_OK;
}

static datamunge_status heap_pop(heap* h) {
  const node x = h->data[--h->size];
  const size_t n = h->size;
  size_t i = 0;
  if (!n) return DATAMUNGE_OK;
  for (;;) {
    const size_t left = 2 * i + 1;
    if (left >= n) break;
    size_t child = left;
    bool lt = false;
    if (left + 1 < n) {
      DATAMUNGE_TRY(less(h, &h->data[left + 1], &h->data[left], &lt));
      if (lt) child = left + 1;
    }
    DATAMUNGE_TRY(less(h, &h->data[child], &x, &lt));
    if (!lt) break;
    h->data[i] = h->data[child];
    i = child;
  }
  h->data[i] = x;
  return DATAMUNGE_OK;
}

static datamunge_status admit(datamunge_algorithms_MergeTrace* trace, size_t amount, size_t cap) {
  if (!trace) return DATAMUNGE_OK;
  size_t next = trace->captured_entries;
  DATAMUNGE_TRY(add(&next, amount));
  if (cap && next > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge trace quota");
  trace->captured_entries = next;
  return DATAMUNGE_OK;
}

typedef struct state {
  const Run* lists;
  heap h;
  datamunge_algorithms_MergeTrace* trace;
  size_t cap, step_cap;
} state;

static datamunge_status record(state* s, int kind, int value, size_t l, size_t e, size_t before, bool emitted) {
  datamunge_algorithms_MergeTrace* t = s->trace;
  if (t->step_count == s->step_cap) {
    size_t nc = s->step_cap ? 2 * s->step_cap : 16;
    if (nc > SIZE_MAX / sizeof *t->steps) return no_memory();
    void* p = datamunge_realloc(t->steps, nc * sizeof *t->steps);
    if (!p) return no_memory();
    t->steps = (datamunge_algorithms_MergeHeapStep*)p;
    s->step_cap = nc;
  }
  datamunge_algorithms_MergeHeapStep st = {kind, value, l, e, before, s->h.size, emitted};
  t->steps[t->step_count++] = st;
  return DATAMUNGE_OK;
}

static datamunge_status push(state* s, size_t l, size_t e) {
  DATAMUNGE_TRY(admit(s->trace, 1, s->cap));
  const size_t before = s->h.size;
  node x = {s->lists[l].data[e], l, e};
  DATAMUNGE_TRY(heap_push(&s->h, x));
  DATAMUNGE_TRY(add(&s->h.work->pushes, 1));
  if (s->h.work->peak_heap < s->h.size) s->h.work->peak_heap = s->h.size;
  if (s->trace) DATAMUNGE_TRY(record(s, DATAMUNGE_ALGORITHMS_MERGE_PUSH, x.value, l, e, before, false));
  return DATAMUNGE_OK;
}

static datamunge_status run(const Run* lists, size_t k, size_t total, bool unique, datamunge_algorithms_MergeTrace* trace,
                            size_t cap, int** values, size_t* value_count, datamunge_algorithms_MergeWork* work) {
  DATAMUNGE_TRY(admit(trace, k, cap));
  DATAMUNGE_TRY(admit(trace, total, cap));
  if (trace) {
    trace->lists = (Run*)datamunge_calloc(k ? k : 1, sizeof(Run));
    if (!trace->lists) return no_memory();
    trace->list_count = k;
    for (size_t l = 0; l < k; ++l) {
      int* copy = (int*)datamunge_alloc(lists[l].size * sizeof(int));
      if (!copy) return no_memory();
      if (lists[l].size) memcpy(copy, lists[l].data, lists[l].size * sizeof(int));
      trace->lists[l].data = copy;
      trace->lists[l].size = lists[l].size;
    }
  }
  work->input_values = total;
  *values = (int*)datamunge_alloc(total * sizeof(int));
  if (!*values) return no_memory();
  state s;
  s.lists = lists;
  s.h.data = (node*)datamunge_alloc((k ? k : 1) * sizeof(node));
  s.h.size = 0;
  s.h.work = work;
  s.trace = trace;
  s.cap = cap;
  s.step_cap = 0;
  if (!s.h.data) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  for (size_t l = 0; l < k && !st; ++l)
    if (lists[l].size) st = push(&s, l, 0);
  while (!st && s.h.size) {
    if ((st = admit(trace, 1, cap))) break;
    const node top = s.h.data[0];
    const size_t before = s.h.size;
    if ((st = heap_pop(&s.h))) break;
    if ((st = add(&work->pops, 1))) break;
    const bool emit = !unique || *value_count == 0 || top.value != (*values)[*value_count - 1];
    if (emit) {
      (*values)[(*value_count)++] = top.value;
      st = add(&work->emitted, 1);
    } else
      st = add(&work->discarded_duplicates, 1);
    if (st) break;
    if (trace && (st = record(&s, DATAMUNGE_ALGORITHMS_MERGE_POP, top.value, top.list, top.index, before, emit))) break;
    if (top.index + 1 < lists[top.list].size) st = push(&s, top.list, top.index + 1);
  }
  datamunge_free(s.h.data);
  return st;
}

datamunge_status datamunge_algorithms_simple_merge(const int* a, size_t na, const int* b, size_t nb, int** out) {
  *out = NULL;
  if (!is_sorted(a, na) || !is_sorted(b, nb)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge unsorted run");
  size_t total = na;
  DATAMUNGE_TRY(add(&total, nb));
  if (total > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "merge output size");
  int* r = (int*)datamunge_alloc(total * sizeof(int));
  if (!r) return no_memory();
  size_t i = 0, j = 0, k = 0;
  while (i < na && j < nb) {
    if (b[j] < a[i]) r[k++] = b[j++];
    else r[k++] = a[i++];
  }
  while (i < na) r[k++] = a[i++];
  while (j < nb) r[k++] = b[j++];
  *out = r;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MergeAnalysis_free(datamunge_algorithms_MergeAnalysis* p) {
  if (!p) return;
  datamunge_free(p->values);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MergeTrace_free(datamunge_algorithms_MergeTrace* p) {
  if (!p) return;
  if (p->lists)
    for (size_t l = 0; l < p->list_count; ++l) datamunge_free((void*)p->lists[l].data);
  datamunge_free(p->lists);
  datamunge_free(p->values);
  datamunge_free(p->steps);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_k_way_merge_analyze(const Run* lists, size_t k, bool unique,
                                                          datamunge_algorithms_MergeAnalysis* out) {
  memset(out, 0, sizeof *out);
  size_t total = 0;
  DATAMUNGE_TRY(validate(lists, k, &total));
  datamunge_status st = run(lists, k, total, unique, NULL, 0, &out->values, &out->value_count, &out->work);
  if (st) datamunge_algorithms_MergeAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_k_way_merge_trace(const Run* lists, size_t k, bool unique, size_t max_entries,
                                                        datamunge_algorithms_MergeTrace* out) {
  memset(out, 0, sizeof *out);
  size_t total = 0;
  DATAMUNGE_TRY(validate(lists, k, &total));
  datamunge_status st = run(lists, k, total, unique, out, max_entries, &out->values, &out->value_count, &out->work);
  if (st) datamunge_algorithms_MergeTrace_free(out);
  return st;
}
