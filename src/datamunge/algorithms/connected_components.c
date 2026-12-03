/** @file connected_components.c
 *  @brief Two-pass union-find component labelling, records and component statistics. */
#include <datamunge/algorithms/connected_components.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "components: out of memory"); }

static datamunge_status tick(size_t* value) {
  if (*value == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: counter overflow");
  ++*value;
  return DATAMUNGE_OK;
}

static datamunge_status shape(const size_t* row_sizes, size_t row_count, size_t* cols, size_t* cells) {
  const size_t c = row_count ? row_sizes[0] : 0;
  for (size_t r = 0; r < row_count; ++r)
    if (row_sizes[r] != c) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "components: ragged image");
  if (c && row_count > SIZE_MAX / c) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: shape overflow");
  *cols = c;
  *cells = row_count * c;
  return DATAMUNGE_OK;
}

static int grow(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 16;
  if (c < need) c = need;
  if (c > SIZE_MAX / size) return 0;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

typedef struct Forest {
  int* parent;
  unsigned* rank;
  size_t size, capacity, rank_capacity;
  datamunge_algorithms_ComponentLabelWork* work;
} Forest;

static datamunge_status make(Forest* f, int* label) {
  if (f->size > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: int label exhaustion");
  if (!grow((void**)&f->parent, &f->capacity, f->size + 1, sizeof(int)) ||
      !grow((void**)&f->rank, &f->rank_capacity, f->size + 1, sizeof(unsigned)))
    return no_memory();
  const int l = (int)f->size;
  f->parent[f->size] = l;
  f->rank[f->size] = 0;
  ++f->size;
  DATAMUNGE_TRY(tick(&f->work->labels_created));
  *label = l;
  return DATAMUNGE_OK;
}

static datamunge_status find(Forest* f, int x, int* root) {
  DATAMUNGE_TRY(tick(&f->work->find_calls));
  while (f->parent[x] != x) {
    DATAMUNGE_TRY(tick(&f->work->find_steps));
    DATAMUNGE_TRY(tick(&f->work->parent_writes));
    f->parent[x] = f->parent[f->parent[x]];
    x = f->parent[x];
  }
  *root = x;
  return DATAMUNGE_OK;
}

static datamunge_status unite(Forest* f, int a, int b, datamunge_algorithms_ComponentLabelUnion* u) {
  DATAMUNGE_TRY(tick(&f->work->union_calls));
  int ra = 0, rb = 0;
  DATAMUNGE_TRY(find(f, a, &ra));
  DATAMUNGE_TRY(find(f, b, &rb));
  u->a = a;
  u->b = b;
  u->root_a = ra;
  u->root_b = rb;
  if (ra == rb) {
    u->winner = ra;
    u->loser = 0;
    u->merged = false;
    return DATAMUNGE_OK;
  }
  int winner = ra, loser = rb;
  if (f->rank[winner] < f->rank[loser] || (f->rank[winner] == f->rank[loser] && winner > loser)) {
    winner = rb;
    loser = ra;
  }
  f->parent[loser] = winner;
  DATAMUNGE_TRY(tick(&f->work->parent_writes));
  DATAMUNGE_TRY(tick(&f->work->successful_unions));
  if (f->rank[winner] == f->rank[loser]) ++f->rank[winner];
  u->winner = winner;
  u->loser = loser;
  u->merged = true;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ConnectedComponents_free(datamunge_algorithms_ConnectedComponents* components) {
  if (!components) return;
  datamunge_free(components->labels);
  memset(components, 0, sizeof *components);
}

void datamunge_algorithms_ComponentLabelAnalysis_free(datamunge_algorithms_ComponentLabelAnalysis* analysis) {
  if (!analysis) return;
  datamunge_algorithms_ConnectedComponents_free(&analysis->result);
  memset(analysis, 0, sizeof *analysis);
}

void datamunge_algorithms_ComponentLabelTrace_free(datamunge_algorithms_ComponentLabelTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_ComponentLabelAnalysis_free(&trace->analysis);
  datamunge_free(trace->provisional);
  datamunge_free(trace->cells);
  datamunge_free(trace->unions);
  datamunge_free(trace->parents);
  datamunge_free(trace->root_to_dense);
  memset(trace, 0, sizeof *trace);
}

#define FAIL(expr)                                    \
  do {                                                \
    if ((status = (expr)) != DATAMUNGE_OK) goto fail; \
  } while (0)

typedef struct Recorder {
  bool on;
  size_t max_events, records;
} Recorder;

static datamunge_status record_event(Recorder* r) {
  if (!r->on) return DATAMUNGE_OK;
  if (r->max_events && r->records >= r->max_events)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: actual event cap");
  return tick(&r->records);
}

static datamunge_status run(const int* const* image, const size_t* row_sizes, size_t rows, bool eight,
                            datamunge_algorithms_ComponentLabelOptions options, bool record,
                            datamunge_algorithms_ComponentLabelTrace* out) {
  memset(out, 0, sizeof *out);
  size_t cols = 0, cells = 0;
  DATAMUNGE_TRY(shape(row_sizes, rows, &cols, &cells));
  if (options.max_cells && cells > options.max_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: complete cell cap");
  datamunge_status status = DATAMUNGE_OK;
  datamunge_algorithms_ConnectedComponents* result = &out->analysis.result;
  datamunge_algorithms_ComponentLabelWork* work = &out->analysis.work;
  work->validated_cells = cells;
  result->rows = rows;
  result->cols = cols;
  if (cells > SIZE_MAX / sizeof(int)) return no_memory();
  int* labels = (int*)datamunge_calloc(cells ? cells : 1, sizeof(int));
  if (!labels) return no_memory();
  result->labels = labels;
  Forest forest = {NULL, NULL, 0, 0, 0, work};
  int* remap = NULL;
  size_t cell_capacity = 0, union_capacity = 0;
  Recorder rec = {record, options.max_events, 0};
  /* Background dummy at index zero. */
  if (!grow((void**)&forest.parent, &forest.capacity, 1, sizeof(int)) ||
      !grow((void**)&forest.rank, &forest.rank_capacity, 1, sizeof(unsigned))) {
    status = no_memory();
    goto fail;
  }
  forest.parent[0] = 0;
  forest.rank[0] = 0;
  forest.size = 1;
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c) {
      FAIL(tick(&work->first_pass_cells));
      if (!image[r][c]) continue;
      FAIL(tick(&work->foreground));
      datamunge_algorithms_ComponentLabelCell event;
      memset(&event, 0, sizeof event);
      event.row = r;
      event.col = c;
      size_t nr[4], nc[4], probes = 0;
      if (r) {
        nr[probes] = r - 1;
        nc[probes++] = c;
      }
      if (c) {
        nr[probes] = r;
        nc[probes++] = c - 1;
      }
      if (eight && r && c) {
        nr[probes] = r - 1;
        nc[probes++] = c - 1;
      }
      if (eight && r && c + 1 < cols) {
        nr[probes] = r - 1;
        nc[probes++] = c + 1;
      }
      for (size_t k = 0; k < probes; ++k) {
        FAIL(tick(&work->neighbor_probes));
        const int value = labels[nr[k] * cols + nc[k]];
        if (value) {
          FAIL(tick(&work->neighbor_labels));
          event.earlier_labels[event.earlier_count++] = value;
        }
      }
      FAIL(record_event(&rec));
      event.union_begin = out->union_count;
      if (!event.earlier_count) {
        FAIL(make(&forest, &event.assigned));
        event.created = true;
      } else {
        int smallest = event.earlier_labels[0];
        for (size_t k = 1; k < event.earlier_count; ++k)
          if (event.earlier_labels[k] < smallest) smallest = event.earlier_labels[k];
        event.assigned = smallest;
        for (size_t k = 0; k < event.earlier_count; ++k) {
          FAIL(record_event(&rec));
          datamunge_algorithms_ComponentLabelUnion attempt;
          FAIL(unite(&forest, event.assigned, event.earlier_labels[k], &attempt));
          if (record) {
            if (!grow((void**)&out->unions, &union_capacity, out->union_count + 1, sizeof *out->unions)) {
              status = no_memory();
              goto fail;
            }
            out->unions[out->union_count++] = attempt;
          }
        }
      }
      labels[r * cols + c] = event.assigned;
      if (record) {
        event.union_end = out->union_count;
        if (!grow((void**)&out->cells, &cell_capacity, out->cell_count + 1, sizeof *out->cells)) {
          status = no_memory();
          goto fail;
        }
        out->cells[out->cell_count++] = event;
      }
    }
  if (record) {
    out->provisional = (int*)datamunge_alloc((cells ? cells : 1) * sizeof(int));
    if (!out->provisional) {
      status = no_memory();
      goto fail;
    }
    if (cells) memcpy(out->provisional, labels, cells * sizeof(int));
  }
  remap = (int*)datamunge_calloc(forest.size, sizeof(int));
  if (!remap) {
    status = no_memory();
    goto fail;
  }
  for (size_t k = 0; k < cells; ++k) {
    FAIL(tick(&work->second_pass_cells));
    if (!labels[k]) continue;
    int root = 0;
    FAIL(find(&forest, labels[k], &root));
    if (!remap[root]) {
      if (result->count == INT_MAX) {
        status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "components: dense label exhaustion");
        goto fail;
      }
      remap[root] = ++result->count;
    }
    labels[k] = remap[root];
    FAIL(tick(&work->remapped_cells));
  }
  if (record) {
    out->parents = forest.parent;
    out->parent_count = forest.size;
    out->root_to_dense = remap;
    forest.parent = NULL;
    remap = NULL;
  }
  datamunge_free(forest.parent);
  datamunge_free(forest.rank);
  datamunge_free(remap);
  return DATAMUNGE_OK;
fail:
  datamunge_free(forest.parent);
  datamunge_free(forest.rank);
  datamunge_free(remap);
  datamunge_algorithms_ComponentLabelTrace_free(out);
  return status;
}

datamunge_status datamunge_algorithms_connected_components(const int* const* rows, const size_t* row_sizes, size_t row_count,
                                                           bool eight_connected,
                                                           datamunge_algorithms_ConnectedComponents* out) {
  datamunge_algorithms_ComponentLabelTrace t;
  const datamunge_algorithms_ComponentLabelOptions none = {0, 0};
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(rows, row_sizes, row_count, eight_connected, none, false, &t));
  *out = t.analysis.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_connected_components_analyze(const int* const* rows, const size_t* row_sizes,
                                                                   size_t row_count, bool eight_connected,
                                                                   datamunge_algorithms_ComponentLabelOptions options,
                                                                   datamunge_algorithms_ComponentLabelAnalysis* out) {
  datamunge_algorithms_ComponentLabelTrace t;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(rows, row_sizes, row_count, eight_connected, options, false, &t));
  *out = t.analysis;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_connected_components_trace(const int* const* rows, const size_t* row_sizes,
                                                                 size_t row_count, bool eight_connected,
                                                                 datamunge_algorithms_ComponentLabelOptions options,
                                                                 datamunge_algorithms_ComponentLabelTrace* out) {
  return run(rows, row_sizes, row_count, eight_connected, options, true, out);
}

datamunge_status datamunge_algorithms_connected_component_stats(const int* const* labels, const size_t* row_sizes,
                                                                size_t rows, int count_in,
                                                                datamunge_algorithms_ConnectedComponentStats** out,
                                                                size_t* out_count) {
  *out = NULL;
  *out_count = 0;
  size_t cols = 0, cells = 0;
  DATAMUNGE_TRY(shape(row_sizes, rows, &cols, &cells));
  if (count_in < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "components: negative count");
  size_t foreground = 0;
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c) {
      const int label = labels[r][c];
      if (label < 0 || label > count_in)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "components: label outside 0..count");
      if (label) DATAMUNGE_TRY(tick(&foreground));
    }
  const size_t count = (size_t)count_in;
  if (count > foreground) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "components: more IDs than foreground");
  datamunge_status status = DATAMUNGE_OK;
  datamunge_algorithms_ConnectedComponentStats* s =
      (datamunge_algorithms_ConnectedComponentStats*)datamunge_calloc(count ? count : 1, sizeof *s);
  long double* row_sum = (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
  long double* col_sum = (long double*)datamunge_calloc(count ? count : 1, sizeof(long double));
  if (!s || !row_sum || !col_sum) {
    status = no_memory();
    goto fail;
  }
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c) {
      const int label = labels[r][c];
      if (!label) continue;
      const size_t id = (size_t)(label - 1);
      datamunge_algorithms_ConnectedComponentStats* x = &s[id];
      if (!x->area) {
        x->label = label;
        x->min_row = x->max_row = r;
        x->min_col = x->max_col = c;
      }
      FAIL(tick(&x->area));
      if (r < x->min_row) x->min_row = r;
      if (x->max_row < r) x->max_row = r;
      if (c < x->min_col) x->min_col = c;
      if (x->max_col < c) x->max_col = c;
      row_sum[id] += (long double)r;
      col_sum[id] += (long double)c;
      if (!r || labels[r - 1][c] != label) FAIL(tick(&x->perimeter4));
      if (!c || labels[r][c - 1] != label) FAIL(tick(&x->perimeter4));
      if (r + 1 == rows || labels[r + 1][c] != label) FAIL(tick(&x->perimeter4));
      if (c + 1 == cols || labels[r][c + 1] != label) FAIL(tick(&x->perimeter4));
    }
  for (size_t i = 0; i < count; ++i) {
    if (!s[i].area) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "components: missing dense ID");
      goto fail;
    }
    s[i].centroid_row = (double)(row_sum[i] / s[i].area);
    s[i].centroid_col = (double)(col_sum[i] / s[i].area);
  }
  datamunge_free(row_sum);
  datamunge_free(col_sum);
  *out = s;
  *out_count = count;
  return DATAMUNGE_OK;
fail:
  datamunge_free(s);
  datamunge_free(row_sum);
  datamunge_free(col_sum);
  return status;
}

void datamunge_algorithms_component_blobs_example(int* out) {
  enum { N = DATAMUNGE_ALGORITHMS_COMPONENT_BLOBS_SIZE };
  static const size_t rects[4][4] = {{1, 1, 3, 3}, {1, 7, 2, 10}, {6, 2, 9, 3}, {7, 7, 10, 10}};
  memset(out, 0, N * N * sizeof(int));
  for (size_t k = 0; k < 4; ++k)
    for (size_t r = rects[k][0]; r <= rects[k][2]; ++r)
      for (size_t c = rects[k][1]; c <= rects[k][3]; ++c) out[r * N + c] = 1;
}

datamunge_status datamunge_algorithms_component_checkerboard(size_t rows, size_t cols, size_t max_cells, int** out) {
  *out = NULL;
  if (!rows || !cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "checkerboard: dimensions must be positive");
  if (rows > SIZE_MAX / cols) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "checkerboard: shape overflow");
  if (max_cells && rows * cols > max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "checkerboard: complete cell cap");
  /* Same limits (and message) as the former std::vector<std::vector<int>>(rows, std::vector<int>(cols)). */
  if (cols > PTRDIFF_MAX / sizeof(int) || rows > PTRDIFF_MAX / (3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  const size_t cells = rows * cols;
  if (cells > SIZE_MAX / sizeof(int)) return no_memory();
  int* image = (int*)datamunge_alloc(cells * sizeof(int));
  if (!image) return no_memory();
  for (size_t r = 0; r < rows; ++r)
    for (size_t c = 0; c < cols; ++c) image[r * cols + c] = (r % 2) == (c % 2);
  *out = image;
  return DATAMUNGE_OK;
}
