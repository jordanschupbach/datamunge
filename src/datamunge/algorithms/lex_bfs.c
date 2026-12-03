/** @file lex_bfs.c
 *  @brief Dense Lex-BFS by ordered partition refinement and a PEO checker (see lex_bfs.h). */
#include <datamunge/algorithms/lex_bfs.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Checked addition. */
static datamunge_status lex_add(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lex-BFS count geometry");
  *value += amount;
  return DATAMUNGE_OK;
}

/** @brief Validates the graph; @p edges receives the entry count. */
static datamunge_status lex_validate(int n, const size_t* off, size_t rows, const int* targets, size_t* edges) {
  if (n < 0 || rows != (size_t)n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lex-BFS complete graph shape");
  const size_t size = rows;
  if (size && (size > SIZE_MAX / size || size > (size_t)PTRDIFF_MAX / size))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lex-BFS complete dense geometry");
  *edges = 0;
  for (size_t u = 0; u < size; ++u) {
    DATAMUNGE_TRY(lex_add(edges, off[u + 1] - off[u]));
    for (size_t e = off[u]; e < off[u + 1]; ++e)
      if (targets[e] < 0 || targets[e] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lex-BFS endpoint range");
  }
  return DATAMUNGE_OK;
}

/** @brief Builds the symmetric simple matrix. */
static unsigned char* lex_matrix(const size_t* off, size_t n, const int* targets, datamunge_algorithms_LexBFSWork* w) {
  unsigned char* m = datamunge_alloc(n ? n * n : 1);
  if (!m) return NULL;
  if (n) memset(m, 0, n * n);
  w->matrix_cells = n * n;
  for (size_t u = 0; u < n; ++u)
    for (size_t e = off[u]; e < off[u + 1]; ++e) {
      const size_t v = (size_t)targets[e];
      ++w->adjacency_entries;
      if (u != v) {
        m[u * n + v] = 1;
        m[v * n + u] = 1;
      }
    }
  return m;
}

/** @brief Grows @p *p to hold @p need elements. */
static datamunge_status lex_reserve(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 16;
  while (c < need) c = c > SIZE_MAX / 2 ? need : 2 * c;
  if (c > (size_t)PTRDIFF_MAX / elem) return DATAMUNGE_NO_MEMORY;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Partition: vertices in block order with block lengths. */
typedef struct lex_part {
  int* v;       /**< Vertices. */
  size_t* len;  /**< Block lengths. */
  size_t count; /**< Blocks. */
  size_t total; /**< Vertices. */
} lex_part;

/** @brief Capture capacities. */
typedef struct lex_caps {
  size_t stages, blocks, members; /**< Capacities. */
} lex_caps;

/** @brief Records the partition @p p as a stage. */
static datamunge_status lex_stage(datamunge_algorithms_LexBFSTrace* t, lex_caps* c, int selected, const lex_part* p) {
  DATAMUNGE_TRY(lex_reserve((void**)&t->stages, &c->stages, t->stage_count + 1, sizeof *t->stages));
  DATAMUNGE_TRY(lex_reserve((void**)&t->blocks, &c->blocks, t->block_count + p->count, sizeof *t->blocks));
  DATAMUNGE_TRY(lex_reserve((void**)&t->members, &c->members, t->member_count + p->total, sizeof *t->members));
  datamunge_algorithms_LexBFSStage* s = &t->stages[t->stage_count++];
  s->selected = selected;
  s->block_offset = t->block_count;
  s->block_count = p->count;
  size_t at = 0;
  for (size_t b = 0; b < p->count; ++b) {
    t->blocks[t->block_count].member_offset = t->member_count;
    t->blocks[t->block_count].member_count = p->len[b];
    ++t->block_count;
    memcpy(t->members + t->member_count, p->v + at, p->len[b] * sizeof(int));
    t->member_count += p->len[b];
    at += p->len[b];
  }
  return DATAMUNGE_OK;
}

/** @brief The refinement loop. */
static datamunge_status lex_run(size_t n, const unsigned char* nb, int* order, datamunge_algorithms_LexBFSWork* w,
                                datamunge_algorithms_LexBFSTrace* t) {
  lex_caps caps = {0, 0, 0};
  const size_t sz = n ? n : 1;
  int* buf = datamunge_alloc(2 * sz * sizeof(int));
  size_t* lens = datamunge_alloc(2 * sz * sizeof(size_t));
  int* in = datamunge_alloc(sz * sizeof(int));
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (!buf || !lens || !in) goto done;
  st = DATAMUNGE_OK;
  lex_part cur = {buf, lens, 0, n}, next = {buf + sz, lens + sz, 0, 0};
  for (size_t i = 0; i < n; ++i) cur.v[i] = (int)i;
  if (n) {
    cur.len[0] = n;
    cur.count = 1;
  }
  if (t && (st = lex_stage(t, &caps, -1, &cur)) != DATAMUNGE_OK) goto done;
  size_t step = 0;
  while (cur.count) {
    const int v = cur.v[cur.len[0] - 1];
    /* remove the last member of the first block */
    memmove(cur.v + cur.len[0] - 1, cur.v + cur.len[0], (cur.total - cur.len[0]) * sizeof(int));
    --cur.total;
    if (--cur.len[0] == 0) {
      memmove(cur.len, cur.len + 1, (cur.count - 1) * sizeof(size_t));
      --cur.count;
    }
    order[step] = v;
    ++w->emitted;
    next.count = 0;
    next.total = 0;
    size_t at = 0;
    for (size_t b = 0; b < cur.count; ++b) {
      ++w->blocks_scanned;
      size_t nin = 0, nrest = 0;
      for (size_t k = 0; k < cur.len[b]; ++k) {
        const int u = cur.v[at + k];
        const bool neighbor = nb[(size_t)v * n + (size_t)u] != 0;
        ++w->neighbor_tests;
        if (neighbor) in[nin++] = u;
        if (t) {
          datamunge_algorithms_LexBFSClassification* c = &t->classifications[t->classification_count++];
          c->step = step;
          c->block = b;
          c->selected = v;
          c->vertex = u;
          c->neighbor = neighbor;
        }
      }
      if (nin) {
        memcpy(next.v + next.total, in, nin * sizeof(int));
        next.total += nin;
        next.len[next.count++] = nin;
      }
      for (size_t k = 0; k < cur.len[b]; ++k) {
        const int u = cur.v[at + k];
        if (!nb[(size_t)v * n + (size_t)u]) next.v[next.total + nrest++] = u;
      }
      if (nrest) {
        next.total += nrest;
        next.len[next.count++] = nrest;
      }
      at += cur.len[b];
    }
    const lex_part swap = cur;
    cur = next;
    next = swap;
    ++step;
    if (t && (st = lex_stage(t, &caps, v, &cur)) != DATAMUNGE_OK) goto done;
  }
done:
  datamunge_free(buf);
  datamunge_free(lens);
  datamunge_free(in);
  return st;
}

datamunge_status datamunge_algorithms_lex_bfs_analyze(int n, const size_t* row_offsets, size_t row_count,
                                                      const int* targets, int* order,
                                                      datamunge_algorithms_LexBFSWork* work) {
  size_t edges;
  DATAMUNGE_TRY(lex_validate(n, row_offsets, row_count, targets, &edges));
  datamunge_algorithms_LexBFSWork w;
  memset(&w, 0, sizeof w);
  unsigned char* m = lex_matrix(row_offsets, row_count, targets, &w);
  if (!m) return DATAMUNGE_NO_MEMORY;
  const datamunge_status st = lex_run(row_count, m, order, &w, NULL);
  datamunge_free(m);
  if (st == DATAMUNGE_OK && work) *work = w;
  return st;
}

datamunge_status datamunge_algorithms_lex_bfs_trace(int n, const size_t* row_offsets, size_t row_count,
                                                    const int* targets, size_t max_entries,
                                                    datamunge_algorithms_LexBFSTrace* out) {
  memset(out, 0, sizeof *out);
  size_t capture;
  DATAMUNGE_TRY(lex_validate(n, row_offsets, row_count, targets, &capture));
  const size_t size = row_count, cells = size * size;
  DATAMUNGE_TRY(lex_add(&capture, cells));
  DATAMUNGE_TRY(lex_add(&capture, cells));
  DATAMUNGE_TRY(lex_add(&capture, size));
  DATAMUNGE_TRY(lex_add(&capture, 1));
  if (max_entries && capture > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Lex-BFS complete capture quota");
  out->captured_entries = capture;
  out->n = size;
  const size_t ncls = size ? size * (size - 1) / 2 : 0;
  datamunge_status st = DATAMUNGE_NO_MEMORY;
  if (ncls <= (size_t)PTRDIFF_MAX / sizeof *out->classifications) {
    out->classifications = datamunge_alloc(ncls ? ncls * sizeof *out->classifications : 1);
    out->order = datamunge_alloc(size ? size * sizeof(int) : 1);
    out->matrix = lex_matrix(row_offsets, size, targets, &out->work);
    if (out->classifications && out->order && out->matrix) st = lex_run(size, out->matrix, out->order, &out->work, out);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_LexBFSTrace_free(out);
    return st;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_check_perfect_elimination_order(int n, const size_t* row_offsets,
                                                                      size_t row_count, const int* targets,
                                                                      const int* order, size_t order_size,
                                                                      datamunge_algorithms_PerfectEliminationCheck* out) {
  size_t edges;
  DATAMUNGE_TRY(lex_validate(n, row_offsets, row_count, targets, &edges));
  if (order_size != row_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEO complete permutation shape");
  const size_t size = row_count;
  unsigned char* seen = datamunge_alloc(size ? size : 1);
  if (!seen) return DATAMUNGE_NO_MEMORY;
  memset(seen, 0, size ? size : 1);
  for (size_t i = 0; i < order_size; ++i) {
    const int v = order[i];
    if (v < 0 || v >= n || seen[v]) {
      datamunge_free(seen);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PEO complete permutation");
    }
    seen[v] = 1;
  }
  datamunge_free(seen);
  datamunge_algorithms_LexBFSWork w;
  memset(&w, 0, sizeof w);
  unsigned char* nb = lex_matrix(row_offsets, size, targets, &w);
  if (!nb) return DATAMUNGE_NO_MEMORY;
  datamunge_algorithms_PerfectEliminationCheck r = {true, -1, -1, -1, 0};
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < size && r.valid && st == DATAMUNGE_OK; ++i) {
    const size_t v = (size_t)order[i];
    for (size_t j = i + 1; j < size && r.valid && st == DATAMUNGE_OK; ++j)
      if (nb[v * size + (size_t)order[j]])
        for (size_t k = j + 1; k < size; ++k)
          if (nb[v * size + (size_t)order[k]]) {
            if ((st = lex_add(&r.neighbor_pairs, 1)) != DATAMUNGE_OK) break;
            if (!nb[(size_t)order[j] * size + (size_t)order[k]]) {
              r.valid = false;
              r.vertex = (int)v;
              r.left = order[j];
              r.right = order[k];
              break;
            }
          }
  }
  datamunge_free(nb);
  if (st == DATAMUNGE_OK) *out = r;
  return st;
}

void datamunge_algorithms_LexBFSTrace_free(datamunge_algorithms_LexBFSTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->matrix);
  datamunge_free(trace->stages);
  datamunge_free(trace->blocks);
  datamunge_free(trace->members);
  datamunge_free(trace->classifications);
  datamunge_free(trace->order);
  memset(trace, 0, sizeof *trace);
}
