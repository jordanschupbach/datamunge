/** @file cyk_parser.c
 *  @brief Checked compressed-id CYK kernel, complete charts and iterative first-witness parses (see cyk_parser.h). */
#include <datamunge/algorithms/cyk_parser.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Checked size sum. */
static datamunge_status cyk_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CYK: size sum overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

/** @brief Checked size product. */
static datamunge_status cyk_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CYK: size product overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

/** @brief n(n+1)/2, checked. */
static datamunge_status cyk_triangle(size_t n, size_t* out) {
  if (!n) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  size_t a = n, b = 0;
  DATAMUNGE_TRY(cyk_add(n, 1, &b));
  if (a % 2 == 0) a /= 2;
  else b /= 2;
  return cyk_mul(a, b, out);
}

/** @brief Increments a work counter. */
static datamunge_status cyk_tick(size_t* count) {
  if (*count == SIZE_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "CYK: work count overflow");
  ++*count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cyk_shape(size_t n, size_t m, size_t r, datamunge_algorithms_CykShape* out) {
  if (!m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: nonterminal count must include start");
  datamunge_algorithms_CykShape p;
  memset(&p, 0, sizeof p);
  p.input_size = n;
  p.nonterminal_count = m;
  p.binary_rule_count = r;
  DATAMUNGE_TRY(cyk_triangle(n, &p.cells));
  if (n >= 2) {
    size_t f[3] = {n - 1, n, 0};
    DATAMUNGE_TRY(cyk_add(n, 1, &f[2]));
    const size_t divisors[2] = {2, 3};
    for (int d = 0; d < 2; ++d)
      for (int k = 0; k < 3; ++k)
        if (f[k] % divisors[d] == 0) {
          f[k] /= divisors[d];
          break;
        }
    size_t t = 0;
    DATAMUNGE_TRY(cyk_mul(f[0], f[1], &t));
    DATAMUNGE_TRY(cyk_mul(t, f[2], &p.splits));
  }
  DATAMUNGE_TRY(cyk_mul(p.cells, m, &p.state_slots));
  DATAMUNGE_TRY(cyk_mul(p.splits, r, &p.max_rule_tests));
  *out = p;
  return DATAMUNGE_OK;
}

/** @brief Compiled grammar: sorted ids, per-byte terminal candidates, dense binary rules. */
typedef struct cyk_grammar {
  int* ids;
  size_t id_count;
  size_t term_offsets[257];
  size_t* terms;
  size_t (*binary)[3];
  size_t binary_count;
  size_t start;
} cyk_grammar;

/** @brief Ascending int comparison. */
static int cyk_cmp_int(const void* a, const void* b) {
  const int x = *(const int*)a, y = *(const int*)b;
  return (x > y) - (x < y);
}

/** @brief Dense index of an id known to be present. */
static size_t cyk_index(const cyk_grammar* p, int id) {
  size_t lo = 0, hi = p->id_count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (p->ids[mid] < id) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Releases a compiled grammar. */
static void cyk_grammar_free(cyk_grammar* p) {
  datamunge_free(p->ids);
  datamunge_free(p->terms);
  datamunge_free(p->binary);
  memset(p, 0, sizeof *p);
}

/** @brief Compresses ids and compiles productions. */
static datamunge_status cyk_prepare(const datamunge_algorithms_CNFGrammar* g, cyk_grammar* p) {
  memset(p, 0, sizeof *p);
  const size_t total = 1 + g->unary_count + 3 * g->binary_count;
  p->ids = datamunge_alloc(total * sizeof(int));
  p->terms = datamunge_alloc((g->unary_count ? g->unary_count : 1) * sizeof(size_t));
  p->binary = datamunge_alloc((g->binary_count ? g->binary_count : 1) * sizeof *p->binary);
  if (!p->ids || !p->terms || !p->binary) {
    cyk_grammar_free(p);
    return DATAMUNGE_NO_MEMORY;
  }
  size_t k = 0;
  p->ids[k++] = g->start;
  for (size_t i = 0; i < g->unary_count; ++i) p->ids[k++] = g->unary[i].nonterminal;
  for (size_t i = 0; i < g->binary_count; ++i)
    for (int j = 0; j < 3; ++j) p->ids[k++] = g->binary[i][j];
  qsort(p->ids, k, sizeof(int), cyk_cmp_int);
  size_t u = 0;
  for (size_t i = 0; i < k; ++i)
    if (u == 0 || p->ids[i] != p->ids[u - 1]) p->ids[u++] = p->ids[i];
  p->id_count = u;
  p->start = cyk_index(p, g->start);
  size_t counts[256] = {0};
  for (size_t i = 0; i < g->unary_count; ++i) ++counts[(unsigned char)g->unary[i].terminal];
  p->term_offsets[0] = 0;
  for (int b = 0; b < 256; ++b) p->term_offsets[b + 1] = p->term_offsets[b] + counts[b];
  size_t fill[256];
  for (int b = 0; b < 256; ++b) fill[b] = p->term_offsets[b];
  for (size_t i = 0; i < g->unary_count; ++i)
    p->terms[fill[(unsigned char)g->unary[i].terminal]++] = cyk_index(p, g->unary[i].nonterminal);
  for (size_t i = 0; i < g->binary_count; ++i)
    for (int j = 0; j < 3; ++j) p->binary[i][j] = cyk_index(p, g->binary[i][j]);
  p->binary_count = g->binary_count;
  return DATAMUNGE_OK;
}

/** @brief Membership tables and first choices of one run. */
typedef struct cyk_tables {
  unsigned char* member;
  size_t* count;
  size_t* offset;
  size_t* choice_split; /* NULL unless capturing */
  size_t* choice_rule;
} cyk_tables;

/** @brief Releases run tables. */
static void cyk_tables_free(cyk_tables* t) {
  datamunge_free(t->member);
  datamunge_free(t->count);
  datamunge_free(t->offset);
  datamunge_free(t->choice_split);
  datamunge_free(t->choice_rule);
}

/** @brief The dense membership recurrence; @p work non-NULL captures choices and counts. */
static datamunge_status cyk_run(const char* s, size_t n, const cyk_grammar* p, const datamunge_algorithms_CykShape* shape,
                                datamunge_algorithms_CykWork* work, cyk_tables* t, bool* accepted) {
  *accepted = false;
  const size_t m = p->id_count;
  if (!n) return DATAMUNGE_OK;
  /* std::vector max_size limits of the reference implementation (LP64 element sizes). */
  const size_t pmax = (size_t)PTRDIFF_MAX;
  if (shape->state_slots > pmax || shape->cells > pmax / sizeof(size_t) ||
      (work && (shape->state_slots > pmax / (2 * sizeof(size_t)) ||
                shape->cells > pmax / (2 * sizeof(size_t) + 3 * sizeof(void*)))))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CYK: chart capacity exceeded");
  t->member = datamunge_calloc(shape->state_slots ? shape->state_slots : 1, 1);
  t->count = datamunge_calloc(shape->cells, sizeof(size_t));
  t->offset = datamunge_calloc(n + 1, sizeof(size_t));
  if (!t->member || !t->count || !t->offset) return DATAMUNGE_NO_MEMORY;
  if (work) {
    t->choice_split = datamunge_calloc(shape->state_slots ? shape->state_slots : 1, sizeof(size_t));
    t->choice_rule = datamunge_calloc(shape->state_slots ? shape->state_slots : 1, sizeof(size_t));
    if (!t->choice_split || !t->choice_rule) return DATAMUNGE_NO_MEMORY;
    for (size_t i = 0; i < shape->state_slots; ++i) t->choice_rule[i] = SIZE_MAX;
  }
  unsigned char* member = t->member;
  size_t* count = t->count;
  size_t* offset = t->offset;
  size_t next = 0;
  for (size_t len = 1; len <= n; ++len) {
    offset[len] = next;
    next += n - len + 1;
  }
  for (size_t i = 0; i < n; ++i) {
    if (work) DATAMUNGE_TRY(cyk_tick(&work->terminal_lookups));
    const unsigned char byte = (unsigned char)s[i];
    for (size_t k = p->term_offsets[byte]; k < p->term_offsets[byte + 1]; ++k) {
      if (work) DATAMUNGE_TRY(cyk_tick(&work->terminal_rule_tests));
      const size_t slot = i * m + p->terms[k];
      if (!member[slot]) {
        member[slot] = 1;
        ++count[i];
        if (work) DATAMUNGE_TRY(cyk_tick(&work->new_states));
      }
    }
  }
  for (size_t len = 2; len <= n; ++len)
    for (size_t begin = 0; begin <= n - len; ++begin) {
      const size_t cell = offset[len] + begin;
      for (size_t split = 1; split < len; ++split) {
        if (work) DATAMUNGE_TRY(cyk_tick(&work->split_points));
        const size_t left = offset[split] + begin, right = offset[len - split] + begin + split;
        if (!count[left] || !count[right]) {
          if (work) DATAMUNGE_TRY(cyk_tick(&work->skipped_empty_splits));
          continue;
        }
        for (size_t r = 0; r < p->binary_count; ++r) {
          if (work) DATAMUNGE_TRY(cyk_tick(&work->binary_rule_tests));
          const size_t* rule = p->binary[r];
          if (member[left * m + rule[1]] && member[right * m + rule[2]]) {
            if (work) DATAMUNGE_TRY(cyk_tick(&work->matching_rules));
            const size_t slot = cell * m + rule[0];
            if (!member[slot]) {
              member[slot] = 1;
              ++count[cell];
              if (work) {
                t->choice_split[slot] = split;
                t->choice_rule[slot] = r;
                DATAMUNGE_TRY(cyk_tick(&work->new_states));
              }
            }
          }
        }
      }
    }
  *accepted = member[offset[n] * m + p->start] != 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cyk_recognize(const datamunge_algorithms_CNFGrammar* grammar, const char* input,
                                                    size_t input_size, bool* out) {
  *out = false;
  if (!input_size) return DATAMUNGE_OK;
  cyk_grammar p;
  DATAMUNGE_TRY(cyk_prepare(grammar, &p));
  datamunge_algorithms_CykShape shape;
  datamunge_status s = datamunge_algorithms_cyk_shape(input_size, p.id_count, p.binary_count, &shape);
  cyk_tables t = {0};
  if (s == DATAMUNGE_OK) s = cyk_run(input, input_size, &p, &shape, NULL, &t, out);
  cyk_tables_free(&t);
  cyk_grammar_free(&p);
  return s;
}

/** @brief Fills the chart of a completed capturing run. */
static datamunge_status cyk_capture(const datamunge_algorithms_CNFGrammar* g, const char* s, size_t n,
                                    const cyk_grammar* p, const cyk_tables* t, datamunge_algorithms_CykAnalysis* a,
                                    size_t cell_total) {
  const size_t m = p->id_count;
  size_t total = 0;
  for (size_t c = 0; c < cell_total; ++c) total += t->count[c];
  datamunge_algorithms_CykCell* cells = datamunge_calloc(cell_total ? cell_total : 1, sizeof *cells);
  datamunge_algorithms_CykEntry* entries = datamunge_calloc(total ? total : 1, sizeof *entries);
  a->cells = cells;
  if (!cells || !entries) {
    datamunge_free(entries);
    return DATAMUNGE_NO_MEMORY;
  }
  size_t e = 0;
  for (size_t len = 1; len <= n; ++len)
    for (size_t begin = 0; begin + len <= n; ++begin) {
      const size_t c = t->offset[len] + begin;
      cells[c].begin = begin;
      cells[c].length = len;
      cells[c].entries = entries + e;
      cells[c].entry_count = t->count[c];
      for (size_t id = 0; id < m; ++id)
        if (t->member[c * m + id]) {
          datamunge_algorithms_CykEntry* x = &entries[e++];
          const size_t split = t->choice_split[c * m + id], rule = t->choice_rule[c * m + id];
          x->nonterminal = p->ids[id];
          x->left_length = split;
          x->binary_rule = rule;
          if (split) {
            x->left = g->binary[rule][1];
            x->right = g->binary[rule][2];
          } else {
            x->terminal = s[begin];
          }
        }
    }
  a->cell_count = cell_total;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cyk_analyze(const datamunge_algorithms_CNFGrammar* g, const char* input,
                                                  size_t n, size_t max_states, size_t max_tests,
                                                  datamunge_algorithms_CykAnalysis* out) {
  memset(out, 0, sizeof *out);
  cyk_grammar p;
  DATAMUNGE_TRY(cyk_prepare(g, &p));
  datamunge_algorithms_CykShape shape;
  datamunge_status s = datamunge_algorithms_cyk_shape(n, p.id_count, p.binary_count, &shape);
  if (s == DATAMUNGE_OK && ((max_states && shape.state_slots > max_states) || (max_tests && shape.max_rule_tests > max_tests)))
    s = datamunge_error(DATAMUNGE_LENGTH_ERROR, "CYK: complete potential capacity cap exceeded");
  cyk_tables t = {0};
  bool accepted = false;
  if (s == DATAMUNGE_OK) {
    out->start_symbol = g->start;
    out->shape = shape;
    s = cyk_run(input, n, &p, &shape, &out->work, &t, &accepted);
  }
  if (s == DATAMUNGE_OK && n) {
    char* copy = datamunge_alloc(n);
    out->input = copy;
    if (!copy) s = DATAMUNGE_NO_MEMORY;
    else {
      memcpy(copy, input, n);
      out->input_size = n;
      s = cyk_capture(g, input, n, &p, &t, out, shape.cells);
    }
  }
  cyk_tables_free(&t);
  if (s == DATAMUNGE_OK) {
    out->accepted = accepted;
    out->nonterminals = p.ids;
    out->nonterminal_count = p.id_count;
    p.ids = NULL;
  }
  cyk_grammar_free(&p);
  if (s != DATAMUNGE_OK) datamunge_algorithms_CykAnalysis_free(out);
  return s;
}

void datamunge_algorithms_CykAnalysis_free(datamunge_algorithms_CykAnalysis* a) {
  if (!a) return;
  datamunge_free((void*)a->input);
  datamunge_free((void*)a->nonterminals);
  if (a->cells) datamunge_free((void*)a->cells[0].entries);
  datamunge_free((void*)a->cells);
  memset(a, 0, sizeof *a);
}

datamunge_status datamunge_algorithms_cyk_cell_index(size_t n, size_t cell_count, size_t begin, size_t len,
                                                     size_t* out) {
  if (!len || begin >= n || len > n - begin) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "CYK: invalid cell span");
  size_t total = 0, tail = 0;
  DATAMUNGE_TRY(cyk_triangle(n, &total));
  if (cell_count != total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: malformed chart size");
  DATAMUNGE_TRY(cyk_triangle(n - len + 1, &tail));
  *out = total - tail + begin;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cyk_check_cell(size_t cell_begin, size_t cell_length, size_t begin,
                                                     size_t length) {
  if (cell_begin != begin || cell_length != length)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: malformed cell coordinates");
  return DATAMUNGE_OK;
}

/** @brief The checked cell of a chart. */
static datamunge_status cyk_cell(const datamunge_algorithms_CykAnalysis* a, size_t begin, size_t len,
                                 const datamunge_algorithms_CykCell** out) {
  size_t index = 0;
  DATAMUNGE_TRY(datamunge_algorithms_cyk_cell_index(a->input_size, a->cell_count, begin, len, &index));
  const datamunge_algorithms_CykCell* cell = &a->cells[index];
  DATAMUNGE_TRY(datamunge_algorithms_cyk_check_cell(cell->begin, cell->length, begin, len));
  *out = cell;
  return DATAMUNGE_OK;
}

/** @brief The unique entry for @p id, or NULL. */
static datamunge_status cyk_find(const datamunge_algorithms_CykCell* cell, int id,
                                 const datamunge_algorithms_CykEntry** out) {
  const datamunge_algorithms_CykEntry* entry = NULL;
  for (size_t i = 0; i < cell->entry_count; ++i)
    if (cell->entries[i].nonterminal == id) {
      if (entry) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: duplicate witness");
      entry = &cell->entries[i];
    }
  *out = entry;
  return DATAMUNGE_OK;
}

/** @brief Pending preorder task. */
typedef struct cyk_task {
  int id;
  size_t begin, length, parent;
  bool right;
} cyk_task;

datamunge_status datamunge_algorithms_cyk_first_parse(const datamunge_algorithms_CykAnalysis* a, size_t max_nodes,
                                                      datamunge_algorithms_CykParseNode** out, size_t* count) {
  *out = NULL;
  *count = 0;
  const size_t n = a->input_size;
  size_t total = 0;
  DATAMUNGE_TRY(cyk_triangle(n, &total));
  if (a->cell_count != total) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: malformed chart size");
  if (!n) {
    if (a->accepted) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: empty input cannot accept");
    return DATAMUNGE_OK;
  }
  const datamunge_algorithms_CykCell* top = NULL;
  const datamunge_algorithms_CykEntry* root = NULL;
  DATAMUNGE_TRY(cyk_cell(a, 0, n, &top));
  DATAMUNGE_TRY(cyk_find(top, a->start_symbol, &root));
  if (a->accepted != (root != NULL)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: inconsistent root acceptance");
  if (!root) return DATAMUNGE_OK;
  size_t needed = 0;
  DATAMUNGE_TRY(cyk_add(n, n - 1, &needed));
  if (max_nodes && needed > max_nodes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CYK: complete parse-node cap exceeded");
  if (needed > SIZE_MAX / sizeof(cyk_task)) return DATAMUNGE_NO_MEMORY;
  datamunge_algorithms_CykParseNode* nodes = datamunge_alloc(needed * sizeof *nodes);
  /* Each node pushes at most two tasks after popping one, so the stack never exceeds needed+1. */
  cyk_task* todo = datamunge_alloc((needed + 1) * sizeof *todo);
  datamunge_status s = DATAMUNGE_OK;
  if (!nodes || !todo) {
    s = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  size_t top_index = 0, emitted = 0;
  const cyk_task first = {a->start_symbol, 0, n, SIZE_MAX, false};
  todo[top_index++] = first;
  while (top_index) {
    const cyk_task task = todo[--top_index];
    const datamunge_algorithms_CykCell* cell = NULL;
    const datamunge_algorithms_CykEntry* e = NULL;
    s = cyk_cell(a, task.begin, task.length, &cell);
    if (s == DATAMUNGE_OK) s = cyk_find(cell, task.id, &e);
    if (s != DATAMUNGE_OK) goto done;
    if (!e) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: missing child witness");
      goto done;
    }
    const size_t index = emitted;
    if (index >= needed) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: oversized witness tree");
      goto done;
    }
    datamunge_algorithms_CykParseNode node = {task.id, task.begin, task.length, SIZE_MAX, SIZE_MAX, 0};
    if (!e->left_length) {
      if (task.length != 1 || e->terminal != a->input[task.begin] || e->binary_rule != SIZE_MAX) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: malformed terminal witness");
        goto done;
      }
      node.terminal = e->terminal;
    } else {
      if (e->left_length >= task.length || e->binary_rule >= a->shape.binary_rule_count) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: malformed binary witness");
        goto done;
      }
      const cyk_task right = {e->right, task.begin + e->left_length, task.length - e->left_length, index, true};
      const cyk_task left = {e->left, task.begin, e->left_length, index, false};
      todo[top_index++] = right;
      todo[top_index++] = left;
    }
    nodes[emitted++] = node;
    if (task.parent != SIZE_MAX) {
      if (task.right) nodes[task.parent].right_child = index;
      else nodes[task.parent].left_child = index;
    }
  }
  if (emitted != needed) {
    s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CYK: incomplete witness tree");
    goto done;
  }
  *out = nodes;
  *count = emitted;
  nodes = NULL;
done:
  datamunge_free(nodes);
  datamunge_free(todo);
  return s;
}
