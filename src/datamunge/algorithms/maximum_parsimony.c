/* Canonical Fitch small parsimony with witness assignment and optional capture. */
#include <datamunge/algorithms/maximum_parsimony.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <string.h>

typedef datamunge_algorithms_ParsimonyTree Tree;
typedef datamunge_algorithms_FitchAnalysis Analysis;
typedef datamunge_algorithms_FitchTrace Trace;

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status invalid(const char* msg) {
  return (void)datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", msg), DATAMUNGE_INVALID_ARGUMENT;
}

static int lowest_bit(uint32_t mask) {
  int k = 0;
  while (!(mask & 1u)) mask >>= 1, ++k;
  return k;
}

/* Validates the tree; on success *order holds the left-before-right postorder (NULL when empty). */
static datamunge_status validate(const Tree* tree, int** order) {
  *order = NULL;
  const size_t n = tree->node_count;
  if (n > (size_t)INT32_MAX || n > SIZE_MAX / 7)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fitch node geometry"), DATAMUNGE_LENGTH_ERROR;
  if (!n) return tree->root != -1 ? invalid("Fitch empty root") : DATAMUNGE_OK;
  if (tree->root < 0 || (size_t)tree->root >= n) return invalid("Fitch root");
  unsigned char* parents = (unsigned char*)datamunge_calloc(n, 1);
  int* list = (int*)datamunge_alloc(2 * n * sizeof(int)); /* preorder [0,n), stack [n,2n) */
  if (!parents || !list) {
    datamunge_free(parents);
    datamunge_free(list);
    return no_memory();
  }
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < n && !st; ++i) {
    const int left = tree->children[2 * i], right = tree->children[2 * i + 1];
    if (left == -1 && right == -1) continue;
    if (left < 0 || right < 0 || (size_t)left >= n || (size_t)right >= n || left == right) {
      st = invalid("Fitch full binary children");
      break;
    }
    if (++parents[left] > 1 || ++parents[right] > 1) st = invalid("Fitch shared child");
  }
  for (size_t i = 0; i < n && !st; ++i)
    if (parents[i] != ((int)i == tree->root ? 0 : 1)) st = invalid("Fitch parent count");
  if (!st) {
    /* Parent counts are exactly one per non-root node, so the stack never exceeds n entries. */
    int* stack = list + n;
    size_t top = 0, count = 0;
    stack[top++] = tree->root;
    while (top && count < n) {
      const int node = stack[--top];
      list[count++] = node;
      const int left = tree->children[2 * node], right = tree->children[2 * node + 1];
      if (left != -1) {
        if (top + 2 > n) break; /* only reachable through a cycle */
        stack[top++] = left;
        stack[top++] = right;
      }
    }
    if (count != n || top) st = invalid("Fitch disconnected cycle");
  }
  datamunge_free(parents);
  if (st) {
    datamunge_free(list);
    return st;
  }
  for (size_t i = 0; i < n / 2; ++i) {
    const int t = list[i];
    list[i] = list[n - 1 - i];
    list[n - 1 - i] = t;
  }
  *order = list;
  return DATAMUNGE_OK;
}

static datamunge_status validate_states(const Tree* tree, const int* states, size_t count) {
  if (count != tree->node_count) return invalid("Fitch column length");
  for (size_t i = 0; i < count; ++i)
    if (tree->children[2 * i] == -1 && (states[i] < 0 || states[i] > 31)) return invalid("Fitch leaf state");
  return DATAMUNGE_OK;
}

static datamunge_status produce(const Tree* tree, const int* states, const int* order, Trace* trace, Analysis* out) {
  const size_t n = tree->node_count;
  out->node_count = n;
  out->masks = (uint32_t*)datamunge_calloc(n ? n : 1, sizeof(uint32_t));
  out->states = (int*)datamunge_calloc(n ? n : 1, sizeof(int));
  if (!out->masks || !out->states) return no_memory();
  if (!n) return DATAMUNGE_OK;
  for (size_t k = 0; k < n; ++k) {
    const int node = order[k];
    const int left = tree->children[2 * node], right = tree->children[2 * node + 1];
    const int before = out->score;
    uint32_t a = 0, b = 0, intersection = 0, mask;
    if (left == -1) {
      mask = (uint32_t)1 << states[node];
      ++out->work.leaves;
    } else {
      a = out->masks[left];
      b = out->masks[right];
      intersection = a & b;
      if (intersection) {
        mask = intersection;
        ++out->work.intersections;
      } else {
        mask = a | b;
        ++out->score;
        ++out->work.unions;
      }
    }
    out->masks[node] = mask;
    ++out->work.nodes;
    if (trace) {
      datamunge_algorithms_FitchStep s = {node, left, right, a, b, intersection, mask, before, out->score};
      trace->steps[trace->step_count++] = s;
    }
  }
  out->states[tree->root] = lowest_bit(out->masks[tree->root]);
  int* stack = (int*)datamunge_alloc((n + 1) * sizeof(int));
  if (!stack) return no_memory();
  size_t top = 0;
  stack[top++] = tree->root;
  while (top) {
    const int node = stack[--top];
    const int left = tree->children[2 * node], right = tree->children[2 * node + 1];
    if (left == -1) continue;
    const int kids[2] = {left, right};
    for (int c = 0; c < 2; ++c) {
      const int child = kids[c];
      const int parent = out->states[node];
      const uint32_t mask = out->masks[child];
      const int chosen = (mask & ((uint32_t)1 << parent)) ? parent : lowest_bit(mask);
      out->states[child] = chosen;
      const bool changed = parent != chosen;
      ++out->work.edges;
      out->work.changes += changed;
      if (trace) {
        datamunge_algorithms_FitchEdge e = {node, child, parent, chosen, changed};
        trace->edges[trace->edge_count++] = e;
      }
    }
    stack[top++] = right;
    stack[top++] = left;
  }
  datamunge_free(stack);
  if (out->work.changes != (size_t)out->score) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Fitch witness invariant");
  return DATAMUNGE_OK;
}

void datamunge_algorithms_ParsimonyTree_free(Tree* p) {
  if (!p) return;
  datamunge_free(p->children);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_FitchAnalysis_free(Analysis* p) {
  if (!p) return;
  datamunge_free(p->masks);
  datamunge_free(p->states);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_FitchTrace_free(Trace* p) {
  if (!p) return;
  datamunge_algorithms_ParsimonyTree_free(&p->tree);
  datamunge_free(p->leaf_states);
  datamunge_algorithms_FitchAnalysis_free(&p->analysis);
  datamunge_free(p->steps);
  datamunge_free(p->edges);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_fitch_analyze(const Tree* tree, const int* states, size_t state_count,
                                                    Analysis* out) {
  memset(out, 0, sizeof *out);
  int* order = NULL;
  DATAMUNGE_TRY(validate(tree, &order));
  datamunge_status st = validate_states(tree, states, state_count);
  if (!st) st = produce(tree, states, order, NULL, out);
  datamunge_free(order);
  if (st) datamunge_algorithms_FitchAnalysis_free(out);
  return st;
}

static datamunge_status trace_body(const Tree* tree, const int* states, size_t state_count, size_t limit,
                                   const int* order, Trace* out) {
  DATAMUNGE_TRY(validate_states(tree, states, state_count));
  const size_t n = tree->node_count, count = n ? 7 * n : 1;
  if (limit && count > limit) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Fitch complete capture quota");
  out->captured_entries = count;
  out->tree.root = tree->root;
  out->tree.node_count = n;
  out->tree.children = (int*)datamunge_alloc(n ? 2 * n * sizeof(int) : 1);
  out->leaf_states = (int*)datamunge_alloc(n ? n * sizeof(int) : 1);
  out->steps = (datamunge_algorithms_FitchStep*)datamunge_alloc(n ? n * sizeof *out->steps : 1);
  out->edges = (datamunge_algorithms_FitchEdge*)datamunge_alloc(n ? n * sizeof *out->edges : 1);
  if (!out->tree.children || !out->leaf_states || !out->steps || !out->edges) return no_memory();
  if (n) {
    memcpy(out->tree.children, tree->children, 2 * n * sizeof(int));
    memcpy(out->leaf_states, states, n * sizeof(int));
  }
  return produce(tree, states, order, out, &out->analysis);
}

datamunge_status datamunge_algorithms_fitch_trace(const Tree* tree, const int* states, size_t state_count,
                                                  size_t max_entries, Trace* out) {
  memset(out, 0, sizeof *out);
  int* order = NULL;
  DATAMUNGE_TRY(validate(tree, &order));
  datamunge_status st = trace_body(tree, states, state_count, max_entries, order, out);
  datamunge_free(order);
  if (st) datamunge_algorithms_FitchTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_parsimony_site_scores(const Tree* tree, const int* const* columns,
                                                            const size_t* column_sizes, size_t column_count,
                                                            int* out) {
  int* order = NULL;
  DATAMUNGE_TRY(validate(tree, &order));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < column_count && !st; ++k) st = validate_states(tree, columns[k], column_sizes[k]);
  for (size_t k = 0; k < column_count && !st; ++k) {
    Analysis a;
    memset(&a, 0, sizeof a);
    st = produce(tree, columns[k], order, NULL, &a);
    out[k] = a.score;
    datamunge_algorithms_FitchAnalysis_free(&a);
  }
  datamunge_free(order);
  return st;
}

datamunge_status datamunge_algorithms_parsimony_score(const Tree* tree, const int* const* columns,
                                                      const size_t* column_sizes, size_t column_count, int* out) {
  int* scores = (int*)datamunge_alloc(column_count ? column_count * sizeof(int) : 1);
  if (!scores) return no_memory();
  datamunge_status st = datamunge_algorithms_parsimony_site_scores(tree, columns, column_sizes, column_count, scores);
  int total = 0;
  for (size_t k = 0; k < column_count && !st; ++k) {
    if (scores[k] > INT_MAX - total) st = datamunge_error(DATAMUNGE_OVERFLOW, "Fitch summed score");
    else total += scores[k];
  }
  datamunge_free(scores);
  if (!st) *out = total;
  return st;
}

datamunge_status datamunge_algorithms_parsimony_four_taxon_tree(int a, int b, int c, int d, Tree* out) {
  memset(out, 0, sizeof *out);
  const int ids[4] = {a, b, c, d};
  int seen = 0;
  for (int k = 0; k < 4; ++k)
    if (ids[k] >= 0 && ids[k] <= 3) seen |= 1 << ids[k];
  if (seen != 15) return invalid("Fitch four-taxon permutation");
  out->children = (int*)datamunge_alloc(14 * sizeof(int));
  if (!out->children) return no_memory();
  for (int k = 0; k < 14; ++k) out->children[k] = -1;
  out->children[8] = a;
  out->children[9] = b;
  out->children[10] = c;
  out->children[11] = d;
  out->children[12] = 4;
  out->children[13] = 5;
  out->root = 6;
  out->node_count = 7;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_parsimony_four_taxon_column(const int states[4], int out[7]) {
  int tmp[7] = {-1, -1, -1, -1, -1, -1, -1};
  for (int i = 0; i < 4; ++i) {
    if (states[i] < 0 || states[i] > 31) return invalid("Fitch four-taxon state");
    tmp[i] = states[i];
  }
  memcpy(out, tmp, sizeof tmp);
  return DATAMUNGE_OK;
}

static const int demo_columns[5 * 7] = {0, 0, 1, 1, -1, -1, -1, 0, 0, 1, 1, -1, -1, -1, 1, 1, 0, 0, -1, -1, -1,
                                        0, 1, 0, 0, -1, -1, -1, 0, 0, 0, 1, -1, -1, -1};

const int* datamunge_algorithms_parsimony_demo_columns(size_t* count) {
  *count = 5;
  return demo_columns;
}
