/** @file game_search.c
 *  @brief Recursive minimax/alpha-beta over contiguous-children node arrays, stable move
 *         ordering, and tree builders.
 */
#include <datamunge/algorithms/game_search.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

typedef datamunge_algorithms_GameNode gs_node;
typedef datamunge_algorithms_GameTree gs_tree;
typedef datamunge_algorithms_GameResult gs_result;

static datamunge_status gs_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "game_search: out of memory"); }

static bool gs_is_leaf(const gs_node* n) { return n->leaf || n->child_count == 0; }

static datamunge_status gs_nonempty(const gs_tree* t) {
  if (!t || !t->count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "game tree: empty tree");
  return DATAMUNGE_OK;
}

/* ---- builder: nodes grow by whole child blocks ---- */

typedef struct gs_builder {
  gs_node* nodes;
  size_t count, cap;
} gs_builder;

/** @brief Appends @p k zeroed nodes; *first receives the index of the first. */
static datamunge_status gs_reserve(gs_builder* b, size_t k, size_t* first) {
  if (k > SIZE_MAX / sizeof(gs_node) - b->count) return gs_oom();
  if (b->count + k > b->cap) {
    size_t next = b->cap ? b->cap * 2 : 64;
    if (next < b->count + k || next > SIZE_MAX / sizeof(gs_node)) next = b->count + k;
    gs_node* p = (gs_node*)datamunge_realloc(b->nodes, next * sizeof *p);
    if (!p) return gs_oom();
    b->nodes = p;
    b->cap = next;
  }
  *first = b->count;
  memset(b->nodes + b->count, 0, k * sizeof(gs_node));
  b->count += k;
  return DATAMUNGE_OK;
}

static datamunge_status gs_finish(gs_builder* b, datamunge_status st, gs_tree* out) {
  if (st != DATAMUNGE_OK) {
    datamunge_free(b->nodes);
    return st;
  }
  out->nodes = b->nodes;
  out->count = b->count;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GameTree_free(gs_tree* tree) {
  if (!tree) return;
  datamunge_free(tree->nodes);
  memset(tree, 0, sizeof *tree);
}

/* ---- search ---- */

static double gs_minimax(const gs_tree* t, size_t i, bool maximizing, gs_result* r) {
  const gs_node* node = &t->nodes[i];
  ++r->nodes_visited;
  if (gs_is_leaf(node)) {
    ++r->leaves_evaluated;
    return node->value;
  }
  double best = maximizing ? -(double)INFINITY : (double)INFINITY;
  for (size_t c = 0; c < node->child_count; ++c) {
    const double v = gs_minimax(t, node->first_child + c, !maximizing, r);
    if (maximizing) best = best < v ? v : best;
    else
      best = v < best ? v : best;
  }
  return best;
}

static double gs_alpha_beta(const gs_tree* t, size_t i, bool maximizing, double alpha, double beta, gs_result* r) {
  const gs_node* node = &t->nodes[i];
  ++r->nodes_visited;
  if (gs_is_leaf(node)) {
    ++r->leaves_evaluated;
    return node->value;
  }
  if (maximizing) {
    double best = -(double)INFINITY;
    for (size_t c = 0; c < node->child_count; ++c) {
      const double v = gs_alpha_beta(t, node->first_child + c, false, alpha, beta, r);
      best = best < v ? v : best;
      alpha = alpha < best ? best : alpha;
      if (alpha >= beta) {
        ++r->cutoffs;
        break;
      }
    }
    return best;
  }
  double best = (double)INFINITY;
  for (size_t c = 0; c < node->child_count; ++c) {
    const double v = gs_alpha_beta(t, node->first_child + c, true, alpha, beta, r);
    best = v < best ? v : best;
    beta = best < beta ? best : beta;
    if (alpha >= beta) {
      ++r->cutoffs;
      break;
    }
  }
  return best;
}

static int gs_best_child(const gs_tree* t, bool maximizing, double value) {
  const gs_node* root = &t->nodes[0];
  if (gs_is_leaf(root)) return -1;
  for (size_t c = 0; c < root->child_count; ++c) {
    gs_result scratch;
    memset(&scratch, 0, sizeof scratch);
    if (gs_minimax(t, root->first_child + c, !maximizing, &scratch) == value) return (int)c;
  }
  return -1;
}

static void gs_result_init(gs_result* r) {
  memset(r, 0, sizeof *r);
  r->best_child = -1;
}

datamunge_status datamunge_algorithms_minimax(const gs_tree* tree, bool maximizing, gs_result* out) {
  DATAMUNGE_TRY(gs_nonempty(tree));
  gs_result r;
  gs_result_init(&r);
  r.value = gs_minimax(tree, 0, maximizing, &r);
  r.best_child = gs_best_child(tree, maximizing, r.value);
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_alpha_beta(const gs_tree* tree, bool maximizing, double alpha, double beta,
                                                 gs_result* out) {
  DATAMUNGE_TRY(gs_nonempty(tree));
  gs_result r;
  gs_result_init(&r);
  r.value = gs_alpha_beta(tree, 0, maximizing, alpha, beta, &r);
  if (r.value > alpha && r.value < beta) r.best_child = gs_best_child(tree, maximizing, r.value);
  *out = r;
  return DATAMUNGE_OK;
}

/* ---- random trees ---- */

static datamunge_status gs_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

static datamunge_status gs_random(gs_builder* b, size_t slot, int depth, int branching, datamunge_random_Source* src) {
  if (depth == 0) {
    b->nodes[slot].leaf = true;
    return datamunge_random_uniform(src, 0.0, 1.0, &b->nodes[slot].value);
  }
  size_t first = 0;
  DATAMUNGE_TRY(gs_reserve(b, (size_t)branching, &first));
  b->nodes[slot].first_child = first;
  b->nodes[slot].child_count = (size_t)branching;
  for (int i = 0; i < branching; ++i) DATAMUNGE_TRY(gs_random(b, first + (size_t)i, depth - 1, branching, src));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_random_game_tree(int depth, int branching, uint64_t seed, gs_tree* out) {
  if (depth < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random_game_tree: depth must be non-negative");
  if (branching < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random_game_tree: branching must be at least 1");
  /* Total nodes sum b^k, k = 0..depth, must be addressable. */
  size_t total = 1, level = 1;
  for (int k = 0; k < depth; ++k) {
    if (level > SIZE_MAX / sizeof(gs_node) / (size_t)branching) return gs_oom();
    level *= (size_t)branching;
    if (level > SIZE_MAX / sizeof(gs_node) - total) return gs_oom();
    total += level;
  }
  datamunge_random_MersenneTwister64* engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!engine) return gs_oom();
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source src = datamunge_random_source(gs_mt_next, engine);
  gs_builder b = {NULL, 0, 0};
  size_t root = 0;
  datamunge_status st = gs_reserve(&b, 1, &root);
  if (st == DATAMUNGE_OK) st = gs_random(&b, root, depth, branching, &src);
  datamunge_free(engine);
  return gs_finish(&b, st, out);
}

/* ---- move ordering ---- */

/** @brief Copies the subtree at src index @p i into dst slot @p slot unchanged. */
static datamunge_status gs_copy(const gs_tree* src, size_t i, gs_builder* b, size_t slot) {
  const gs_node n = src->nodes[i];
  b->nodes[slot].leaf = n.leaf;
  b->nodes[slot].value = n.value;
  b->nodes[slot].child_count = n.child_count;
  if (!n.child_count) return DATAMUNGE_OK;
  size_t first = 0;
  DATAMUNGE_TRY(gs_reserve(b, n.child_count, &first));
  b->nodes[slot].first_child = first;
  for (size_t c = 0; c < n.child_count; ++c) DATAMUNGE_TRY(gs_copy(src, n.first_child + c, b, first + c));
  return DATAMUNGE_OK;
}

/** @brief Whether index @p x sorts before @p y. */
static bool gs_before(const double* values, bool descending, size_t x, size_t y) {
  return descending ? values[x] > values[y] : values[x] < values[y];
}

/** @brief Stable merge sort of idx[0..n) using @p tmp. */
static void gs_merge_sort(size_t* idx, size_t* tmp, size_t n, const double* values, bool descending) {
  if (n < 2) return;
  const size_t h = n / 2;
  gs_merge_sort(idx, tmp, h, values, descending);
  gs_merge_sort(idx + h, tmp, n - h, values, descending);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = gs_before(values, descending, idx[j], idx[i]) ? idx[j++] : idx[i++];
  while (i < h) tmp[k++] = idx[i++];
  while (j < n) tmp[k++] = idx[j++];
  memcpy(idx, tmp, n * sizeof *idx);
}

static datamunge_status gs_order(const gs_tree* src, size_t i, gs_builder* b, size_t slot, bool maximizing,
                                 datamunge_algorithms_MoveOrder order, double* value) {
  const gs_node n = src->nodes[i];
  if (gs_is_leaf(&n)) {
    *value = n.value;
    return gs_copy(src, i, b, slot);
  }
  const size_t k = n.child_count;
  size_t first = 0;
  DATAMUNGE_TRY(gs_reserve(b, k, &first));
  b->nodes[slot].leaf = n.leaf;
  b->nodes[slot].value = n.value;
  b->nodes[slot].first_child = first;
  b->nodes[slot].child_count = k;
  double* values = (double*)datamunge_alloc(k * sizeof(double));
  size_t* idx = (size_t*)datamunge_alloc(2 * k * sizeof(size_t));
  gs_node* moved = (gs_node*)datamunge_alloc(k * sizeof(gs_node));
  datamunge_status st = (!values || !idx || !moved) ? gs_oom() : DATAMUNGE_OK;
  for (size_t c = 0; c < k && st == DATAMUNGE_OK; ++c)
    st = gs_order(src, n.first_child + c, b, first + c, !maximizing, order, &values[c]);
  if (st == DATAMUNGE_OK) {
    for (size_t c = 0; c < k; ++c) idx[c] = c;
    const bool descending = (order == DATAMUNGE_ALGORITHMS_MOVE_ORDER_BEST_FIRST) == maximizing;
    gs_merge_sort(idx, idx + k, k, values, descending);
    for (size_t c = 0; c < k; ++c) moved[c] = b->nodes[first + idx[c]];
    memcpy(b->nodes + first, moved, k * sizeof(gs_node));
    size_t pick = 0; /* std::max_element / std::min_element: the first extreme */
    for (size_t c = 1; c < k; ++c)
      if (maximizing ? values[pick] < values[c] : values[c] < values[pick]) pick = c;
    *value = values[pick];
  }
  datamunge_free(values);
  datamunge_free(idx);
  datamunge_free(moved);
  return st;
}

datamunge_status datamunge_algorithms_order_moves(const gs_tree* tree, bool maximizing,
                                                  datamunge_algorithms_MoveOrder order, gs_tree* out) {
  DATAMUNGE_TRY(gs_nonempty(tree));
  gs_builder b = {NULL, 0, 0};
  size_t root = 0;
  double value = 0;
  datamunge_status st = gs_reserve(&b, 1, &root);
  if (st == DATAMUNGE_OK) st = gs_order(tree, 0, &b, root, maximizing, order, &value);
  return gs_finish(&b, st, out);
}

/* ---- formulas ---- */

datamunge_status datamunge_algorithms_minimal_tree_leaves(int branching, int depth, long long* out) {
  if (branching < 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "minimal_tree_leaves: branching must be at least 1");
  if (depth < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "minimal_tree_leaves: depth must be non-negative");
  unsigned long long a = 1, c = 1;
  for (int i = 0; i < (depth + 1) / 2; ++i) a *= (unsigned long long)branching;
  for (int i = 0; i < depth / 2; ++i) c *= (unsigned long long)branching;
  *out = (long long)(a + c - 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_alpha_beta_branching_factor(int branching, double* out) {
  if (branching < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alpha_beta_branching_factor: branching must be at least 1");
  if (branching == 1) {
    *out = 1.0;
    return DATAMUNGE_OK;
  }
  double lo = 0.0, hi = 1.0;
  for (int it = 0; it < 200; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (pow(mid, branching) + mid - 1.0 < 0.0) lo = mid;
    else
      hi = mid;
  }
  const double xi = 0.5 * (lo + hi);
  *out = xi / (1.0 - xi);
  return DATAMUNGE_OK;
}

/* ---- tic-tac-toe ---- */

static datamunge_status ttt_validate(datamunge_text board) {
  if (board.size != 9) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tictactoe: board must have 9 characters");
  for (size_t i = 0; i < 9; ++i) {
    const char c = board.data[i];
    if (c != 'X' && c != 'O' && c != '.')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tictactoe: board characters must be X, O or '.'");
  }
  return DATAMUNGE_OK;
}

static const int ttt_lines[8][3] = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}, {0, 3, 6},
                                    {1, 4, 7}, {2, 5, 8}, {0, 4, 8}, {2, 4, 6}};

static char ttt_winner(const char* b) {
  for (int l = 0; l < 8; ++l) {
    const int* x = ttt_lines[l];
    if (b[x[0]] != '.' && b[x[0]] == b[x[1]] && b[x[1]] == b[x[2]]) return b[x[0]];
  }
  return '.';
}

static void ttt_counts(const char* b, int* xs, int* os) {
  *xs = *os = 0;
  for (int i = 0; i < 9; ++i) {
    *xs += b[i] == 'X';
    *os += b[i] == 'O';
  }
}

static datamunge_status ttt_tree(char* b, bool x_moves, gs_builder* t, size_t slot) {
  const char w = ttt_winner(b);
  size_t empty = 0;
  for (int i = 0; i < 9; ++i) empty += b[i] == '.';
  if (w != '.' || !empty) {
    t->nodes[slot].leaf = true;
    t->nodes[slot].value = w == 'X' ? 1.0 : (w == 'O' ? -1.0 : 0.0);
    return DATAMUNGE_OK;
  }
  size_t first = 0;
  DATAMUNGE_TRY(gs_reserve(t, empty, &first));
  t->nodes[slot].first_child = first;
  t->nodes[slot].child_count = empty;
  size_t c = 0;
  for (int i = 0; i < 9; ++i) {
    if (b[i] != '.') continue;
    b[i] = x_moves ? 'X' : 'O';
    const datamunge_status st = ttt_tree(b, !x_moves, t, first + c++);
    b[i] = '.';
    DATAMUNGE_TRY(st);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_tictactoe_winner(datamunge_text board, char* out) {
  DATAMUNGE_TRY(ttt_validate(board));
  *out = ttt_winner(board.data);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_tictactoe_x_to_move(datamunge_text board, bool* out) {
  DATAMUNGE_TRY(ttt_validate(board));
  int xs = 0, os = 0;
  ttt_counts(board.data, &xs, &os);
  *out = xs == os;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_tictactoe_game_tree(datamunge_text board, gs_tree* out) {
  DATAMUNGE_TRY(ttt_validate(board));
  int xs = 0, os = 0;
  ttt_counts(board.data, &xs, &os);
  if (xs != os && xs != os + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tictactoe::game_tree: impossible move counts");
  char b[9];
  memcpy(b, board.data, 9);
  gs_builder t = {NULL, 0, 0};
  size_t root = 0;
  datamunge_status st = gs_reserve(&t, 1, &root);
  if (st == DATAMUNGE_OK) st = ttt_tree(b, xs == os, &t, root);
  return gs_finish(&t, st, out);
}
