/** @file substrings.c
 *  @brief Ukkonen suffix trees with work counters, search, counting and plots. */
#include <datamunge/algorithms/substrings.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <stdint.h>
#include <string.h>

/** @brief Children of one node during construction, sorted by key. */
typedef struct Children {
  int* keys;  /**< Keys. */
  int* nodes; /**< Child indices. */
  int size;   /**< Used. */
  int cap;    /**< Allocated. */
} Children;

/** @brief Construction state. */
typedef struct Builder {
  datamunge_algorithms_SuffixTreeNode* nodes; /**< Nodes (child fields filled at the end). */
  Children* kids;                             /**< Per-node children. */
  size_t size;                                /**< Node count. */
  size_t cap;                                 /**< Allocated nodes. */
} Builder;

/** @brief Appends a node; @p id receives its index. */
static datamunge_status new_node(Builder* b, int start, int end, int* id) {
  if (b->size == b->cap) {
    const size_t cap = b->cap ? 2 * b->cap : 64;
    datamunge_algorithms_SuffixTreeNode* n =
        (datamunge_algorithms_SuffixTreeNode*)datamunge_realloc(b->nodes, cap * sizeof *n);
    if (!n) return DATAMUNGE_NO_MEMORY;
    b->nodes = n;
    Children* k = (Children*)datamunge_realloc(b->kids, cap * sizeof *k);
    if (!k) return DATAMUNGE_NO_MEMORY;
    b->kids = k;
    b->cap = cap;
  }
  datamunge_algorithms_SuffixTreeNode node = {start, end, -1, 0, 0};
  Children none = {NULL, NULL, 0, 0};
  b->nodes[b->size] = node;
  b->kids[b->size] = none;
  *id = (int)b->size++;
  return DATAMUNGE_OK;
}

/** @brief Position of @p key in @p c (lower bound). */
static int lower(const Children* c, int key) {
  int lo = 0, hi = c->size;
  while (lo < hi) {
    const int mid = lo + (hi - lo) / 2;
    if (c->keys[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo;
}

/** @brief Child for @p key, or -1. */
static int find(const Children* c, int key) {
  const int i = lower(c, key);
  return i < c->size && c->keys[i] == key ? c->nodes[i] : -1;
}

/** @brief children[key] = node (insert or replace). */
static datamunge_status assign(Children* c, int key, int node) {
  const int i = lower(c, key);
  if (i < c->size && c->keys[i] == key) {
    c->nodes[i] = node;
    return DATAMUNGE_OK;
  }
  if (c->size == c->cap) {
    const int cap = c->cap ? 2 * c->cap : 4;
    int* k = (int*)datamunge_realloc(c->keys, (size_t)cap * sizeof(int));
    if (!k) return DATAMUNGE_NO_MEMORY;
    c->keys = k;
    int* v = (int*)datamunge_realloc(c->nodes, (size_t)cap * sizeof(int));
    if (!v) return DATAMUNGE_NO_MEMORY;
    c->nodes = v;
    c->cap = cap;
  }
  memmove(c->keys + i + 1, c->keys + i, (size_t)(c->size - i) * sizeof(int));
  memmove(c->nodes + i + 1, c->nodes + i, (size_t)(c->size - i) * sizeof(int));
  c->keys[i] = key;
  c->nodes[i] = node;
  ++c->size;
  return DATAMUNGE_OK;
}

/** @brief Character code at @p i (256 at the terminal). */
static int char_at(const char* text, int n, int i) { return i < n ? (int)(unsigned char)text[i] : 256; }

/** @brief Ukkonen's loop. */
static datamunge_status build(const char* text, int n, Builder* b, datamunge_algorithms_SuffixTreeWork* w) {
  datamunge_algorithms_SuffixTreeNode* nds;
  int root;
  DATAMUNGE_TRY(new_node(b, -1, -1, &root));
  w->nodes_after_phase = (size_t*)datamunge_alloc(((size_t)n + 1) * sizeof(size_t));
  if (!w->nodes_after_phase) return DATAMUNGE_NO_MEMORY;
  int active_node = root, active_edge = 0, active_len = 0, remaining = 0, leaf_end = -1, need_link = -1;
#define ADD_LINK(node)                                          \
  do {                                                          \
    if (need_link != -1) b->nodes[need_link].suffix_link = (node); \
    need_link = (node);                                         \
  } while (0)
#define EDGE_LEN(node) \
  ((b->nodes[node].end == -1 ? leaf_end : b->nodes[node].end) - b->nodes[node].start + 1)
  for (int pos = 0; pos <= n; ++pos) {
    ++w->phases;
    leaf_end = pos;
    remaining += 1;
    need_link = -1;
    while (remaining > 0) {
      ++w->extensions;
      if (active_len == 0) active_edge = pos;
      const int c = char_at(text, n, active_edge);
      const int nxt = find(&b->kids[active_node], c);
      if (nxt < 0) {
        int leaf;
        DATAMUNGE_TRY(new_node(b, pos, -1, &leaf));
        DATAMUNGE_TRY(assign(&b->kids[active_node], c, leaf));
        ADD_LINK(active_node);
      } else {
        if (active_len >= EDGE_LEN(nxt)) {
          ++w->walk_downs;
          active_edge += EDGE_LEN(nxt);
          active_len -= EDGE_LEN(nxt);
          active_node = nxt;
          continue;
        }
        if (char_at(text, n, b->nodes[nxt].start + active_len) == char_at(text, n, pos)) {
          active_len += 1;
          ADD_LINK(active_node);
          break;
        }
        ++w->splits;
        int split, leaf;
        DATAMUNGE_TRY(new_node(b, b->nodes[nxt].start, b->nodes[nxt].start + active_len - 1, &split));
        DATAMUNGE_TRY(assign(&b->kids[active_node], c, split));
        DATAMUNGE_TRY(new_node(b, pos, -1, &leaf));
        DATAMUNGE_TRY(assign(&b->kids[split], char_at(text, n, pos), leaf));
        b->nodes[nxt].start += active_len;
        DATAMUNGE_TRY(assign(&b->kids[split], char_at(text, n, b->nodes[nxt].start), nxt));
        ADD_LINK(split);
      }
      remaining -= 1;
      if (active_node == root && active_len > 0) {
        active_len -= 1;
        active_edge = pos - remaining + 1;
      } else if (active_node != root) {
        active_node = b->nodes[active_node].suffix_link != -1 ? b->nodes[active_node].suffix_link : root;
      }
    }
    w->nodes_after_phase[pos] = b->size;
  }
#undef ADD_LINK
#undef EDGE_LEN
  /* Flatten the children into the pool. */
  size_t total = 0;
  for (size_t i = 0; i < b->size; ++i) total += (size_t)b->kids[i].size;
  w->child_keys = (int*)datamunge_alloc((total + 1) * sizeof(int));
  w->child_nodes = (int*)datamunge_alloc((total + 1) * sizeof(int));
  if (!w->child_keys || !w->child_nodes) return DATAMUNGE_NO_MEMORY;
  nds = b->nodes;
  size_t at = 0;
  for (size_t i = 0; i < b->size; ++i) {
    const Children* k = &b->kids[i];
    nds[i].first_child = at;
    nds[i].nchildren = (size_t)k->size;
    if (k->size) {
      memcpy(w->child_keys + at, k->keys, (size_t)k->size * sizeof(int));
      memcpy(w->child_nodes + at, k->nodes, (size_t)k->size * sizeof(int));
    }
    at += (size_t)k->size;
  }
  w->nchildren = total;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SuffixTreeWork_free(datamunge_algorithms_SuffixTreeWork* w) {
  if (!w) return;
  datamunge_free(w->nodes);
  datamunge_free(w->child_keys);
  datamunge_free(w->child_nodes);
  datamunge_free(w->nodes_after_phase);
  memset(w, 0, sizeof *w);
}

datamunge_status datamunge_algorithms_build_suffix_tree_work(const char* text, size_t n,
                                                             datamunge_algorithms_SuffixTreeWork* out) {
  memset(out, 0, sizeof *out);
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "suffix tree: text limit");
  Builder b = {NULL, NULL, 0, 0};
  const datamunge_status st = build(text, (int)n, &b, out);
  for (size_t i = 0; i < b.size; ++i) {
    datamunge_free(b.kids[i].keys);
    datamunge_free(b.kids[i].nodes);
  }
  datamunge_free(b.kids);
  out->nodes = b.nodes;
  out->nnodes = b.size;
  if (st != DATAMUNGE_OK) datamunge_algorithms_SuffixTreeWork_free(out);
  return st;
}

/** @brief Child of @p node for @p key in a flat tree, or -1. */
static int flat_find(const datamunge_algorithms_SuffixTree* t, int node, int key) {
  const datamunge_algorithms_SuffixTreeNode* nd = &t->nodes[node];
  size_t lo = nd->first_child, hi = nd->first_child + nd->nchildren;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (t->child_keys[mid] < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < nd->first_child + nd->nchildren && t->child_keys[lo] == key ? t->child_nodes[lo] : -1;
}

int datamunge_algorithms_suffix_tree_contains(const datamunge_algorithms_SuffixTree* tree, const char* pattern,
                                              size_t m) {
  if (m == 0) return 1;
  const int n = (int)tree->n;
  int node = 0;
  size_t ip = 0;
  while (ip < m) {
    const int e = flat_find(tree, node, (int)(unsigned char)pattern[ip]);
    if (e < 0) return 0;
    int k = tree->nodes[e].start;
    const int eend = tree->nodes[e].end == -1 ? n : tree->nodes[e].end;
    while (k <= eend && ip < m) {
      if (char_at(tree->text, n, k) != (int)(unsigned char)pattern[ip]) return 0;
      ++k;
      ++ip;
    }
    node = e;
  }
  return 1;
}

size_t datamunge_algorithms_distinct_substring_count(const datamunge_algorithms_SuffixTree* tree) {
  const int n = (int)tree->n;
  long long sum = 0, leaves = 0;
  for (size_t idx = 1; idx < tree->nnodes; ++idx) {
    const datamunge_algorithms_SuffixTreeNode* nd = &tree->nodes[idx];
    const int e = nd->end == -1 ? n : nd->end;
    sum += (e - nd->start + 1);
    if (nd->nchildren == 0) ++leaves;
  }
  return (size_t)(sum - leaves);
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_algorithms_suffix_tree_plot(datamunge_plot_PlotBuilder* p,
                                                       const datamunge_algorithms_SuffixTree* tree) {
  const size_t n = tree->nnodes;
  const size_t words = 2 * n + 1;
  double* xy = (double*)datamunge_alloc(words * sizeof(double));
  int* ints = (int*)datamunge_alloc((3 * n + 1) * sizeof(int));
  char* label = (char*)datamunge_alloc(tree->n + 2);
  datamunge_status st = DATAMUNGE_OK;
  if (!xy || !ints || !label) {
    st = DATAMUNGE_NO_MEMORY;
    goto done;
  }
  {
    double* x = xy;
    double* y = xy + n;
    int* parent = ints;
    int* order = ints + n;
    int* pending = ints + 2 * n;
    for (size_t i = 0; i < n; ++i) {
      x[i] = 0;
      y[i] = 0;
      parent[i] = -1;
    }
    size_t norder = 0, npending = 0;
    if (n) pending[npending++] = 0;
    /* Depth-first order keeps every subtree's leaves contiguous in the figure. */
    while (npending) {
      const int u = pending[--npending];
      order[norder++] = u;
      const datamunge_algorithms_SuffixTreeNode* nd = &tree->nodes[u];
      for (size_t c = nd->nchildren; c-- > 0;) {
        const int v = tree->child_nodes[nd->first_child + c];
        parent[v] = u;
        y[v] = y[u] - 1;
        pending[npending++] = v;
      }
    }
    double leaf = 0;
    for (size_t k = norder; k-- > 0;) {
      const int u = order[k];
      const datamunge_algorithms_SuffixTreeNode* nd = &tree->nodes[u];
      if (nd->nchildren == 0) {
        x[u] = leaf++;
      } else {
        double sum = 0;
        for (size_t c = 0; c < nd->nchildren; ++c) sum += x[tree->child_nodes[nd->first_child + c]];
        x[u] = sum / (double)nd->nchildren;
      }
    }
    const int tn = (int)tree->n;
    for (size_t i = 1; i < n && st == DATAMUNGE_OK; ++i) {
      const int u = parent[i];
      const double lx[2] = {x[u], x[i]}, ly[2] = {y[u], y[i]};
      st = datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(""), rgb(148, 163, 184), 2.0);
      if (st != DATAMUNGE_OK) break;
      const datamunge_algorithms_SuffixTreeNode* nd = &tree->nodes[i];
      const int end = nd->end < 0 ? tn : nd->end;
      size_t len = 0;
      for (int j = nd->start; j <= end; ++j) label[len++] = j == tn ? '$' : tree->text[j];
      st = datamunge_plot_text(p, (x[u] + x[i]) / 2, (y[u] + y[i]) / 2 + .1, datamunge_text_n(label, len),
                               rgb(161, 98, 7), 13, 0.5);
    }
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_points(p, x, n, y, n, datamunge_text_of("actual nodes"), rgb(37, 99, 235), 8);
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                   datamunge_text_of("Actual suffix tree; $ is virtual terminal"));
    if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("leaf layout"));
    if (st == DATAMUNGE_OK)
      st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("negative edge depth"));
  }
done:
  datamunge_free(xy);
  datamunge_free(ints);
  datamunge_free(label);
  return st;
}
