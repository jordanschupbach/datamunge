/** @file aho_corasick.c
 *  @brief Aho-Corasick automaton: trie, breadth-first failure and dictionary links, scanning. */
#include <datamunge/algorithms/aho_corasick.h>

#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

typedef struct Node {
  char* labels;     /* sorted ascending as signed char */
  size_t* targets;
  size_t edges, edge_cap;
  size_t fail, dict, depth, parent;
  char label;
  size_t* output;
  size_t outputs, output_cap;
} Node;

struct datamunge_algorithms_AhoCorasick {
  char** patterns;
  size_t* sizes;
  size_t pattern_count;
  Node* nodes;
  size_t node_count, node_cap;
  size_t* bfs;
};

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "AhoCorasick: out of memory"); }

static int grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return 1;
  size_t c = *cap ? *cap : 4;
  while (c < need) {
    if (c > SIZE_MAX / 2 / elem) return 0;
    c *= 2;
  }
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return 0;
  *p = q;
  *cap = c;
  return 1;
}

/** @brief Index of @p ch among the node's edges, or the insertion point with *found = 0. */
static size_t find_edge(const Node* n, char ch, int* found) {
  size_t lo = 0, hi = n->edges;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if ((signed char)n->labels[mid] < (signed char)ch)
      lo = mid + 1;
    else
      hi = mid;
  }
  *found = lo < n->edges && n->labels[lo] == ch;
  return lo;
}

static int has_edge(const Node* n, char ch, size_t* target) {
  int found = 0;
  const size_t i = find_edge(n, ch, &found);
  if (found && target) *target = n->targets[i];
  return found;
}

void datamunge_algorithms_AhoCorasick_destroy(datamunge_algorithms_AhoCorasick* ac) {
  if (!ac) return;
  if (ac->patterns)
    for (size_t i = 0; i < ac->pattern_count; ++i) datamunge_free(ac->patterns[i]);
  datamunge_free(ac->patterns);
  datamunge_free(ac->sizes);
  if (ac->nodes)
    for (size_t i = 0; i < ac->node_count; ++i) {
      datamunge_free(ac->nodes[i].labels);
      datamunge_free(ac->nodes[i].targets);
      datamunge_free(ac->nodes[i].output);
    }
  datamunge_free(ac->nodes);
  datamunge_free(ac->bfs);
  datamunge_free(ac);
}

static datamunge_status build(datamunge_algorithms_AhoCorasick* ac) {
  if (!grow((void**)&ac->nodes, &ac->node_cap, 1, sizeof(Node))) return oom();
  memset(&ac->nodes[0], 0, sizeof(Node));
  ac->node_count = 1;
  for (size_t pi = 0; pi < ac->pattern_count; ++pi) {
    const char* p = ac->patterns[pi];
    const size_t len = ac->sizes[pi];
    if (len == 0) continue;
    size_t cur = 0;
    for (size_t k = 0; k < len; ++k) {
      const char ch = p[k];
      int found = 0;
      const size_t at = find_edge(&ac->nodes[cur], ch, &found);
      if (found) {
        cur = ac->nodes[cur].targets[at];
        continue;
      }
      const size_t created = ac->node_count;
      if (!grow((void**)&ac->nodes, &ac->node_cap, created + 1, sizeof(Node))) return oom();
      Node* node = &ac->nodes[created];
      memset(node, 0, sizeof *node);
      node->depth = ac->nodes[cur].depth + 1;
      node->parent = cur;
      node->label = ch;
      ac->node_count = created + 1;
      Node* u = &ac->nodes[cur];
      size_t cap_l = u->edge_cap, cap_t = u->edge_cap;
      if (!grow((void**)&u->labels, &cap_l, u->edges + 1, 1) ||
          !grow((void**)&u->targets, &cap_t, u->edges + 1, sizeof(size_t)))
        return oom();
      u->edge_cap = cap_l < cap_t ? cap_l : cap_t;
      memmove(u->labels + at + 1, u->labels + at, u->edges - at);
      memmove(u->targets + at + 1, u->targets + at, (u->edges - at) * sizeof(size_t));
      u->labels[at] = ch;
      u->targets[at] = created;
      ++u->edges;
      cur = created;
    }
    Node* end = &ac->nodes[cur];
    if (!grow((void**)&end->output, &end->output_cap, end->outputs + 1, sizeof(size_t))) return oom();
    end->output[end->outputs++] = pi;
  }
  ac->bfs = (size_t*)datamunge_calloc(ac->node_count, sizeof(size_t));
  if (!ac->bfs) return oom();
  /* The BFS order doubles as the queue. */
  size_t head = 0, tail = 0;
  ac->bfs[tail++] = 0;
  while (head < tail) {
    const size_t u = ac->bfs[head++];
    const Node* nu = &ac->nodes[u];
    for (size_t e = 0; e < nu->edges; ++e) {
      const char ch = nu->labels[e];
      const size_t v = nu->targets[e];
      size_t f = nu->fail;
      while (f != 0 && !has_edge(&ac->nodes[f], ch, NULL)) f = ac->nodes[f].fail;
      size_t target = 0, t = 0;
      if (has_edge(&ac->nodes[f], ch, &t) && t != v) target = t;
      ac->nodes[v].fail = target;
      ac->nodes[v].dict = ac->nodes[target].outputs == 0 ? ac->nodes[target].dict : target;
      ac->bfs[tail++] = v;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_AhoCorasick_create(const datamunge_text* patterns, size_t count,
                                                          datamunge_algorithms_AhoCorasick** out) {
  *out = NULL;
  datamunge_algorithms_AhoCorasick* ac =
      (datamunge_algorithms_AhoCorasick*)datamunge_calloc(1, sizeof(datamunge_algorithms_AhoCorasick));
  if (!ac) return oom();
  ac->patterns = (char**)datamunge_calloc(count ? count : 1, sizeof(char*));
  ac->sizes = (size_t*)datamunge_calloc(count ? count : 1, sizeof(size_t));
  if (!ac->patterns || !ac->sizes) {
    datamunge_algorithms_AhoCorasick_destroy(ac);
    return oom();
  }
  ac->pattern_count = count;
  for (size_t i = 0; i < count; ++i) {
    ac->patterns[i] = (char*)datamunge_calloc(patterns[i].size ? patterns[i].size : 1, 1);
    if (!ac->patterns[i]) {
      datamunge_algorithms_AhoCorasick_destroy(ac);
      return oom();
    }
    if (patterns[i].size) memcpy(ac->patterns[i], patterns[i].data, patterns[i].size);
    ac->sizes[i] = patterns[i].size;
  }
  const datamunge_status s = build(ac);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_AhoCorasick_destroy(ac);
    return s;
  }
  *out = ac;
  return DATAMUNGE_OK;
}

size_t datamunge_algorithms_AhoCorasick_pattern_count(const datamunge_algorithms_AhoCorasick* ac) {
  return ac->pattern_count;
}

datamunge_text datamunge_algorithms_AhoCorasick_pattern(const datamunge_algorithms_AhoCorasick* ac, size_t i) {
  datamunge_text t = {ac->patterns[i], ac->sizes[i]};
  return t;
}

size_t datamunge_algorithms_AhoCorasick_state_count(const datamunge_algorithms_AhoCorasick* ac) {
  return ac->node_count;
}

const size_t* datamunge_algorithms_AhoCorasick_bfs_order(const datamunge_algorithms_AhoCorasick* ac) {
  return ac->bfs;
}

void datamunge_algorithms_AhoCorasick_state(const datamunge_algorithms_AhoCorasick* ac, size_t s,
                                            datamunge_algorithms_AhoCorasickState* out) {
  const Node* n = &ac->nodes[s];
  out->depth = n->depth;
  out->fail = n->fail;
  out->dict = n->dict;
  out->parent = n->parent;
  out->label = n->label;
  out->outputs = n->output;
  out->output_count = n->outputs;
  out->edge_labels = n->labels;
  out->edge_targets = n->targets;
  out->edge_count = n->edges;
}

void datamunge_algorithms_AhoCorasick_prefix(const datamunge_algorithms_AhoCorasick* ac, size_t s, char* buffer) {
  size_t k = ac->nodes[s].depth;
  for (; s != 0; s = ac->nodes[s].parent) buffer[--k] = ac->nodes[s].label;
}

static size_t step(const datamunge_algorithms_AhoCorasick* ac, size_t state, char ch,
                   datamunge_algorithms_AhoCorasickScanStats* stats) {
  while (state != 0 && !has_edge(&ac->nodes[state], ch, NULL)) {
    state = ac->nodes[state].fail;
    if (stats) ++stats->failure_steps;
  }
  size_t t = 0;
  if (has_edge(&ac->nodes[state], ch, &t)) {
    if (stats) ++stats->goto_steps;
    return t;
  }
  return 0;
}

datamunge_status datamunge_algorithms_AhoCorasick_search(const datamunge_algorithms_AhoCorasick* ac,
                                                         const char* text, size_t size,
                                                         datamunge_algorithms_AhoCorasickMatch** matches,
                                                         size_t* count) {
  datamunge_algorithms_AhoCorasickMatch* m = NULL;
  size_t n = 0, cap = 0, state = 0;
  for (size_t i = 0; i < size; ++i) {
    state = step(ac, state, text[i], NULL);
    for (size_t u = state; u != 0; u = ac->nodes[u].dict)
      for (size_t k = 0; k < ac->nodes[u].outputs; ++k) {
        const size_t pi = ac->nodes[u].output[k];
        if (!grow((void**)&m, &cap, n + 1, sizeof *m)) {
          datamunge_free(m);
          *matches = NULL;
          *count = 0;
          return oom();
        }
        m[n].position = i + 1 - ac->sizes[pi];
        m[n].pattern_index = pi;
        ++n;
      }
  }
  *matches = m;
  *count = n;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AhoCorasick_count(const datamunge_algorithms_AhoCorasick* ac, const char* text, size_t size,
                                            size_t* counts) {
  for (size_t i = 0; i < ac->pattern_count; ++i) counts[i] = 0;
  size_t state = 0;
  for (size_t i = 0; i < size; ++i) {
    state = step(ac, state, text[i], NULL);
    for (size_t u = state; u != 0; u = ac->nodes[u].dict)
      for (size_t k = 0; k < ac->nodes[u].outputs; ++k) ++counts[ac->nodes[u].output[k]];
  }
}

datamunge_status datamunge_algorithms_AhoCorasick_longest_at(const datamunge_algorithms_AhoCorasick* ac,
                                                             const char* text, size_t size,
                                                             datamunge_algorithms_AhoCorasickMatch** matches,
                                                             size_t* count) {
  *matches = NULL;
  *count = 0;
  datamunge_algorithms_AhoCorasickMatch* all = NULL;
  size_t total = 0;
  DATAMUNGE_TRY(datamunge_algorithms_AhoCorasick_search(ac, text, size, &all, &total));
  if (total == 0) return DATAMUNGE_OK;
  size_t* best = (size_t*)datamunge_calloc(size, sizeof(size_t));
  if (!best) {
    datamunge_free(all);
    return oom();
  }
  for (size_t i = 0; i < size; ++i) best[i] = SIZE_MAX;
  size_t distinct = 0;
  for (size_t k = 0; k < total; ++k) {
    size_t* b = &best[all[k].position];
    if (*b == SIZE_MAX) {
      *b = all[k].pattern_index;
      ++distinct;
    } else if (ac->sizes[all[k].pattern_index] > ac->sizes[*b]) {
      *b = all[k].pattern_index;
    }
  }
  size_t w = 0;
  for (size_t i = 0; i < size; ++i)
    if (best[i] != SIZE_MAX) {
      all[w].position = i;
      all[w].pattern_index = best[i];
      ++w;
    }
  datamunge_free(best);
  *matches = all;
  *count = distinct;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_AhoCorasick_scan_stats(const datamunge_algorithms_AhoCorasick* ac, const char* text,
                                                 size_t size, datamunge_algorithms_AhoCorasickScanStats* out) {
  memset(out, 0, sizeof *out);
  size_t state = 0;
  for (size_t i = 0; i < size; ++i) {
    ++out->characters;
    state = step(ac, state, text[i], out);
    for (size_t u = state; u != 0; u = ac->nodes[u].dict) out->matches += ac->nodes[u].outputs;
  }
}

datamunge_status datamunge_algorithms_aho_corasick_search(const char* text, size_t size,
                                                          const datamunge_text* patterns, size_t count,
                                                          datamunge_algorithms_AhoCorasickMatch** matches,
                                                          size_t* match_count) {
  *matches = NULL;
  *match_count = 0;
  datamunge_algorithms_AhoCorasick* ac = NULL;
  DATAMUNGE_TRY(datamunge_algorithms_AhoCorasick_create(patterns, count, &ac));
  const datamunge_status s = datamunge_algorithms_AhoCorasick_search(ac, text, size, matches, match_count);
  datamunge_algorithms_AhoCorasick_destroy(ac);
  return s;
}
