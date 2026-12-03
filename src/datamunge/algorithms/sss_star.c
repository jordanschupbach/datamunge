/** @file sss_star.c
 *  @brief Fail-soft alpha-beta with memory driven by SSS* null-window probes (C port of
 *         sss_star.cpp). */
#include <datamunge/algorithms/sss_star.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <math.h>
#include <string.h>

typedef datamunge_algorithms_GameNode Node;

void datamunge_algorithms_SSSRun_free(datamunge_algorithms_SSSRun* run) {
  if (!run) return;
  datamunge_free(run->history);
  datamunge_free(run->bounds);
  memset(run, 0, sizeof *run);
}

/** @brief Invocation state: memory indexed by flat node, preorder identities and counters. */
typedef struct State {
  const Node* nodes;
  size_t count;
  const datamunge_algorithms_SSSOptions* o;
  datamunge_algorithms_SSSRun* r;
  bool capture;
  size_t* ids;      /* preorder identity per flat node */
  bool* has;        /* table entry present */
  double* lower;    /* table lower bounds */
  double* upper;    /* table upper bounds */
  size_t table_size;
  size_t records;
  double* leaves;
  size_t leaf_count;
  size_t history_cap, bounds_cap;
} State;

static datamunge_status record(State* s) {
  if (s->records == SIZE_MAX || (s->o->max_records && s->records >= s->o->max_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: records");
  ++s->records;
  return DATAMUNGE_OK;
}

static datamunge_status grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap * 2 : 16;
  if (c < need) c = need;
  void* q = datamunge_realloc(*p, c * elem);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "SSS: out of memory");
  *p = q;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Preorder validation of the reachable tree; collects the leaf values. */
static datamunge_status validate(State* s, size_t i, size_t depth) {
  if (depth > 1024 || (s->o->max_depth && depth > s->o->max_depth))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: depth");
  if (s->r->preflight_nodes == SIZE_MAX || (s->o->max_nodes && s->r->preflight_nodes >= s->o->max_nodes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: nodes");
  if (s->ids[i] != SIZE_MAX) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: node reached twice");
  s->ids[i] = s->r->preflight_nodes++;
  const Node* node = &s->nodes[i];
  if (!node->leaf && (node->first_child > s->count || node->child_count > s->count - node->first_child))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: child index out of range");
  if (node->leaf) {
    if (node->child_count || !isfinite(node->value))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: finite terminal leaf");
    s->leaves[s->leaf_count++] = node->value;
    ++s->r->preflight_leaf_reads;
  } else {
    if (!node->child_count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: empty internal node");
    for (size_t c = 0; c < node->child_count; ++c) DATAMUNGE_TRY(validate(s, node->first_child + c, depth + 1));
  }
  return DATAMUNGE_OK;
}

static double maxd(double a, double b) { return a < b ? b : a; }
static double mind(double a, double b) { return b < a ? b : a; }

/** @brief One fail-soft alpha-beta-with-memory call. */
static datamunge_status search(State* s, size_t i, double alpha, double beta, bool maximizing, double* out) {
  datamunge_algorithms_SSSRun* r = s->r;
  if (r->result.nodes_visited == LLONG_MAX ||
      (s->o->max_search_visits && (size_t)r->result.nodes_visited >= s->o->max_search_visits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: visits");
  ++r->result.nodes_visited;
  const double inf = INFINITY;
  if (s->has[i]) {
    ++r->table_hits;
    if (s->lower[i] >= beta) {
      ++r->result.cutoffs;
      *out = s->lower[i];
      return DATAMUNGE_OK;
    }
    if (s->upper[i] <= alpha) {
      ++r->result.cutoffs;
      *out = s->upper[i];
      return DATAMUNGE_OK;
    }
    alpha = maxd(alpha, s->lower[i]);
    beta = mind(beta, s->upper[i]);
  }
  const Node* node = &s->nodes[i];
  double value;
  if (node->leaf) {
    if (r->result.leaves_evaluated == LLONG_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: leaf counter");
    ++r->result.leaves_evaluated;
    value = node->value;
  } else if (maximizing) {
    value = -inf;
    double a = alpha;
    for (size_t c = 0; c < node->child_count; ++c) {
      if (value >= beta) {
        ++r->result.cutoffs;
        break;
      }
      double v;
      DATAMUNGE_TRY(search(s, node->first_child + c, a, beta, false, &v));
      value = maxd(value, v);
      a = maxd(a, value);
    }
  } else {
    value = inf;
    double b = beta;
    for (size_t c = 0; c < node->child_count; ++c) {
      if (value <= alpha) {
        ++r->result.cutoffs;
        break;
      }
      double v;
      DATAMUNGE_TRY(search(s, node->first_child + c, alpha, b, true, &v));
      value = mind(value, v);
      b = mind(b, value);
    }
  }
  double lo = -inf, hi = inf;
  if (value <= alpha)
    hi = value;
  else if (value >= beta)
    lo = value;
  else
    lo = hi = value;
  if (s->has[i]) {
    lo = maxd(lo, s->lower[i]);
    hi = mind(hi, s->upper[i]);
  } else {
    s->has[i] = true;
    ++s->table_size;
  }
  s->lower[i] = lo;
  s->upper[i] = hi;
  if (lo > hi) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "SSS: crossed memory interval");
  if (s->capture) {
    DATAMUNGE_TRY(record(s));
    DATAMUNGE_TRY(grow((void**)&r->bounds, &s->bounds_cap, r->bound_count + 1, sizeof *r->bounds));
    r->bounds[r->bound_count].node = s->ids[i];
    r->bounds[r->bound_count].lower = lo;
    r->bounds[r->bound_count].upper = hi;
    ++r->bound_count;
  }
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Stable bottom-up merge sort of doubles (finite values). */
static void sort_doubles(double* a, double* tmp, size_t n) {
  for (size_t w = 1; w < n; w *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * w) {
      size_t mid = lo + w < n ? lo + w : n, hi = lo + 2 * w < n ? lo + 2 * w : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

static datamunge_status drive(State* s, bool maximizing, double resolution) {
  datamunge_algorithms_SSSRun* r = s->r;
  const datamunge_algorithms_SSSOptions* o = s->o;
  DATAMUNGE_TRY(validate(s, 0, 0));
  {
    double* tmp = (double*)datamunge_alloc(s->leaf_count * sizeof(double));
    if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "SSS: out of memory");
    sort_doubles(s->leaves, tmp, s->leaf_count);
    datamunge_free(tmp);
  }
  for (size_t i = 1; i < s->leaf_count; ++i)
    if (s->leaves[i] != s->leaves[i - 1] && (long double)s->leaves[i] - s->leaves[i - 1] < resolution)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: leaf gaps below resolution");
  const double maximum = s->leaves[s->leaf_count - 1], inf = INFINITY;
  double guess = maximum + resolution;
  if (!isfinite(guess) || guess <= maximum) guess = maximum;
  r->lower = -inf;
  r->upper = inf;
  r->result.value = guess;
  while (r->lower < r->upper && r->probes < o->max_probes) {
    double beta = guess;
    if (guess == r->lower) {
      beta = guess + resolution;
      if (beta <= guess) beta = nextafter(guess, inf);
    }
    double alpha = isinf(beta) ? guess : beta - resolution;
    if (alpha >= beta) alpha = nextafter(beta, -inf);
    DATAMUNGE_TRY(search(s, 0, alpha, beta, maximizing, &guess));
    if (guess < beta)
      r->upper = guess;
    else
      r->lower = guess;
    r->result.value = guess;
    if (s->capture) {
      DATAMUNGE_TRY(record(s));
      DATAMUNGE_TRY(grow((void**)&r->history, &s->history_cap, r->history_count + 1, sizeof *r->history));
      datamunge_algorithms_SSSProbe* p = &r->history[r->history_count++];
      p->index = r->probes;
      p->alpha = alpha;
      p->beta = beta;
      p->value = guess;
      p->lower = r->lower;
      p->upper = r->upper;
      p->search_leaf_reads = r->result.leaves_evaluated;
      p->search_visits = r->result.nodes_visited;
      p->table_entries = s->table_size;
    }
    ++r->probes;
  }
  r->converged = r->lower >= r->upper;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sss_star_run(const datamunge_algorithms_GameTree* tree, bool maximizing,
                                                   double resolution, const datamunge_algorithms_SSSOptions* o,
                                                   bool capture, datamunge_algorithms_SSSRun* out) {
  if (!isfinite(resolution) || resolution <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: resolution");
  datamunge_algorithms_SSSRun r;
  memset(&r, 0, sizeof r);
  r.result.best_child = -1;
  State s;
  memset(&s, 0, sizeof s);
  if (!tree->count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: empty tree");
  s.nodes = tree->nodes;
  s.count = tree->count;
  s.o = o;
  s.r = &r;
  s.capture = capture;
  const size_t n = tree->count;
  s.ids = (size_t*)datamunge_alloc(n * sizeof(size_t));
  s.has = (bool*)datamunge_alloc(n * sizeof(bool));
  s.lower = (double*)datamunge_alloc(n * sizeof(double));
  s.upper = (double*)datamunge_alloc(n * sizeof(double));
  s.leaves = (double*)datamunge_alloc(n * sizeof(double));
  datamunge_status st;
  if (!s.ids || !s.has || !s.lower || !s.upper || !s.leaves) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SSS: out of memory");
  } else {
    memset(s.has, 0, n * sizeof(bool));
    for (size_t i = 0; i < n; ++i) s.ids[i] = SIZE_MAX;
    st = drive(&s, maximizing, resolution);
  }
  datamunge_free(s.ids);
  datamunge_free(s.has);
  datamunge_free(s.lower);
  datamunge_free(s.upper);
  datamunge_free(s.leaves);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SSSRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sss_star(const datamunge_algorithms_GameTree* tree, bool maximizing,
                                               double resolution, datamunge_algorithms_GameResult* out) {
  const datamunge_algorithms_SSSOptions o = datamunge_algorithms_SSSOptions_default();
  datamunge_algorithms_SSSRun r;
  DATAMUNGE_TRY(datamunge_algorithms_sss_star_run(tree, maximizing, resolution, &o, false, &r));
  const bool converged = r.converged;
  const datamunge_algorithms_GameResult result = r.result;
  datamunge_algorithms_SSSRun_free(&r);
  if (!converged) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "SSS: unresolved probe cap");
  *out = result;
  return DATAMUNGE_OK;
}

/** @brief Fixture generator state. */
typedef struct Fixture {
  datamunge_random_MersenneTwister32 rng;
  Node* nodes;
  size_t count, cap, generated, max_nodes;
} Fixture;

/** @brief Generates the subtree at slot @p slot depth first (children in a fresh contiguous block). */
static datamunge_status fixture(Fixture* f, size_t slot, int depth) {
  if (f->generated == SIZE_MAX || (f->max_nodes && f->generated >= f->max_nodes))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SSS: fixture nodes");
  ++f->generated;
  if (!depth) {
    f->nodes[slot].leaf = true;
    f->nodes[slot].value = (double)(datamunge_random_MersenneTwister32_next(&f->rng) % 21) - 10;
    f->nodes[slot].first_child = 0;
    f->nodes[slot].child_count = 0;
    return DATAMUNGE_OK;
  }
  const size_t count = 2 + (size_t)(datamunge_random_MersenneTwister32_next(&f->rng) % 3);
  const size_t first = f->count;
  DATAMUNGE_TRY(grow((void**)&f->nodes, &f->cap, first + count, sizeof(Node)));
  f->count += count;
  f->nodes[slot].leaf = false;
  f->nodes[slot].value = 0;
  f->nodes[slot].first_child = first;
  f->nodes[slot].child_count = count;
  for (size_t c = 0; c < count; ++c) DATAMUNGE_TRY(fixture(f, first + c, depth - 1));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sss_example_tree(int depth, uint32_t seed, size_t max_nodes,
                                                       datamunge_algorithms_GameTree* out) {
  if (depth < 0 || depth > 10) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SSS: fixture depth");
  Fixture f;
  memset(&f, 0, sizeof f);
  datamunge_random_MersenneTwister32_seed(&f.rng, seed);
  f.max_nodes = max_nodes;
  datamunge_status s = grow((void**)&f.nodes, &f.cap, 1, sizeof(Node));
  if (s == DATAMUNGE_OK) {
    f.count = 1;
    s = fixture(&f, 0, depth);
  }
  if (s != DATAMUNGE_OK) {
    datamunge_free(f.nodes);
    return s;
  }
  out->nodes = f.nodes;
  out->count = f.count;
  return DATAMUNGE_OK;
}
