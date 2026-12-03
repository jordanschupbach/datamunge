/** @file tree_pruning.c
 *  @brief Weakest-link pruning, its cross-validation and plot (C port of tree_pruning.cpp).
 */
#include <datamunge/stats/tree_pruning.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

typedef datamunge_stats_BinaryTreeNode Node;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "tree pruning: out of memory"); }

static datamunge_status validate(const Node* t, size_t n) {
  size_t i;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree pruning: empty tree");
  for (i = 0; i < n; ++i)
    if (!t[i].leaf && (t[i].left >= n || t[i].right >= n))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree pruning: malformed tree");
  return DATAMUNGE_OK;
}

static double node_risk(const Node* n) {
  if (n->class_count) {
    const double* c = n->class_counts;
    size_t k, best = 0;
    for (k = 1; k < n->class_count; ++k)
      if (c[best] < c[k]) best = k;
    return (double)n->samples - c[best];
  }
  return n->impurity * (double)n->samples;
}

/** Leaves and risk of the current subtree below i, treating collapsed nodes as leaves. */
static void subtree(const Node* t, const char* cut, size_t i, size_t* leaves, double* risk) {
  size_t a, b;
  double ra, rb;
  if (t[i].leaf || cut[i]) {
    *leaves = 1, *risk = node_risk(&t[i]);
    return;
  }
  subtree(t, cut, t[i].left, &a, &ra);
  subtree(t, cut, t[i].right, &b, &rb);
  *leaves = a + b, *risk = ra + rb;
}

typedef struct Gain {
  double g;
  size_t i;
} Gain;

/** A growable list of (gain, node) pairs. */
typedef struct GainList {
  Gain* items;
  size_t size, capacity;
  int failed;
} GainList;

static void gain_push(GainList* g, double v, size_t i) {
  if (g->failed) return;
  if (g->size == g->capacity) {
    const size_t cap = g->capacity ? 2 * g->capacity : 16;
    Gain* items = (Gain*)datamunge_realloc(g->items, cap * sizeof(Gain));
    if (!items) {
      g->failed = 1;
      return;
    }
    g->items = items, g->capacity = cap;
  }
  g->items[g->size].g = v;
  g->items[g->size].i = i;
  ++g->size;
}

/** Appends (gain, node) in preorder. */
static void weakest(const Node* t, const char* cut, size_t i, GainList* g) {
  size_t leaves;
  double risk;
  if (t[i].leaf || cut[i]) return;
  subtree(t, cut, i, &leaves, &risk);
  gain_push(g, (node_risk(&t[i]) - risk) / (double)(leaves - 1), i);
  weakest(t, cut, t[i].left, g);
  weakest(t, cut, t[i].right, g);
}

/** A growable node array. */
typedef struct NodeList {
  Node* items;
  size_t size, capacity;
  int failed;
} NodeList;

/** Preorder copy of the pruned tree; returns the new index of node i. */
static size_t extract_from(const Node* t, const char* cut, size_t i, NodeList* out) {
  size_t k, l, r;
  if (out->failed) return 0;
  if (out->size == out->capacity) {
    const size_t cap = out->capacity ? 2 * out->capacity : 16;
    Node* items = (Node*)datamunge_realloc(out->items, cap * sizeof(Node));
    if (!items) {
      out->failed = 1;
      return 0;
    }
    out->items = items, out->capacity = cap;
  }
  k = out->size++;
  out->items[k] = t[i];
  if (t[i].leaf || cut[i]) {
    out->items[k].leaf = 1, out->items[k].left = out->items[k].right = 0;
    return k;
  }
  l = extract_from(t, cut, t[i].left, out);
  r = extract_from(t, cut, t[i].right, out);
  if (out->failed) return 0;
  out->items[k].left = l, out->items[k].right = r;
  return k;
}

void datamunge_stats_PruningPath_clear(datamunge_stats_PruningPath* path) {
  size_t k;
  if (!path) return;
  for (k = 0; k < path->n_steps; ++k) datamunge_free(path->steps[k].tree);
  datamunge_free(path->steps);
  path->steps = NULL;
  path->n_steps = 0;
}

datamunge_status datamunge_stats_cost_complexity_path(const Node* t, size_t n, datamunge_stats_PruningPath* out) {
  char* cut = NULL;
  GainList g = {NULL, 0, 0, 0};
  size_t guard, cap = 0;
  double alpha = 0;
  datamunge_status st;
  out->steps = NULL;
  out->n_steps = 0;
  DATAMUNGE_TRY(validate(t, n));
  cut = (char*)datamunge_alloc(n);
  if (!cut) {
    st = no_memory();
    goto done;
  }
  memset(cut, 0, n);
  for (guard = 0; guard <= n; ++guard) {
    /* Collapse every node whose g does not exceed the current alpha (ties and zero-gain splits). */
    int changed = 1;
    size_t leaves, j;
    double risk;
    NodeList tree = {NULL, 0, 0, 0};
    datamunge_stats_PruningStep* s;
    while (changed) {
      const double fa = fabs(alpha);
      const double limit = alpha + 1e-12 * (1.0 < fa ? fa : 1.0);
      changed = 0;
      g.size = 0;
      weakest(t, cut, 0, &g);
      if (g.failed) {
        st = no_memory();
        goto done;
      }
      for (j = 0; j < g.size; ++j)
        if (g.items[j].g <= limit) cut[g.items[j].i] = 1, changed = 1;
    }
    subtree(t, cut, 0, &leaves, &risk);
    if (out->n_steps == cap) {
      const size_t ncap = cap ? 2 * cap : 8;
      datamunge_stats_PruningStep* steps =
          (datamunge_stats_PruningStep*)datamunge_realloc(out->steps, ncap * sizeof(datamunge_stats_PruningStep));
      if (!steps) {
        st = no_memory();
        goto done;
      }
      out->steps = steps, cap = ncap;
    }
    extract_from(t, cut, 0, &tree);
    if (tree.failed) {
      datamunge_free(tree.items);
      st = no_memory();
      goto done;
    }
    s = &out->steps[out->n_steps++];
    s->alpha = alpha, s->leaves = leaves, s->risk = risk, s->tree = tree.items, s->n_nodes = tree.size;
    g.size = 0;
    weakest(t, cut, 0, &g);
    if (g.failed) {
      st = no_memory();
      goto done;
    }
    if (g.size == 0) break;
    {
      /* std::ranges::min_element over (gain, node) pairs. */
      size_t m = 0;
      for (j = 1; j < g.size; ++j)
        if (g.items[j].g < g.items[m].g || (!(g.items[m].g < g.items[j].g) && g.items[j].i < g.items[m].i)) m = j;
      alpha = g.items[m].g;
    }
  }
  st = DATAMUNGE_OK;
done:
  datamunge_free(cut);
  datamunge_free(g.items);
  if (st != DATAMUNGE_OK) datamunge_stats_PruningPath_clear(out);
  return st;
}

datamunge_status datamunge_stats_prune_tree(const Node* t, size_t n, double alpha, Node** out, size_t* n_out) {
  datamunge_stats_PruningPath path;
  size_t k = 0;
  *out = NULL;
  *n_out = 0;
  if (!(alpha >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "prune_tree: alpha must be non-negative");
  DATAMUNGE_TRY(datamunge_stats_cost_complexity_path(t, n, &path));
  while (k + 1 < path.n_steps && path.steps[k + 1].alpha <= alpha) ++k;
  *out = path.steps[k].tree;
  *n_out = path.steps[k].n_nodes;
  path.steps[k].tree = NULL;
  datamunge_stats_PruningPath_clear(&path);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_tree_predict(const Node* t, size_t n, const double* x, size_t nx, double* out) {
  size_t i = 0, guard;
  DATAMUNGE_TRY(validate(t, n));
  for (guard = 0; !t[i].leaf; ++guard) {
    if (guard > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_predict: tree has a cycle");
    if (t[i].feature >= nx)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_predict: feature index outside the observation");
    i = x[t[i].feature] <= t[i].threshold ? t[i].left : t[i].right;
  }
  *out = t[i].value;
  return DATAMUNGE_OK;
}

void datamunge_stats_CostComplexityCV_clear(datamunge_stats_CostComplexityCV* cv) {
  if (!cv) return;
  datamunge_stats_PruningPath_clear(&cv->path);
  datamunge_free(cv->alpha);
  datamunge_free(cv->cv_error);
  datamunge_free(cv->cv_se);
  memset(cv, 0, sizeof *cv);
}

datamunge_status datamunge_stats_cross_validate_cost_complexity(const Node* full, size_t n_full,
                                                               datamunge_stats_TreeFitFn fit, void* user,
                                                               const datamunge_cvec_f64* x, size_t nx, const double* y,
                                                               size_t n, const size_t* fold, size_t nfold,
                                                               datamunge_stats_CostComplexityCV* out) {
  size_t folds, K, k, f, i;
  double* loss = NULL;
  size_t *train = NULL, *test = NULL;
  datamunge_stats_PruningPath fp = {NULL, 0};
  datamunge_status st;
  double nd;
  memset(out, 0, sizeof *out);
  if (n == 0 || nx != n || nfold != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_validate_cost_complexity: sizes do not match");
  folds = fold[0];
  for (i = 1; i < n; ++i)
    if (folds < fold[i]) folds = fold[i];
  folds += 1;
  if (folds < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_validate_cost_complexity: need at least two folds");
  DATAMUNGE_TRY(datamunge_stats_cost_complexity_path(full, n_full, &out->path));
  out->classification = full[0].class_count != 0;
  K = out->path.n_steps;
  out->alpha = (double*)datamunge_alloc(K * sizeof(double));
  out->cv_error = (double*)datamunge_alloc(K * sizeof(double));
  out->cv_se = (double*)datamunge_alloc(K * sizeof(double));
  loss = (double*)datamunge_alloc(K * n * sizeof(double));
  train = (size_t*)datamunge_alloc(n * sizeof(size_t));
  test = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!out->alpha || !out->cv_error || !out->cv_se || !loss || !train || !test) {
    st = no_memory();
    goto done;
  }
  for (k = 0; k < K; ++k)
    out->alpha[k] = k + 1 < K ? sqrt(out->path.steps[k].alpha * out->path.steps[k + 1].alpha) : INFINITY;
  memset(loss, 0, K * n * sizeof(double));
  for (f = 0; f < folds; ++f) {
    size_t ntrain = 0, ntest = 0, n_tree = 0;
    const Node* tree = NULL;
    for (i = 0; i < n; ++i) {
      if (fold[i] == f)
        test[ntest++] = i;
      else
        train[ntrain++] = i;
    }
    if (ntest == 0 || ntrain == 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cross_validate_cost_complexity: empty fold");
      goto done;
    }
    TRY_GOTO(fit(user, train, ntrain, &tree, &n_tree));
    TRY_GOTO(datamunge_stats_cost_complexity_path(tree, n_tree, &fp));
    for (k = 0; k < K; ++k) {
      size_t s = 0, q;
      while (s + 1 < fp.n_steps && fp.steps[s + 1].alpha <= out->alpha[k]) ++s;
      for (q = 0; q < ntest; ++q) {
        const size_t r = test[q];
        double pr, yv = y[r];
        const double* row = x[r].data;
        double* tmp = NULL;
        if (x[r].stride != 1 && x[r].size) {
          size_t c;
          tmp = (double*)datamunge_alloc(x[r].size * sizeof(double));
          if (!tmp) {
            st = no_memory();
            goto done;
          }
          for (c = 0; c < x[r].size; ++c) tmp[c] = x[r].data[(ptrdiff_t)c * x[r].stride];
          row = tmp;
        }
        st = datamunge_stats_tree_predict(fp.steps[s].tree, fp.steps[s].n_nodes, row, x[r].size, &pr);
        datamunge_free(tmp);
        if (st != DATAMUNGE_OK) goto done;
        loss[k * n + r] = out->classification ? (pr != yv ? 1.0 : 0.0) : (pr - yv) * (pr - yv);
      }
    }
    datamunge_stats_PruningPath_clear(&fp);
  }
  nd = (double)n;
  for (k = 0; k < K; ++k) {
    double m = 0.0, ss = 0;
    for (i = 0; i < n; ++i) m = m + loss[k * n + i];
    m = m / nd;
    for (i = 0; i < n; ++i) ss += (loss[k * n + i] - m) * (loss[k * n + i] - m);
    out->cv_error[k] = m;
    out->cv_se[k] = sqrt(ss / (nd - 1) / nd);
  }
  out->root_error = out->path.steps[K - 1].risk / (double)(full[0].samples > 0 ? full[0].samples : n);
  out->best = 0;
  for (k = 1; k < K; ++k)
    if (out->cv_error[k] < out->cv_error[out->best]) out->best = k;
  {
    const double limit = out->cv_error[out->best] + out->cv_se[out->best];
    out->one_se = out->best;
    for (k = K; k-- > 0;)
      if (out->cv_error[k] <= limit) {
        out->one_se = k; /* largest step index = smallest tree within one SE */
        break;
      }
  }
  st = DATAMUNGE_OK;
done:
  datamunge_stats_PruningPath_clear(&fp);
  datamunge_free(loss);
  datamunge_free(train);
  datamunge_free(test);
  if (st != DATAMUNGE_OK) datamunge_stats_CostComplexityCV_clear(out);
  return st;
}

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kRed = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kLight = {156, 163, 175, 0.8};

static void alpha_text(datamunge_text_buffer* b, double v) {
  if (isinf(v))
    datamunge_text_append(b, datamunge_text_of("\xe2\x88\x9e"));
  else
    datamunge_text_appendf(b, "%.3g", v);
}

datamunge_status datamunge_stats_plot_cost_complexity(datamunge_plot_PlotBuilder* p, const size_t* leaves,
                                                     const double* risk, size_t K, const double* alpha,
                                                     size_t n_alpha, const double* cv_error, size_t n_error,
                                                     const double* cv_se, size_t n_se, double root_error,
                                                     bool classification, size_t best, size_t one_se) {
  static const datamunge_plot_RGB line_color = {148, 163, 184, 1.0}, green = {22, 163, 74, 1.0};
  const datamunge_text empty = {"", 0};
  double *buf = NULL, *lv, *tr, *ce, *lo, *hi;
  datamunge_text_buffer b = {0};
  double root, n_root, line, top = 1.05, lvmax;
  size_t k;
  datamunge_status st;
  if (K == 0 || n_error != K || n_se != K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cost_complexity: empty result");
  if (best >= K || one_se >= K || n_alpha <= best || n_alpha <= one_se)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_cost_complexity: step index out of range");
  buf = (double*)datamunge_alloc(5 * K * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_cost_complexity: out of memory");
  lv = buf, tr = buf + K, ce = buf + 2 * K, lo = buf + 3 * K, hi = buf + 4 * K;
  root = root_error > 0 ? root_error : 1.0;
  n_root = risk[K - 1] / root; /* training rows */
  for (k = 0; k < K; ++k) {
    lv[k] = (double)leaves[k];
    tr[k] = risk[k] / n_root / root;
    ce[k] = cv_error[k] / root;
    lo[k] = (cv_error[k] - cv_se[k]) / root, hi[k] = (cv_error[k] + cv_se[k]) / root;
  }
  line = (cv_error[best] + cv_se[best]) / root;
  TRY_GOTO(datamunge_plot_abline(p, line, 0.0, line_color, 1.2));
  TRY_GOTO(datamunge_plot_abline(p, 1.0, 0.0, kLight, 1.0));
  TRY_GOTO(datamunge_plot_line(p, lv, K, tr, K, datamunge_text_of("training"), kGrey, 2.0));
  TRY_GOTO(datamunge_plot_points(p, lv, K, tr, K, empty, kGrey, 4));
  TRY_GOTO(datamunge_plot_segments(p, lv, K, lo, K, lv, K, hi, K, kBlue, 1.6));
  TRY_GOTO(datamunge_plot_line(p, lv, K, ce, K, datamunge_text_of("cross-validated (\xc2\xb1" "1 SE)"), kBlue, 2.0));
  TRY_GOTO(datamunge_plot_points(p, lv, K, ce, K, empty, kBlue, 5));
  TRY_GOTO(datamunge_plot_points(p, &lv[best], 1, &ce[best], 1, datamunge_text_of("minimum"), kRed, 9));
  TRY_GOTO(datamunge_plot_points(p, &lv[one_se], 1, &ce[one_se], 1, datamunge_text_of("one-SE rule"), green, 9));
  for (k = 0; k < K; ++k) top = top < hi[k] ? hi[k] : top;
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Cost-complexity pruning")));
  datamunge_text_appendf(&b, "minimum: %zu leaves (\xce\xb1 ", leaves[best]);
  alpha_text(&b, alpha[best]);
  datamunge_text_appendf(&b, "); one-SE rule: %zu leaves (\xce\xb1 ", leaves[one_se]);
  alpha_text(&b, alpha[one_se]);
  datamunge_text_append(&b, datamunge_text_of(")"));
  if (b.failed) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_cost_complexity: out of memory");
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(b.data, b.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Leaves")));
  TRY_GOTO(datamunge_plot_set_text(
      p, DATAMUNGE_PLOT_Y_LABEL,
      datamunge_text_of(classification ? "Misclassification rate / root" : "Mean squared error / root")));
  lvmax = lv[0];
  for (k = 1; k < K; ++k)
    if (lvmax < lv[k]) lvmax = lv[k];
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0.5, lvmax + 0.5));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.15 * top));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  datamunge_text_buffer_free(&b);
  return st;
}
