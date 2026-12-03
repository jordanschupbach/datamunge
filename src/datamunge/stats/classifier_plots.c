/** @file classifier_plots.c
 *  @brief Model-agnostic classifier evaluation curves and figures (C port of the C++
 *         classifier_plots.cpp). */

#include <datamunge/stats/classifier_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/class_regions.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/delong.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define CHECK(expr)                    \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

#define ALLOC(ptr, count)                                                       \
  do {                                                                          \
    (ptr) = datamunge_alloc(((count) != 0 ? (count) : 1) * sizeof *(ptr));           \
    if (!(ptr)) {                                                               \
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "classifier_plots: out of memory"); \
      goto done;                                                                \
    }                                                                           \
  } while (0)

#if defined(__GNUC__) || defined(__clang__)
#define DATAMUNGE_PRINTF_LIKE(f, a) __attribute__((format(printf, f, a)))
#else
#define DATAMUNGE_PRINTF_LIKE(f, a)
#endif

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "classifier_plots: out of memory");
}

static datamunge_plot_RGB rgb(int r, int g, int b, double a) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = a;
  return c;
}

static datamunge_plot_RGB with_alpha(datamunge_plot_RGB c, double a) {
  c.alpha = a;
  return c;
}

static datamunge_text empty_text(void) { return datamunge_text_of(""); }

static datamunge_status title3(datamunge_plot_PlotBuilder* p, const char* title, const char* x, const char* y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

static datamunge_status x_limits(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo, hi);
}

static datamunge_status y_limits(datamunge_plot_PlotBuilder* p, double lo, double hi) {
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo, hi);
}

/* A fresh plot on the unit square with the given labels. */
static datamunge_status unit_plot(datamunge_plot_PlotBuilder* p, const char* title, const char* x, const char* y) {
  DATAMUNGE_TRY(title3(p, title, x, y));
  DATAMUNGE_TRY(x_limits(p, 0, 1));
  return y_limits(p, 0, 1);
}

static datamunge_status lines(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y, size_t ny,
                              datamunge_plot_RGB c, double w) {
  return datamunge_plot_line(p, x, nx, y, ny, empty_text(), c, w);
}

static datamunge_status normal_quantile(double p, double* out) { return datamunge_random_normal_quantile(p, 0.0, 1.0, out); }

/* ------------------------------------------------------------------ text helpers */

/* A growable array of texts whose bytes live in an owned buffer (offsets until finished). */
typedef struct text_list {
  datamunge_text_buffer bytes;
  size_t* offsets; /* 2 per entry: start, length */
  size_t n, cap;
  datamunge_text* views;
} text_list;

static datamunge_status text_list_addf(text_list* l, const char* format, ...) DATAMUNGE_PRINTF_LIKE(2, 3);

static datamunge_status text_list_addf(text_list* l, const char* format, ...) {
  va_list args;
  const size_t start = l->bytes.size;
  if (l->n == l->cap) {
    const size_t nc = l->cap ? 2 * l->cap : 8;
    size_t* g = (size_t*)datamunge_realloc(l->offsets, 2 * nc * sizeof *g);
    if (!g) return no_memory();
    l->offsets = g, l->cap = nc;
  }
  va_start(args, format);
  datamunge_text_vappendf(&l->bytes, format, args);
  va_end(args);
  if (l->bytes.failed) return no_memory();
  l->offsets[2 * l->n] = start, l->offsets[2 * l->n + 1] = l->bytes.size - start;
  ++l->n;
  return DATAMUNGE_OK;
}

/* Views of every entry (valid until the next add). */
static datamunge_status text_list_views(text_list* l) {
  size_t i;
  datamunge_free(l->views);
  l->views = (datamunge_text*)datamunge_alloc((l->n ? l->n : 1) * sizeof *l->views);
  if (!l->views) return no_memory();
  for (i = 0; i < l->n; ++i) l->views[i].data = l->bytes.data + l->offsets[2 * i], l->views[i].size = l->offsets[2 * i + 1];
  return DATAMUNGE_OK;
}

static void text_list_free(text_list* l) {
  datamunge_text_buffer_free(&l->bytes);
  datamunge_free(l->offsets);
  datamunge_free(l->views);
}

#define TXT(t) (int)(t).size, (t).data ? (t).data : ""

/* ------------------------------------------------------------------ shared checks */

/* Validates 0/1 labels against finite scores of the same length. */
static datamunge_status require_binary(const int* truth, size_t n, size_t n_scores, const double* scores,
                                       const char* who, bool need_both) {
  size_t pos = 0, i;
  if (n != n_scores || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: truth and scores must be nonempty and equally long", who);
  for (i = 0; i < n; ++i) {
    if (truth[i] != 0 && truth[i] != 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: labels must be 0 or 1", who);
    if (!isfinite(scores[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: scores must be finite", who);
    pos += truth[i] == 1;
  }
  if (need_both && (pos == 0 || pos == n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need both positive and negative observations", who);
  if (!need_both && pos == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least one positive observation", who);
  return DATAMUNGE_OK;
}

static datamunge_status require_names(size_t n_names, size_t models, const char* who) {
  if (n_names != 0 && n_names != models) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one name per model", who);
  if (models == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least one model", who);
  return DATAMUNGE_OK;
}

static double count_ones(const int* truth, size_t n) {
  size_t i, c = 0;
  for (i = 0; i < n; ++i) c += truth[i] == 1;
  return (double)c;
}

/* Distinct-score groups in decreasing score order with their positive and negative counts. */
typedef struct score_group {
  double score;
  size_t pos, neg;
} score_group;

/* Stable merge sort of indices by decreasing score. */
static void sort_desc(size_t* idx, size_t* tmp, size_t n, const double* s) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, hi = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < hi) tmp[k++] = s[idx[b]] > s[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/* Groups by distinct score, highest first (*out library-allocated, *count groups). Equal scores
 * keep observation order (a stable sort), so a group's score is its first observation's. */
static datamunge_status groups_desc(const int* truth, const double* scores, size_t n, score_group** out,
                                    size_t* count) {
  size_t *idx = (size_t*)datamunge_alloc((2 * n + 1) * sizeof *idx), i, m = 0;
  score_group* g;
  if (!idx) return no_memory();
  g = (score_group*)datamunge_alloc((n ? n : 1) * sizeof *g);
  if (!g) {
    datamunge_free(idx);
    return no_memory();
  }
  for (i = 0; i < n; ++i) idx[i] = i;
  sort_desc(idx, idx + n, n, scores);
  for (i = 0; i < n; ++i) {
    const size_t j = idx[i];
    if (m == 0 || g[m - 1].score != scores[j]) g[m].score = scores[j], g[m].pos = 0, g[m].neg = 0, ++m;
    if (truth[j])
      g[m - 1].pos += 1;
    else
      g[m - 1].neg += 1;
  }
  datamunge_free(idx);
  *out = g, *count = m;
  return DATAMUNGE_OK;
}

/* Wilson score interval for a binomial proportion. */
static void wilson(double successes, double n, double z, double* lo, double* hi) {
  double p, z2, centre, half, a, b;
  if (n <= 0) {
    *lo = 0.0, *hi = 1.0;
    return;
  }
  p = successes / n, z2 = z * z;
  centre = (p + z2 / (2 * n)) / (1 + z2 / n);
  half = z * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
  a = centre - half, b = centre + half;
  *lo = 0.0 < a ? a : 0.0;
  *hi = b < 1.0 ? b : 1.0;
}

/* ------------------------------------------------------------------ confusion matrix */

/* std::string ordering: bytes as unsigned char, then length. */
static int text_cmp(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  if (c != 0) return c;
  return a.size < b.size ? -1 : a.size > b.size ? 1 : 0;
}

/* Stable merge sort of indices into t by text, ties by index. */
static void sort_texts(size_t* idx, size_t* tmp, size_t n, const datamunge_text* t) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, hi = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < hi) tmp[k++] = text_cmp(t[idx[b]], t[idx[a]]) < 0 ? idx[b++] : idx[a++];
      while (a < mid) tmp[k++] = idx[a++];
      while (b < hi) tmp[k++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/* Position (in labels) of the last label equal to v, via the label indices sorted by
 * (text, index); SIZE_MAX if none. */
static size_t find_label(const datamunge_text* labels, const size_t* sorted, size_t k, datamunge_text v) {
  size_t lo = 0, len = k;
  while (len > 0) { /* upper bound: first with text > v */
    const size_t half = len / 2;
    if (!(text_cmp(v, labels[sorted[lo + half]]) < 0))
      lo += half + 1, len -= half + 1;
    else
      len = half;
  }
  if (lo == 0 || text_cmp(labels[sorted[lo - 1]], v) != 0) return SIZE_MAX;
  return sorted[lo - 1];
}

datamunge_status datamunge_stats_confusion_matrix(const datamunge_text* truth, size_t n_truth,
                                                 const datamunge_text* predicted, size_t n_predicted,
                                                 const datamunge_text* labels, size_t n_labels, size_t* k_out,
                                                 datamunge_text** labels_out, size_t** counts_out) {
  datamunge_text *lab = NULL, *all = NULL;
  size_t *sorted = NULL, *counts = NULL, k = 0, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n_truth != n_predicted)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "confusion_matrix: truth and predicted differ in length");
  if (n_labels == 0) {
    const size_t m = n_truth + n_predicted;
    ALLOC(all, m);
    ALLOC(sorted, 2 * m);
    ALLOC(lab, m);
    for (i = 0; i < n_truth; ++i) all[i] = truth[i];
    for (i = 0; i < n_predicted; ++i) all[n_truth + i] = predicted[i];
    for (i = 0; i < m; ++i) sorted[i] = i;
    sort_texts(sorted, sorted + m, m, all);
    for (i = 0; i < m; ++i)
      if (k == 0 || text_cmp(lab[k - 1], all[sorted[i]]) != 0) lab[k++] = all[sorted[i]];
  } else {
    ALLOC(lab, n_labels);
    for (i = 0; i < n_labels; ++i) lab[i] = labels[i];
    k = n_labels;
  }
  datamunge_free(sorted);
  sorted = NULL;
  ALLOC(sorted, 2 * k);
  for (i = 0; i < k; ++i) sorted[i] = i;
  sort_texts(sorted, sorted + k, k, lab);
  if (k != 0 && k > SIZE_MAX / k / sizeof *counts) {
    st = no_memory();
    goto done;
  }
  ALLOC(counts, k * k);
  for (i = 0; i < k * k; ++i) counts[i] = 0;
  for (i = 0; i < n_truth; ++i) {
    const size_t t = find_label(lab, sorted, k, truth[i]), p = find_label(lab, sorted, k, predicted[i]);
    if (t == SIZE_MAX || p == SIZE_MAX) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "confusion_matrix: label not in labels");
      goto done;
    }
    ++counts[t * k + p];
  }
  *k_out = k, *labels_out = lab, *counts_out = counts;
  lab = NULL, counts = NULL;
done:
  datamunge_free(all);
  datamunge_free(sorted);
  datamunge_free(lab);
  datamunge_free(counts);
  return st;
}

void datamunge_stats_confusion_row_rates(const size_t* const* rows, const size_t* lengths, size_t n_rows,
                                        double* out) {
  size_t i, j, o = 0;
  for (i = 0; i < n_rows; ++i) {
    double total = 0.0;
    for (j = 0; j < lengths[i]; ++j) total = total + (double)rows[i][j];
    for (j = 0; j < lengths[i]; ++j) out[o++] = total > 0 ? (double)rows[i][j] / total : 0.0;
  }
}

double datamunge_stats_confusion_accuracy(const size_t* const* rows, const size_t* lengths, size_t n_rows) {
  double diag = 0, total = 0;
  size_t i, j;
  for (i = 0; i < n_rows; ++i)
    for (j = 0; j < lengths[i]; ++j) total += (double)rows[i][j], diag += (double)(i == j ? rows[i][j] : 0);
  return total > 0 ? diag / total : 0.0;
}

void datamunge_stats_class_metrics(const size_t* const* rows, size_t k, datamunge_stats_ClassMetrics* out) {
  size_t c, i;
  for (c = 0; c < k; ++c) {
    const double tp = (double)rows[c][c];
    double col = 0, row = 0;
    datamunge_stats_ClassMetrics m;
    for (i = 0; i < k; ++i) col += (double)rows[i][c], row += (double)rows[c][i];
    m.precision = col > 0 ? tp / col : 0.0;
    m.recall = row > 0 ? tp / row : 0.0;
    m.support = (size_t)row;
    m.f1 = m.precision + m.recall > 0 ? 2 * m.precision * m.recall / (m.precision + m.recall) : 0.0;
    out[c] = m;
  }
}

/* ------------------------------------------------------------------ curves */

void datamunge_stats_RocCurve_free(datamunge_stats_RocCurve* c) {
  if (!c) return;
  datamunge_free(c->fpr);
  c->fpr = c->tpr = c->thresholds = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_roc_curve(const int* truth, size_t n, const double* scores, size_t n_scores,
                                          datamunge_stats_RocCurve* out) {
  score_group* g = NULL;
  size_t ng = 0, i;
  double P, N, tp = 0, fp = 0, auc = 0, *block;
  DATAMUNGE_TRY(require_binary(truth, n, n_scores, scores, "roc_curve", true));
  P = count_ones(truth, n), N = (double)n - P;
  DATAMUNGE_TRY(groups_desc(truth, scores, n, &g, &ng));
  block = (double*)datamunge_alloc(3 * (ng + 1) * sizeof *block);
  if (!block) {
    datamunge_free(g);
    return no_memory();
  }
  out->fpr = block, out->tpr = block + ng + 1, out->thresholds = block + 2 * (ng + 1), out->size = ng + 1;
  out->fpr[0] = 0.0, out->tpr[0] = 0.0, out->thresholds[0] = INFINITY;
  for (i = 0; i < ng; ++i) {
    const double x0 = fp / N, y0 = tp / P;
    tp += (double)g[i].pos, fp += (double)g[i].neg;
    out->fpr[i + 1] = fp / N, out->tpr[i + 1] = tp / P, out->thresholds[i + 1] = g[i].score;
    auc += (fp / N - x0) * (tp / P + y0) / 2;
  }
  out->auc = auc;
  datamunge_free(g);
  return DATAMUNGE_OK;
}

size_t datamunge_stats_youden_index(const double* fpr, size_t n_fpr, const double* tpr, size_t n_tpr) {
  const size_t n = n_fpr < n_tpr ? n_fpr : n_tpr;
  size_t best = 0, k;
  for (k = 1; k < n; ++k)
    if (tpr[k] - fpr[k] > tpr[best] - fpr[best] + 1e-15) best = k;
  return best;
}

void datamunge_stats_MulticlassRoc_free(datamunge_stats_MulticlassRoc* roc) {
  size_t k;
  if (!roc) return;
  for (k = 0; roc->per_class && k < roc->classes; ++k) datamunge_stats_RocCurve_free(&roc->per_class[k]);
  datamunge_free(roc->per_class);
  datamunge_stats_RocCurve_free(&roc->micro);
  datamunge_free(roc->macro_fpr);
  roc->per_class = NULL, roc->classes = 0, roc->macro_fpr = roc->macro_tpr = NULL, roc->macro_size = 0;
}

datamunge_status datamunge_stats_multiclass_roc(const size_t* truth, size_t n, const double* const* probabilities,
                                               const size_t* lengths, size_t K, datamunge_stats_MulticlassRoc* out) {
  datamunge_stats_MulticlassRoc r;
  int* t = NULL;
  double* s = NULL;
  size_t i, k, g;
  datamunge_status st = DATAMUNGE_OK;
  memset(&r, 0, sizeof r);
  if (n == 0 || K < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multiclass_roc: need one probability row per observation and at least two classes");
  for (i = 0; i < n; ++i)
    if (lengths[i] != K || truth[i] >= K)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multiclass_roc: shapes do not match");
  if (n > SIZE_MAX / K / sizeof(double)) return no_memory();
  ALLOC(t, n * K);
  ALLOC(s, n * K);
  r.per_class = (datamunge_stats_RocCurve*)datamunge_calloc(K, sizeof *r.per_class);
  if (!r.per_class) {
    st = no_memory();
    goto done;
  }
  for (k = 0; k < K; ++k) {
    int* tk = t + k * n;
    double* sk = s + k * n;
    for (i = 0; i < n; ++i) tk[i] = truth[i] == k, sk[i] = probabilities[i][k];
    CHECK(datamunge_stats_roc_curve(tk, n, sk, n, &r.per_class[k]));
    r.classes = k + 1;
    r.macro_auc += r.per_class[k].auc / (double)K;
  }
  CHECK(datamunge_stats_roc_curve(t, n * K, s, n * K, &r.micro));
  r.macro_size = 201;
  ALLOC(r.macro_fpr, 2 * r.macro_size);
  r.macro_tpr = r.macro_fpr + r.macro_size;
  for (g = 0; g <= 200; ++g) r.macro_fpr[g] = (double)(int)g / 200.0, r.macro_tpr[g] = 0.0;
  for (k = 0; k < K; ++k) {
    const datamunge_stats_RocCurve* c = &r.per_class[k];
    for (g = 0; g < r.macro_size; ++g) {
      /* Largest TPR reached at or before this FPR (the ROC step function, upper value). */
      const double f = r.macro_fpr[g];
      double best = 0;
      size_t j;
      for (j = 0; j < c->size; ++j)
        if (c->fpr[j] <= f + 1e-12) best = best < c->tpr[j] ? c->tpr[j] : best;
      r.macro_tpr[g] += best / (double)K;
    }
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_free(t);
  datamunge_free(s);
  datamunge_stats_MulticlassRoc_free(&r);
  return st;
}

void datamunge_stats_PrCurve_free(datamunge_stats_PrCurve* c) {
  if (!c) return;
  datamunge_free(c->recall);
  c->recall = c->precision = c->thresholds = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_pr_curve(const int* truth, size_t n, const double* scores, size_t n_scores,
                                         datamunge_stats_PrCurve* out) {
  score_group* g = NULL;
  size_t ng = 0, i;
  double P, tp = 0, fp = 0, ap = 0, *block;
  DATAMUNGE_TRY(require_binary(truth, n, n_scores, scores, "pr_curve", false));
  P = count_ones(truth, n);
  DATAMUNGE_TRY(groups_desc(truth, scores, n, &g, &ng));
  block = (double*)datamunge_alloc(3 * (ng + 1) * sizeof *block);
  if (!block) {
    datamunge_free(g);
    return no_memory();
  }
  out->recall = block, out->precision = block + ng + 1, out->thresholds = block + 2 * (ng + 1), out->size = ng + 1;
  out->prevalence = P / (double)n;
  out->recall[0] = 0.0, out->precision[0] = 1.0, out->thresholds[0] = INFINITY;
  for (i = 0; i < ng; ++i) {
    double rec, prec;
    tp += (double)g[i].pos, fp += (double)g[i].neg;
    rec = tp / P, prec = tp / (tp + fp);
    ap += (rec - out->recall[i]) * prec;
    out->recall[i + 1] = rec, out->precision[i + 1] = prec, out->thresholds[i + 1] = g[i].score;
  }
  out->average_precision = ap;
  datamunge_free(g);
  return DATAMUNGE_OK;
}

void datamunge_stats_CalibrationCurve_free(datamunge_stats_CalibrationCurve* c) {
  if (!c) return;
  datamunge_free(c->mean_predicted);
  datamunge_free(c->count);
  c->mean_predicted = c->observed = c->lower = c->upper = NULL;
  c->count = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_calibration_curve(const int* truth, size_t n, const double* probability,
                                                  size_t n_probability, size_t bins,
                                                  datamunge_stats_CalibrationCurve* out) {
  double *sp = NULL, *sy = NULL, *block = NULL, brier = 0, ece = 0, z = 0;
  size_t *nb = NULL, *count = NULL, i, b, m = 0;
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(require_binary(truth, n, n_probability, probability, "calibration_curve", false));
  bins = bins < 1 ? 1 : bins;
  if (bins > SIZE_MAX / 4 / sizeof(double)) return no_memory();
  ALLOC(sp, 2 * bins);
  sy = sp + bins;
  ALLOC(nb, bins);
  for (b = 0; b < bins; ++b) sp[b] = sy[b] = 0.0, nb[b] = 0;
  for (i = 0; i < n; ++i) {
    const double p = probability[i];
    size_t k;
    if (p < 0 || p > 1) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "calibration_curve: probabilities must lie in [0, 1]");
      goto done;
    }
    k = (size_t)(p * (double)bins);
    k = k < bins - 1 ? k : bins - 1;
    sp[k] += p, sy[k] += truth[i], ++nb[k];
    brier += (p - truth[i]) * (p - truth[i]) / (double)n;
  }
  CHECK(normal_quantile(0.975, &z));
  for (b = 0; b < bins; ++b) m += nb[b] != 0;
  ALLOC(block, 4 * m);
  ALLOC(count, m);
  out->mean_predicted = block, out->observed = block + m, out->lower = block + 2 * m, out->upper = block + 3 * m;
  out->count = count, out->size = m;
  m = 0;
  for (b = 0; b < bins; ++b) {
    double d;
    if (!nb[b]) continue;
    d = (double)nb[b];
    out->mean_predicted[m] = sp[b] / d, out->observed[m] = sy[b] / d, out->count[m] = nb[b];
    wilson(sy[b], d, z, &out->lower[m], &out->upper[m]);
    ece += d / (double)n * fabs(sy[b] / d - sp[b] / d);
    ++m;
  }
  out->ece = ece, out->brier = brier;
  block = NULL, count = NULL;
done:
  datamunge_free(sp);
  datamunge_free(nb);
  datamunge_free(block);
  datamunge_free(count);
  return st;
}

void datamunge_stats_ThresholdCurve_free(datamunge_stats_ThresholdCurve* c) {
  if (!c) return;
  datamunge_free(c->thresholds);
  c->thresholds = c->sensitivity = c->specificity = c->precision = c->f1 = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_threshold_curve(const int* truth, size_t n, const double* scores, size_t n_scores,
                                                datamunge_stats_ThresholdCurve* out) {
  score_group* g = NULL;
  size_t ng = 0, i;
  double P, N, tp = 0, fp = 0, *block;
  DATAMUNGE_TRY(require_binary(truth, n, n_scores, scores, "threshold_curve", true));
  P = count_ones(truth, n), N = (double)n - P;
  DATAMUNGE_TRY(groups_desc(truth, scores, n, &g, &ng));
  block = (double*)datamunge_alloc((5 * ng + 1) * sizeof *block);
  if (!block) {
    datamunge_free(g);
    return no_memory();
  }
  out->thresholds = block, out->sensitivity = block + ng, out->specificity = block + 2 * ng;
  out->precision = block + 3 * ng, out->f1 = block + 4 * ng, out->size = ng;
  for (i = 0; i < ng; ++i) {
    const size_t r = ng - 1 - i; /* rows reversed: increasing thresholds */
    double sens, spec, prec, f1;
    tp += (double)g[i].pos, fp += (double)g[i].neg;
    sens = tp / P, spec = 1 - fp / N, prec = tp + fp > 0 ? tp / (tp + fp) : 1.0;
    f1 = prec + sens > 0 ? 2 * prec * sens / (prec + sens) : 0.0;
    out->thresholds[r] = g[i].score, out->sensitivity[r] = sens, out->specificity[r] = spec;
    out->precision[r] = prec, out->f1[r] = f1;
  }
  datamunge_free(g);
  return DATAMUNGE_OK;
}

void datamunge_stats_GainsCurve_free(datamunge_stats_GainsCurve* c) {
  if (!c) return;
  datamunge_free(c->share_targeted);
  c->share_targeted = c->share_captured = c->lift = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_gains_curve(const int* truth, size_t n, const double* scores, size_t n_scores,
                                            datamunge_stats_GainsCurve* out) {
  score_group* g = NULL;
  size_t ng = 0, i;
  double P, nn, taken = 0, caught = 0, *block;
  DATAMUNGE_TRY(require_binary(truth, n, n_scores, scores, "gains_curve", false));
  P = count_ones(truth, n), nn = (double)n;
  DATAMUNGE_TRY(groups_desc(truth, scores, n, &g, &ng));
  block = (double*)datamunge_alloc(3 * (ng + 1) * sizeof *block);
  if (!block) {
    datamunge_free(g);
    return no_memory();
  }
  out->share_targeted = block, out->share_captured = block + ng + 1, out->lift = block + 2 * (ng + 1);
  out->size = ng + 1;
  out->share_targeted[0] = 0.0, out->share_captured[0] = 0.0, out->lift[0] = NAN;
  for (i = 0; i < ng; ++i) {
    taken += (double)(g[i].pos + g[i].neg), caught += (double)g[i].pos;
    out->share_targeted[i + 1] = taken / nn, out->share_captured[i + 1] = caught / P;
    out->lift[i + 1] = (caught / P) / (taken / nn);
  }
  datamunge_free(g);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_ks_separation(const int* truth, size_t n, const double* scores, size_t n_scores,
                                              datamunge_stats_KsSeparation* out) {
  score_group* g = NULL;
  size_t ng = 0, i;
  double P, N, f1 = 0, f0 = 0;
  datamunge_stats_KsSeparation k = {0, 0};
  DATAMUNGE_TRY(require_binary(truth, n, n_scores, scores, "ks_separation", true));
  DATAMUNGE_TRY(groups_desc(truth, scores, n, &g, &ng));
  P = count_ones(truth, n), N = (double)n - P;
  for (i = ng; i-- > 0;) { /* increasing scores */
    f1 += (double)g[i].pos / P, f0 += (double)g[i].neg / N;
    if (fabs(f0 - f1) > k.statistic + 1e-15) k.statistic = fabs(f0 - f1), k.at_score = g[i].score;
  }
  datamunge_free(g);
  *out = k;
  return DATAMUNGE_OK;
}

void datamunge_stats_DecisionCurve_free(datamunge_stats_DecisionCurve* c) {
  if (!c) return;
  datamunge_free(c->thresholds);
  c->thresholds = c->net_benefit = c->treat_all = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_decision_curve(const int* truth, size_t n, const double* probability,
                                               size_t n_probability, const double* thresholds, size_t n_thresholds,
                                               datamunge_stats_DecisionCurve* out) {
  double defaults[99], nn, prev, *block;
  size_t i, k;
  DATAMUNGE_TRY(require_binary(truth, n, n_probability, probability, "decision_curve", false));
  if (n_thresholds == 0) {
    for (k = 1; k < 100; ++k) defaults[k - 1] = (double)(int)k / 100.0;
    thresholds = defaults, n_thresholds = 99;
  }
  nn = (double)n;
  prev = count_ones(truth, n) / nn;
  if (n_thresholds > SIZE_MAX / 3 / sizeof(double)) return no_memory();
  block = (double*)datamunge_alloc(3 * n_thresholds * sizeof *block);
  if (!block) return no_memory();
  for (k = 0; k < n_thresholds; ++k) {
    const double pt = thresholds[k];
    double tp = 0, fp = 0, w;
    if (!(pt >= 0 && pt < 1)) {
      datamunge_free(block);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "decision_curve: thresholds must lie in [0, 1)");
    }
    for (i = 0; i < n; ++i)
      if (probability[i] >= pt) {
        if (truth[i])
          tp += 1;
        else
          fp += 1;
      }
    w = pt / (1 - pt);
    block[k] = pt;
    block[n_thresholds + k] = tp / nn - fp / nn * w;
    block[2 * n_thresholds + k] = prev - (1 - prev) * w;
  }
  out->thresholds = block, out->net_benefit = block + n_thresholds, out->treat_all = block + 2 * n_thresholds;
  out->size = n_thresholds;
  return DATAMUNGE_OK;
}

void datamunge_stats_CostCurve_free(datamunge_stats_CostCurve* c) {
  if (!c) return;
  datamunge_free(c->pc);
  c->pc = c->envelope = NULL;
  c->size = 0;
}

datamunge_status datamunge_stats_cost_curve(const double* fpr, size_t n_fpr, const double* tpr, size_t n_tpr,
                                           size_t grid, datamunge_stats_CostCurve* out) {
  const size_t n = n_fpr < n_tpr ? n_fpr : n_tpr;
  double* block, area = 0;
  size_t g, k;
  grid = grid < 2 ? 2 : grid;
  if (grid > SIZE_MAX / 2 / sizeof(double)) return no_memory();
  block = (double*)datamunge_alloc(2 * grid * sizeof *block);
  if (!block) return no_memory();
  out->pc = block, out->envelope = block + grid, out->size = grid;
  for (g = 0; g < grid; ++g) {
    const double pc = (double)g / (double)(grid - 1);
    double e = INFINITY;
    for (k = 0; k < n; ++k) {
      const double v = (1 - tpr[k]) * pc + fpr[k] * (1 - pc);
      e = v < e ? v : e;
    }
    out->pc[g] = pc, out->envelope[g] = e;
    if (g) area += (out->envelope[g] + out->envelope[g - 1]) / 2 * (out->pc[g] - out->pc[g - 1]);
  }
  out->area = area;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ plots */

datamunge_status datamunge_stats_plot_confusion_matrix(datamunge_plot_PlotBuilder* p, const datamunge_text* truth,
                                                      size_t n_truth, const datamunge_text* predicted,
                                                      size_t n_predicted, bool normalize,
                                                      const datamunge_text* labels, size_t n_labels) {
  datamunge_text* lab = NULL;
  size_t *counts = NULL, k = 0, i, j, *row_sizes = NULL;
  double *values = NULL, *rates = NULL, total_correct = 0, total = 0;
  datamunge_cvec_f64* rows = NULL;
  datamunge_plot_RGB* viridis = NULL;
  text_list cells;
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  char title[128], rate[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  memset(&cells, 0, sizeof cells);
  CHECK(datamunge_stats_confusion_matrix(truth, n_truth, predicted, n_predicted, labels, n_labels, &k, &lab, &counts));
  ALLOC(values, k * k);
  ALLOC(rates, k * k);
  ALLOC(rows, k);
  ALLOC(row_sizes, k);
  for (i = 0; i < k; ++i) { /* row_rates() and accuracy() */
    double t = 0.0;
    for (j = 0; j < k; ++j) t = t + (double)counts[i * k + j];
    for (j = 0; j < k; ++j) rates[i * k + j] = t > 0 ? (double)counts[i * k + j] / t : 0.0;
    for (j = 0; j < k; ++j) total += (double)counts[i * k + j], total_correct += (double)(i == j ? counts[i * k + j] : 0);
  }
  for (i = 0; i < k; ++i) {
    for (j = 0; j < k; ++j) {
      values[i * k + j] = normalize ? rates[i * k + j] : (double)counts[i * k + j];
      if (normalize) {
        datamunge_plot_format_value(rates[i * k + j], 2, rate, sizeof rate);
        CHECK(text_list_addf(&cells, "%s (%zu)", rate, counts[i * k + j]));
      } else {
        CHECK(text_list_addf(&cells, "%zu", counts[i * k + j]));
      }
    }
    rows[i] = datamunge_cvec_f64_of(values + i * k, k);
    row_sizes[i] = k;
  }
  CHECK(text_list_views(&cells));
  o.row_labels = lab, o.n_row_labels = k, o.col_labels = lab, o.n_col_labels = k;
  o.cell_text = cells.views, o.cell_text_row_sizes = row_sizes, o.cell_text_rows = k;
  o.color_bar_label = datamunge_text_of(normalize ? "rate" : "count");
  o.has_scale = true;
  ALLOC(viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE);
  CHECK(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, viridis));
  if (normalize) {
    CHECK(datamunge_plot_ColorScale_sequential(0.0, 1.0, viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &o.scale));
  } else {
    double m = 0, range[2], lo, hi;
    for (i = 0; i < k; ++i) {
      double best = values[i * k];
      for (j = 1; j < k; ++j)
        if (best < values[i * k + j]) best = values[i * k + j];
      m = m < best ? best : m;
    }
    range[0] = 0.0, range[1] = m > 0 ? m : 1.0;
    datamunge_plot_ColorScale_fit_range(range, 2, &lo, &hi);
    CHECK(datamunge_plot_ColorScale_sequential(lo, hi, viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &o.scale));
  }
  CHECK(datamunge_plot_heatmap(p, rows, k, &o));
  datamunge_text_snprintf(title, sizeof title, "Confusion matrix (accuracy %.1f%%)",
                          100 * (total > 0 ? total_correct / total : 0.0));
  CHECK(title3(p, title, "predicted", "true"));
done:
  datamunge_free(lab);
  datamunge_free(counts);
  datamunge_free(values);
  datamunge_free(rates);
  datamunge_free(rows);
  datamunge_free(row_sizes);
  datamunge_free(viridis);
  text_list_free(&cells);
  return st;
}

/* Legend rows built while plotting. */
typedef struct legend_rows {
  text_list text;
  datamunge_plot_RGB* colors;
  size_t cap;
} legend_rows;

static datamunge_status legend_color(legend_rows* l, datamunge_plot_RGB c) {
  if (l->text.n > l->cap) {
    const size_t nc = l->cap ? 2 * l->cap : 8;
    datamunge_plot_RGB* g = (datamunge_plot_RGB*)datamunge_realloc(l->colors, (nc < l->text.n ? l->text.n : nc) * sizeof *g);
    if (!g) return no_memory();
    l->colors = g, l->cap = nc < l->text.n ? l->text.n : nc;
  }
  l->colors[l->text.n - 1] = c;
  return DATAMUNGE_OK;
}

static datamunge_status legend_draw(datamunge_plot_PlotBuilder* p, legend_rows* l) {
  DATAMUNGE_TRY(text_list_views(&l->text));
  return datamunge_plot_legend(p, l->text.views, l->text.n, l->colors, l->text.n);
}

static void legend_free(legend_rows* l) {
  text_list_free(&l->text);
  datamunge_free(l->colors);
}

/* "<name><suffix>" where name is names[m] or m + 1. */
#define NAME_ARGS(names, n_names, m) (int)((m) < (n_names) ? (names)[m].size : 0), \
    ((m) < (n_names) && (names)[m].data ? (names)[m].data : "")

static datamunge_status legend_addf(legend_rows* l, datamunge_plot_RGB c, const char* format, ...)
    DATAMUNGE_PRINTF_LIKE(3, 4);

static datamunge_status legend_addf(legend_rows* l, datamunge_plot_RGB c, const char* format, ...) {
  va_list args;
  const size_t start = l->text.bytes.size;
  text_list* t = &l->text;
  if (t->n == t->cap) {
    const size_t nc = t->cap ? 2 * t->cap : 8;
    size_t* g = (size_t*)datamunge_realloc(t->offsets, 2 * nc * sizeof *g);
    if (!g) return no_memory();
    t->offsets = g, t->cap = nc;
  }
  va_start(args, format);
  datamunge_text_vappendf(&t->bytes, format, args);
  va_end(args);
  if (t->bytes.failed) return no_memory();
  t->offsets[2 * t->n] = start, t->offsets[2 * t->n + 1] = t->bytes.size - start;
  ++t->n;
  return legend_color(l, c);
}

/* Appends the model name (names[m] or m + 1) to the legend text being built. */
static void append_name(text_list* t, const datamunge_text* names, size_t n_names, size_t m) {
  if (m < n_names)
    datamunge_text_appendf(&t->bytes, "%.*s", TXT(names[m]));
  else
    datamunge_text_appendf(&t->bytes, "%zu", m + 1);
}

/* Legend row "<model name>" + formatted suffix. */
static datamunge_status legend_named(legend_rows* l, datamunge_plot_RGB c, const datamunge_text* names, size_t n_names,
                                     size_t m, const char* format, ...) DATAMUNGE_PRINTF_LIKE(6, 7);

static datamunge_status legend_named(legend_rows* l, datamunge_plot_RGB c, const datamunge_text* names, size_t n_names,
                                     size_t m, const char* format, ...) {
  va_list args;
  text_list* t = &l->text;
  const size_t start = t->bytes.size;
  if (t->n == t->cap) {
    const size_t nc = t->cap ? 2 * t->cap : 8;
    size_t* g = (size_t*)datamunge_realloc(t->offsets, 2 * nc * sizeof *g);
    if (!g) return no_memory();
    t->offsets = g, t->cap = nc;
  }
  append_name(t, names, n_names, m);
  va_start(args, format);
  datamunge_text_vappendf(&t->bytes, format, args);
  va_end(args);
  if (t->bytes.failed) return no_memory();
  t->offsets[2 * t->n] = start, t->offsets[2 * t->n + 1] = t->bytes.size - start;
  ++t->n;
  return legend_color(l, c);
}

datamunge_status datamunge_stats_plot_roc(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                         const double* const* scores, const size_t* lengths, size_t models,
                                         const datamunge_text* names, size_t n_names,
                                         const datamunge_stats_RocPlotOptions* o) {
  const datamunge_plot_RGB grey = rgb(156, 163, 175, 1.0);
  legend_rows legend;
  double z = 0, P, *areas = NULL, *cov = NULL, *poly = NULL;
  datamunge_stats_RocCurve r = {NULL, NULL, NULL, 0, 0};
  size_t m, k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  CHECK(require_names(n_names, models, "plot_roc"));
  CHECK(unit_plot(p, "ROC curve", "False positive rate", "True positive rate"));
  CHECK(datamunge_plot_abline(p, 0.0, 1.0, grey, 1.0));
  CHECK(normal_quantile(0.5 + o->conf_level / 2, &z));
  if (o->auc_ci) CHECK(datamunge_stats_delong_auc_covariance(truth, n, scores, lengths, models, &areas, &cov));
  P = count_ones(truth, n);
  for (m = 0; m < models; ++m) {
    datamunge_plot_RGB c;
    size_t mark;
    CHECK(datamunge_stats_roc_curve(truth, n, scores[m], lengths[m], &r));
    c = datamunge_plot_class_color(m);
    if (m == 0 && o->band) {
      double *px, *py;
      ALLOC(poly, 4 * r.size);
      px = poly, py = poly + 2 * r.size;
      for (k = 0; k < r.size; ++k) {
        double lo, hi;
        wilson(r.tpr[k] * P, P, z, &lo, &hi);
        px[k] = r.fpr[k], py[k] = hi;
        px[2 * r.size - 1 - k] = r.fpr[k], py[2 * r.size - 1 - k] = lo;
      }
      CHECK(datamunge_plot_polygon(p, px, 2 * r.size, py, 2 * r.size, with_alpha(c, 0.15), true));
    }
    CHECK(lines(p, r.fpr, r.size, r.tpr, r.size, c, 2.0));
    mark = datamunge_stats_youden_index(r.fpr, r.size, r.tpr, r.size);
    if (o->has_operating_threshold) {
      mark = 0;
      for (k = 0; k < r.size; ++k)
        if (r.thresholds[k] >= o->operating_threshold) mark = k;
    }
    if (o->mark_youden || o->has_operating_threshold)
      CHECK(datamunge_plot_points(p, &r.fpr[mark], 1, &r.tpr[mark], 1, empty_text(), c, 5.0));
    if (o->auc_ci) {
      const double v = cov[m * models + m], se = sqrt(0.0 < v ? v : 0.0), a = r.auc - z * se, b = r.auc + z * se;
      CHECK(legend_named(&legend, c, names, n_names, m, ": AUC %.3f (%.3f\xe2\x80\x93%.3f)", r.auc, 0.0 < a ? a : 0.0,
                         b < 1.0 ? b : 1.0));
    } else {
      CHECK(legend_named(&legend, c, names, n_names, m, ": AUC %.3f", r.auc));
    }
    datamunge_stats_RocCurve_free(&r);
  }
  CHECK(legend_draw(p, &legend));
done:
  datamunge_stats_RocCurve_free(&r);
  datamunge_free(areas);
  datamunge_free(cov);
  datamunge_free(poly);
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_multiclass_roc(datamunge_plot_PlotBuilder* p, const datamunge_text* classes,
                                                    size_t n_classes, const datamunge_stats_RocCurveView* per_class,
                                                    size_t n_curves, const datamunge_stats_RocCurveView* micro,
                                                    const double* macro_fpr, size_t n_macro_fpr,
                                                    const double* macro_tpr, size_t n_macro_tpr, double macro_auc) {
  const datamunge_plot_RGB grey = rgb(156, 163, 175, 1.0), mid = rgb(107, 114, 128, 1.0), ink = rgb(17, 24, 39, 1.0);
  legend_rows legend;
  size_t k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  if (n_classes < n_curves)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_multiclass_roc: one class name per curve");
  CHECK(unit_plot(p, "One-vs-rest ROC curves", "False positive rate", "True positive rate"));
  CHECK(datamunge_plot_abline(p, 0.0, 1.0, grey, 1.0));
  for (k = 0; k < n_curves; ++k) {
    CHECK(lines(p, per_class[k].fpr, per_class[k].n_fpr, per_class[k].tpr, per_class[k].n_tpr,
                datamunge_plot_class_color(k), 1.6));
    CHECK(legend_addf(&legend, datamunge_plot_class_color(k), "%.*s: AUC %.3f", TXT(classes[k]), per_class[k].auc));
  }
  CHECK(lines(p, micro->fpr, micro->n_fpr, micro->tpr, micro->n_tpr, mid, 2.6));
  CHECK(lines(p, macro_fpr, n_macro_fpr, macro_tpr, n_macro_tpr, ink, 2.6));
  CHECK(legend_addf(&legend, mid, "micro average: AUC %.3f", micro->auc));
  CHECK(legend_addf(&legend, ink, "macro average: AUC %.3f", macro_auc));
  CHECK(legend_draw(p, &legend));
done:
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_precision_recall(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                      const double* const* scores, const size_t* lengths,
                                                      size_t models, const datamunge_text* names, size_t n_names) {
  legend_rows legend;
  datamunge_stats_PrCurve r = {NULL, NULL, NULL, 0, 0, 0};
  double prevalence = 0, *s = NULL;
  size_t m, k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  CHECK(require_names(n_names, models, "plot_precision_recall"));
  CHECK(unit_plot(p, "Precision\xe2\x80\x93recall curve", "Recall", "Precision"));
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    size_t ns;
    CHECK(datamunge_stats_pr_curve(truth, n, scores[m], lengths[m], &r));
    prevalence = r.prevalence;
    /* Step curve: precision holds from each recall level to the next. */
    ns = 2 * (r.size - 1);
    datamunge_free(s);
    s = NULL;
    ALLOC(s, 2 * ns);
    for (k = 1; k < r.size; ++k) {
      s[2 * (k - 1)] = r.recall[k - 1], s[ns + 2 * (k - 1)] = r.precision[k];
      s[2 * (k - 1) + 1] = r.recall[k], s[ns + 2 * (k - 1) + 1] = r.precision[k];
    }
    CHECK(lines(p, s, ns, s + ns, ns, c, 2.0));
    CHECK(legend_named(&legend, c, names, n_names, m, ": AP %.3f", r.average_precision));
    datamunge_stats_PrCurve_free(&r);
  }
  CHECK(datamunge_plot_abline(p, prevalence, 0.0, rgb(156, 163, 175, 1.0), 1.0));
  CHECK(legend_draw(p, &legend));
  CHECK(y_limits(p, 0, 1.02));
done:
  datamunge_stats_PrCurve_free(&r);
  datamunge_free(s);
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_calibration(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                 const double* const* probabilities, const size_t* lengths,
                                                 size_t models, const datamunge_text* names, size_t n_names,
                                                 size_t bins) {
  static const double diag[2] = {0, 1}, ticks[6] = {0, 0.2, 0.4, 0.6, 0.8, 1.0};
  const double strip = 0.22;
  legend_rows legend;
  datamunge_stats_CalibrationCurve c = {NULL, NULL, NULL, NULL, NULL, 0, 0, 0};
  datamunge_text tick_labels[6];
  size_t m, b, i;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  CHECK(require_names(n_names, models, "plot_calibration"));
  CHECK(title3(p, "Reliability diagram", "Mean predicted probability", "Observed frequency"));
  CHECK(lines(p, diag, 2, diag, 2, rgb(156, 163, 175, 1.0), 1.0));
  /* Histogram strip of predictions below y = 0, one band per model. */
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB col = datamunge_plot_class_color(m);
    double h[20], hmax, base, band;
    CHECK(datamunge_stats_calibration_curve(truth, n, probabilities[m], lengths[m], bins, &c));
    CHECK(datamunge_plot_error_bars(p, c.mean_predicted, c.size, c.lower, c.size, c.upper, c.size, 0.012, col, 1.0));
    CHECK(lines(p, c.mean_predicted, c.size, c.observed, c.size, col, 2.0));
    CHECK(datamunge_plot_points(p, c.mean_predicted, c.size, c.observed, c.size, empty_text(), col, 4.0));
    CHECK(legend_named(&legend, col, names, n_names, m, ": ECE %.3f", c.ece));
    for (b = 0; b < 20; ++b) h[b] = 0.0;
    for (i = 0; i < lengths[m]; ++i) {
      const size_t k = (size_t)(probabilities[m][i] * 20);
      h[k < 19 ? k : 19] += 1;
    }
    hmax = h[0];
    for (b = 1; b < 20; ++b)
      if (hmax < h[b]) hmax = h[b];
    base = -0.05 - strip * (double)(m + 1) / (double)models;
    band = strip / (double)models * 0.9;
    for (b = 0; b < 20; ++b) {
      double px[4], py[4], top;
      if (h[b] <= 0) continue;
      top = base + band * h[b] / hmax;
      px[0] = (double)b / 20.0, px[1] = (double)(b + 1) / 20.0, px[2] = (double)(b + 1) / 20.0, px[3] = (double)b / 20.0;
      py[0] = base, py[1] = base, py[2] = top, py[3] = top;
      CHECK(datamunge_plot_polygon(p, px, 4, py, 4, with_alpha(col, 0.6), true));
    }
    datamunge_stats_CalibrationCurve_free(&c);
  }
  CHECK(legend_draw(p, &legend));
  CHECK(x_limits(p, 0, 1));
  CHECK(y_limits(p, -0.05 - strip - 0.01, 1.0));
  tick_labels[0] = datamunge_text_of("0"), tick_labels[1] = datamunge_text_of("0.2");
  tick_labels[2] = datamunge_text_of("0.4"), tick_labels[3] = datamunge_text_of("0.6");
  tick_labels[4] = datamunge_text_of("0.8"), tick_labels[5] = datamunge_text_of("1");
  CHECK(datamunge_plot_y_ticks(p, ticks, 6, tick_labels, 6));
done:
  datamunge_stats_CalibrationCurve_free(&c);
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_thresholds(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                const double* scores, size_t n_scores) {
  datamunge_stats_ThresholdCurve t = {NULL, NULL, NULL, NULL, NULL, 0};
  size_t best = 0, k;
  datamunge_status st = DATAMUNGE_OK;
  CHECK(datamunge_stats_threshold_curve(truth, n, scores, n_scores, &t));
  CHECK(title3(p, "Metrics by decision threshold", "Threshold", "Value"));
  CHECK(y_limits(p, 0, 1.02));
  CHECK(datamunge_plot_steps(p, t.thresholds, t.size, t.sensitivity, t.size, datamunge_text_of("sensitivity"),
                             datamunge_plot_class_color(0), 2.0));
  CHECK(datamunge_plot_steps(p, t.thresholds, t.size, t.specificity, t.size, datamunge_text_of("specificity"),
                             datamunge_plot_class_color(1), 2.0));
  CHECK(datamunge_plot_steps(p, t.thresholds, t.size, t.precision, t.size, datamunge_text_of("precision"),
                             datamunge_plot_class_color(2), 2.0));
  CHECK(datamunge_plot_steps(p, t.thresholds, t.size, t.f1, t.size, datamunge_text_of("F1"),
                             datamunge_plot_class_color(4), 2.5));
  for (k = 1; k < t.size; ++k)
    if (t.f1[best] < t.f1[k]) best = k;
  CHECK(datamunge_plot_abline_v(p, t.thresholds[best], rgb(107, 114, 128, 1.0), 1.0));
done:
  datamunge_stats_ThresholdCurve_free(&t);
  return st;
}

datamunge_status datamunge_stats_plot_gains_lift(datamunge_plot_PlotBuilder* gains, datamunge_plot_PlotBuilder* lift,
                                                const int* truth, size_t n, const double* const* scores,
                                                const size_t* lengths, size_t models, const datamunge_text* names,
                                                size_t n_names) {
  static const double diag[2] = {0, 1}, perfect_y[3] = {0, 1, 1};
  datamunge_stats_GainsCurve g = {NULL, NULL, NULL, 0};
  text_list name;
  double perfect_x[3], prev;
  size_t m;
  datamunge_status st = DATAMUNGE_OK;
  memset(&name, 0, sizeof name);
  CHECK(require_names(n_names, models, "plot_gains_lift"));
  CHECK(unit_plot(gains, "Cumulative gains", "Share targeted", "Share of positives captured"));
  CHECK(title3(lift, "Lift", "Share targeted", "Lift"));
  CHECK(datamunge_plot_line(gains, diag, 2, diag, 2, datamunge_text_of("random"), rgb(156, 163, 175, 1.0), 1.0));
  prev = count_ones(truth, n) / (double)n;
  perfect_x[0] = 0, perfect_x[1] = prev, perfect_x[2] = 1;
  CHECK(datamunge_plot_line(gains, perfect_x, 3, perfect_y, 3, datamunge_text_of("perfect"), rgb(107, 114, 128, 1.0),
                            1.0));
  CHECK(datamunge_plot_abline(lift, 1.0, 0.0, rgb(156, 163, 175, 1.0), 1.0));
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    datamunge_text label;
    CHECK(datamunge_stats_gains_curve(truth, n, scores[m], lengths[m], &g));
    text_list_free(&name);
    memset(&name, 0, sizeof name);
    CHECK(m < n_names ? text_list_addf(&name, "%.*s", TXT(names[m])) : text_list_addf(&name, "%zu", m + 1));
    label.data = name.bytes.data, label.size = name.bytes.size;
    CHECK(datamunge_plot_line(gains, g.share_targeted, g.size, g.share_captured, g.size, label, c, 2.0));
    CHECK(datamunge_plot_line(lift, g.share_targeted + 1, g.size - 1, g.lift + 1, g.size - 1, label, c, 2.0));
    datamunge_stats_GainsCurve_free(&g);
  }
  CHECK(x_limits(lift, 0, 1));
done:
  datamunge_stats_GainsCurve_free(&g);
  text_list_free(&name);
  return st;
}

/* libstdc++ std::clamp(p, lo, hi) = min(max(p, lo), hi), then the normal quantile. */
static datamunge_status probit(double p, double* out) {
  const double lo = 0.001, hi = 0.999, t = p < lo ? lo : p;
  return normal_quantile(hi < t ? hi : t, out);
}

datamunge_status datamunge_stats_plot_det(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                         const double* const* scores, const size_t* lengths, size_t models,
                                         const datamunge_text* names, size_t n_names) {
  static const double tick_p[9] = {0.001, 0.01, 0.05, 0.2, 0.5, 0.8, 0.95, 0.99, 0.999};
  legend_rows legend;
  text_list tick_text;
  datamunge_stats_RocCurve r = {NULL, NULL, NULL, 0, 0};
  double vmin = 0, vmax = 0, *xy = NULL, ticks[9], ends[2];
  size_t m, k, nt = 0;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  memset(&tick_text, 0, sizeof tick_text);
  CHECK(require_names(n_names, models, "plot_det"));
  CHECK(title3(p, "Detection error trade-off", "False alarm rate", "Miss rate"));
  CHECK(probit(0.5, &vmin));
  CHECK(probit(0.5, &vmax));
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    CHECK(datamunge_stats_roc_curve(truth, n, scores[m], lengths[m], &r));
    datamunge_free(xy);
    xy = NULL;
    ALLOC(xy, 2 * r.size);
    for (k = 0; k < r.size; ++k) {
      double x, y;
      CHECK(probit(r.fpr[k], &x));
      CHECK(probit(1 - r.tpr[k], &y));
      xy[k] = x, xy[r.size + k] = y;
      if (x < vmin) vmin = x; /* std::min({vmin, x, y}): first smallest */
      if (y < vmin) vmin = y;
      if (vmax < x) vmax = x; /* std::max({vmax, x, y}): first largest */
      if (vmax < y) vmax = y;
    }
    CHECK(lines(p, xy, r.size, xy + r.size, r.size, c, 2.0));
    CHECK(legend_named(&legend, c, names, n_names, m, "%s", ""));
    datamunge_stats_RocCurve_free(&r);
  }
  ends[0] = vmin, ends[1] = vmax;
  CHECK(lines(p, ends, 2, ends, 2, rgb(209, 213, 219, 1.0), 1.0)); /* equal error line */
  for (k = 0; k < 9; ++k) {
    char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    double q;
    CHECK(probit(tick_p[k], &q));
    if (q < vmin - 1e-9 || q > vmax + 1e-9) continue;
    ticks[nt++] = q;
    datamunge_plot_format_value(100 * tick_p[k], 1, v, sizeof v);
    CHECK(text_list_addf(&tick_text, "%s%%", v));
  }
  CHECK(text_list_views(&tick_text));
  CHECK(datamunge_plot_x_ticks(p, ticks, nt, tick_text.views, tick_text.n));
  CHECK(datamunge_plot_y_ticks(p, ticks, nt, tick_text.views, tick_text.n));
  CHECK(x_limits(p, vmin, vmax));
  CHECK(y_limits(p, vmin, vmax));
  CHECK(legend_draw(p, &legend));
done:
  datamunge_stats_RocCurve_free(&r);
  datamunge_free(xy);
  legend_free(&legend);
  text_list_free(&tick_text);
  return st;
}

datamunge_status datamunge_stats_plot_ks(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                        const double* scores, size_t n_scores) {
  datamunge_stats_KsSeparation k;
  double *s = NULL, *s0, *s1, y0, y1;
  size_t n0 = 0, n1 = 0, c0 = 0, c1 = 0, i;
  char title[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 32], d[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  CHECK(datamunge_stats_ks_separation(truth, n, scores, n_scores, &k));
  ALLOC(s, n);
  for (i = 0; i < n; ++i) n1 += truth[i] != 0;
  s0 = s, s1 = s + (n - n1);
  for (i = 0; i < n; ++i) {
    if (truth[i])
      s1[c1++] = scores[i];
    else
      s0[c0++] = scores[i];
  }
  n0 = n - n1;
  datamunge_plot_format_value(k.statistic, 3, d, sizeof d);
  datamunge_text_snprintf(title, sizeof title, "KS separation: D = %s", d);
  CHECK(title3(p, title, "Score", "Cumulative share"));
  CHECK(datamunge_plot_ecdf(p, s0, n0, datamunge_text_of("negatives"), datamunge_plot_class_color(0), 2.0));
  CHECK(datamunge_plot_ecdf(p, s1, n1, datamunge_text_of("positives"), datamunge_plot_class_color(1), 2.0));
  {
    size_t a = 0, b = 0;
    for (i = 0; i < n1; ++i) a += s1[i] <= k.at_score;
    for (i = 0; i < n0; ++i) b += s0[i] <= k.at_score;
    y1 = (double)a / (double)n1, y0 = (double)b / (double)n0;
    CHECK(datamunge_plot_segments(p, &k.at_score, 1, &y1, 1, &k.at_score, 1, &y0, 1, rgb(17, 24, 39, 1.0), 2.5));
  }
done:
  datamunge_free(s);
  return st;
}

datamunge_status datamunge_stats_plot_score_histograms(datamunge_plot_PlotBuilder* p, const size_t* truth, size_t n,
                                                      const double* scores, size_t n_scores,
                                                      const datamunge_text* classes, size_t n_classes, size_t bins) {
  double lo, hi, width, *h = NULL;
  datamunge_plot_RGB* colors = NULL;
  size_t i, c, b;
  datamunge_status st = DATAMUNGE_OK;
  if (n != n_scores || n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_score_histograms: sizes differ");
  for (i = 0; i < n; ++i)
    if (truth[i] >= n_classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_score_histograms: class index out of range");
  bins = bins < 1 ? 1 : bins;
  lo = hi = scores[0]; /* first minimum, last maximum */
  for (i = 1; i < n; ++i) {
    if (scores[i] < lo) lo = scores[i];
    if (!(scores[i] < hi)) hi = scores[i];
  }
  width = hi > lo ? (hi - lo) / (double)bins : 1.0;
  CHECK(title3(p, "Predicted scores by true class", "Score", "Share of class"));
  ALLOC(h, bins);
  ALLOC(colors, n_classes);
  for (c = 0; c < n_classes; ++c) {
    const datamunge_plot_RGB col = datamunge_plot_class_color(c);
    double cnt = 0;
    for (b = 0; b < bins; ++b) h[b] = 0.0;
    for (i = 0; i < n; ++i)
      if (truth[i] == c) {
        const size_t k = (size_t)((scores[i] - lo) / width);
        h[k < bins - 1 ? k : bins - 1] += 1, cnt += 1;
      }
    for (b = 0; b < bins; ++b) {
      double px[4], py[4], l, top;
      if (h[b] <= 0) continue;
      l = lo + width * (double)b, top = h[b] / cnt;
      px[0] = l, px[1] = l + width, px[2] = l + width, px[3] = l;
      py[0] = 0, py[1] = 0, py[2] = top, py[3] = top;
      CHECK(datamunge_plot_polygon(p, px, 4, py, 4, with_alpha(col, 0.45), true));
    }
    colors[c] = col;
  }
  CHECK(datamunge_plot_legend(p, classes, n_classes, colors, n_classes));
done:
  datamunge_free(h);
  datamunge_free(colors);
  return st;
}

datamunge_status datamunge_stats_plot_decision_curve(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                    const double* const* probabilities, const size_t* lengths,
                                                    size_t models, const datamunge_text* names, size_t n_names) {
  const datamunge_plot_RGB mid = rgb(107, 114, 128, 1.0), ink = rgb(17, 24, 39, 1.0);
  legend_rows legend;
  datamunge_stats_DecisionCurve first = {NULL, NULL, NULL, 0}, d = {NULL, NULL, NULL, 0};
  double prev, floor_, top;
  size_t m, k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  CHECK(require_names(n_names, models, "plot_decision_curve"));
  CHECK(title3(p, "Decision curve", "Threshold probability", "Net benefit"));
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    CHECK(datamunge_stats_decision_curve(truth, n, probabilities[m], lengths[m], NULL, 0, &d));
    CHECK(lines(p, d.thresholds, d.size, d.net_benefit, d.size, c, 2.0));
    CHECK(legend_named(&legend, c, names, n_names, m, "%s", ""));
    if (m == 0)
      first = d;
    else
      datamunge_stats_DecisionCurve_free(&d);
    memset(&d, 0, sizeof d);
  }
  prev = count_ones(truth, n) / (double)n;
  floor_ = -0.05 * (prev < 0.1 ? 0.1 : prev);
  /* Treat-all falls steeply past the prevalence; draw it only while it stays on the axes. */
  for (k = 0; k < first.size && first.treat_all[k] >= floor_; ++k) {
  }
  if (k >= 2) CHECK(lines(p, first.thresholds, k, first.treat_all, k, mid, 1.2));
  CHECK(datamunge_plot_abline(p, 0.0, 0.0, ink, 1.0));
  CHECK(legend_addf(&legend, mid, "treat all"));
  CHECK(legend_addf(&legend, ink, "treat none"));
  CHECK(legend_draw(p, &legend));
  CHECK(x_limits(p, 0, 1));
  top = (prev < 0.05 ? 0.05 : prev) * 1.1;
  CHECK(y_limits(p, floor_, top));
done:
  datamunge_stats_DecisionCurve_free(&first);
  datamunge_stats_DecisionCurve_free(&d);
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_cost_curve(datamunge_plot_PlotBuilder* p, const int* truth, size_t n,
                                                const double* const* scores, const size_t* lengths, size_t models,
                                                const datamunge_text* names, size_t n_names) {
  const double cost_top = 0.6;
  const datamunge_plot_RGB grey = rgb(156, 163, 175, 1.0);
  legend_rows legend;
  datamunge_stats_RocCurve r = {NULL, NULL, NULL, 0, 0};
  datamunge_stats_CostCurve cc = {NULL, NULL, 0, 0};
  double *seg = NULL, ax[2], ay[2];
  size_t m, k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&legend, 0, sizeof legend);
  CHECK(require_names(n_names, models, "plot_cost_curve"));
  CHECK(unit_plot(p, "Cost curve", "Probability cost PC(+)", "Normalized expected cost"));
  ax[0] = 0, ax[1] = cost_top, ay[0] = 0, ay[1] = cost_top;
  CHECK(lines(p, ax, 2, ay, 2, grey, 1.0));
  ax[0] = 1 - cost_top, ax[1] = 1, ay[0] = cost_top, ay[1] = 0;
  CHECK(lines(p, ax, 2, ay, 2, grey, 1.0));
  for (m = 0; m < models; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    size_t stride, ns = 0;
    double *x0, *y0, *x1, *y1;
    CHECK(datamunge_stats_roc_curve(truth, n, scores[m], lengths[m], &r));
    /* One line per ROC point (at most 80, evenly spaced), clipped to the drawn cost range. */
    stride = r.size / 80 < 1 ? 1 : r.size / 80;
    datamunge_free(seg);
    seg = NULL;
    ALLOC(seg, 4 * r.size);
    x0 = seg, y0 = seg + r.size, x1 = seg + 2 * r.size, y1 = seg + 3 * r.size;
    for (k = 0; k < r.size; k += stride) {
      const double a = r.fpr[k], b = 1 - r.tpr[k]; /* y(pc) = a + (b - a) pc */
      double lo = 0, hi = 1;
      if (b != a) {
        const double t = (cost_top - a) / (b - a);
        if (b > a)
          hi = t < hi ? t : hi;
        else
          lo = lo < t ? t : lo;
      } else if (a > cost_top)
        continue;
      if (hi <= lo) continue;
      x0[ns] = lo, y0[ns] = a + (b - a) * lo, x1[ns] = hi, y1[ns] = a + (b - a) * hi, ++ns;
    }
    CHECK(datamunge_plot_segments(p, x0, ns, y0, ns, x1, ns, y1, ns, with_alpha(c, 0.25), 0.8));
    CHECK(datamunge_stats_cost_curve(r.fpr, r.size, r.tpr, r.size, 201, &cc));
    CHECK(lines(p, cc.pc, cc.size, cc.envelope, cc.size, c, 2.2));
    CHECK(legend_named(&legend, c, names, n_names, m, ": area %.3f", cc.area));
    datamunge_stats_CostCurve_free(&cc);
    datamunge_stats_RocCurve_free(&r);
  }
  CHECK(legend_draw(p, &legend));
  CHECK(y_limits(p, 0, cost_top));
done:
  datamunge_stats_RocCurve_free(&r);
  datamunge_stats_CostCurve_free(&cc);
  datamunge_free(seg);
  legend_free(&legend);
  return st;
}

datamunge_status datamunge_stats_plot_class_metrics(datamunge_plot_PlotBuilder* p, const datamunge_text* truth,
                                                   size_t n_truth, const datamunge_text* predicted,
                                                   size_t n_predicted) {
  datamunge_text* lab = NULL;
  size_t *counts = NULL, k = 0, c;
  const size_t** rows = NULL;
  datamunge_stats_ClassMetrics* m = NULL;
  double *x = NULL, *v = NULL;
  datamunge_cvec_f64 groups[3];
  datamunge_text series[3];
  datamunge_plot_RGB colors[3];
  text_list names;
  datamunge_status st = DATAMUNGE_OK;
  memset(&names, 0, sizeof names);
  CHECK(datamunge_stats_confusion_matrix(truth, n_truth, predicted, n_predicted, NULL, 0, &k, &lab, &counts));
  ALLOC(rows, k);
  ALLOC(m, k);
  ALLOC(x, k);
  ALLOC(v, 3 * k);
  for (c = 0; c < k; ++c) rows[c] = counts + c * k;
  datamunge_stats_class_metrics(rows, k, m);
  for (c = 0; c < k; ++c) {
    x[c] = (double)c;
    CHECK(text_list_addf(&names, "%.*s (n = %zu)", TXT(lab[c]), m[c].support));
    v[c] = m[c].precision, v[k + c] = m[c].recall, v[2 * k + c] = m[c].f1;
  }
  CHECK(text_list_views(&names));
  CHECK(title3(p, "Per-class metrics", "", "Value"));
  CHECK(y_limits(p, 0, 1.05));
  groups[0] = datamunge_cvec_f64_of(v, k), groups[1] = datamunge_cvec_f64_of(v + k, k);
  groups[2] = datamunge_cvec_f64_of(v + 2 * k, k);
  series[0] = datamunge_text_of("precision"), series[1] = datamunge_text_of("recall"), series[2] = datamunge_text_of("F1");
  colors[0] = datamunge_plot_class_color(0), colors[1] = datamunge_plot_class_color(2);
  colors[2] = datamunge_plot_class_color(4);
  CHECK(datamunge_plot_grouped_bars(p, x, k, groups, 3, series, 3, colors, 3, 0.8));
  CHECK(datamunge_plot_x_ticks(p, x, k, names.views, names.n));
done:
  datamunge_free(lab);
  datamunge_free(counts);
  datamunge_free((void*)rows);
  datamunge_free(m);
  datamunge_free(x);
  datamunge_free(v);
  text_list_free(&names);
  return st;
}

/* ------------------------------------------------------------------ fields and regions */

datamunge_status datamunge_stats_plot_probability_surface(datamunge_plot_PlotBuilder* p,
                                                         datamunge_stats_ProbabilityFieldFn probability, void* user,
                                                         const double box[4],
                                                         const datamunge_stats_ProbabilitySurfaceOptions* o) {
  const datamunge_plot_RGB ink = rgb(17, 24, 39, 1.0);
  size_t n, k, i, j, K = 0, cells, used = 0, cap = 0;
  double *xs = NULL, *ys = NULL, *z = NULL, *zt = NULL, *probs = NULL;
  size_t *off = NULL, *len = NULL;
  datamunge_cvec_f64* rows = NULL;
  datamunge_plot_RGB* palette = NULL;
  datamunge_plot_FilledContourOptions fo = datamunge_plot_FilledContourOptions_default();
  char label[64];
  datamunge_status st = DATAMUNGE_OK;
  if (!(box[1] > box[0] && box[3] > box[2]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_probability_surface: box must be increasing");
  n = o->resolution < 4 ? 4 : o->resolution;
  if (n > 65536) return no_memory();
  cells = n * n;
  ALLOC(xs, n);
  ALLOC(ys, n);
  for (k = 0; k < n; ++k) {
    xs[k] = box[0] + (box[1] - box[0]) * (double)k / (double)(n - 1);
    ys[k] = box[2] + (box[3] - box[2]) * (double)k / (double)(n - 1);
  }
  ALLOC(z, cells);
  ALLOC(zt, cells);
  ALLOC(off, cells);
  ALLOC(len, cells);
  ALLOC(rows, n);
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) {
      const double* pr = NULL;
      size_t kk = 0, c;
      CHECK(probability(user, xs[i], ys[j], &pr, &kk));
      if (used + kk > cap) {
        size_t nc = cap ? 2 * cap : 4 * cells;
        double* g;
        while (nc < used + kk) nc *= 2;
        g = (double*)datamunge_realloc(probs, nc * sizeof *g);
        if (!g) {
          st = no_memory();
          goto done;
        }
        probs = g, cap = nc;
      }
      for (c = 0; c < kk; ++c) probs[used + c] = pr[c];
      off[i * n + j] = used, len[i * n + j] = kk, used += kk;
      K = kk;
      if (o->class_index >= K) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_probability_surface: class_index out of range");
        goto done;
      }
      z[i * n + j] = probs[off[i * n + j] + o->class_index];
    }
  CHECK(title3(p, "Class probability surface", "x", "y"));
  ALLOC(palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE);
  CHECK(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette));
  fo.levels = o->levels, fo.n_levels = o->n_levels, fo.has_scale = true;
  CHECK(datamunge_plot_ColorScale_diverging(0, 1, 0.5, palette, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, &fo.scale));
  fo.draw_lines = false, fo.color_bar = true;
  datamunge_text_snprintf(label, sizeof label, "P(class %zu)", o->class_index);
  fo.color_bar_label = datamunge_text_of(label);
  for (i = 0; i < n; ++i) rows[i] = datamunge_cvec_f64_of(z + i * n, n);
  CHECK(datamunge_plot_add_filled_contours(p, xs, n, ys, n, rows, n, &fo));
  if (o->boundaries) {
    for (i = 0; i < n; ++i) rows[i] = datamunge_cvec_f64_of(zt + i * n, n);
    if (K == 2) {
      for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j) zt[j * n + i] = z[i * n + j];
      CHECK(datamunge_plot_contour(p, xs, n, ys, n, rows, n, 0.5, ink, 2.0));
    } else {
      size_t c;
      for (c = 0; c < K; ++c) {
        for (i = 0; i < n; ++i)
          for (j = 0; j < n; ++j) {
            const double* pr = probs + off[i * n + j];
            const size_t m = len[i * n + j];
            size_t best = 0, q; /* std::max_element: first largest (every cell has m >= 1) */
            for (q = 1; q < m; ++q)
              if (pr[best] < pr[q]) best = q;
            zt[j * n + i] = best == c ? 1.0 : 0.0;
          }
        CHECK(datamunge_plot_contour(p, xs, n, ys, n, rows, n, 0.5, ink, 1.6));
      }
    }
  }
done:
  datamunge_free(xs);
  datamunge_free(ys);
  datamunge_free(z);
  datamunge_free(zt);
  datamunge_free(probs);
  datamunge_free(off);
  datamunge_free(len);
  datamunge_free(rows);
  datamunge_free(palette);
  return st;
}

/* Feature classifier over a plane slice of the feature space. */
typedef struct slice_ctx {
  datamunge_stats_FeatureClassifierFn classify;
  void* user;
  double* point;
  size_t n, i, j;
} slice_ctx;

static datamunge_status slice_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  slice_ctx* s = (slice_ctx*)user;
  size_t q;
  *done = 0;
  for (q = 0; q < n; ++q) {
    s->point[s->i] = x[q], s->point[s->j] = y;
    DATAMUNGE_TRY(s->classify(s->user, s->point, s->n, &out[q]));
    *done = q + 1;
  }
  return DATAMUNGE_OK;
}

static datamunge_status class_fills(size_t n_classes, datamunge_plot_RGB** out) {
  size_t c;
  *out = (datamunge_plot_RGB*)datamunge_alloc((n_classes ? n_classes : 1) * sizeof **out);
  if (!*out) return no_memory();
  for (c = 0; c < n_classes; ++c) (*out)[c] = datamunge_plot_tint(datamunge_plot_class_color(c), 0.75);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_decision_regions_slice(datamunge_plot_PlotBuilder* p,
                                                            datamunge_stats_FeatureClassifierFn classify, void* user,
                                                            const double* base, size_t n_base, size_t i, size_t j,
                                                            const double box[4], const datamunge_text* class_names,
                                                            size_t n_classes, size_t resolution,
                                                            const datamunge_text* feature_names,
                                                            size_t n_feature_names) {
  datamunge_plot_RGB* fills = NULL;
  slice_ctx s;
  text_list t;
  size_t k;
  datamunge_status st = DATAMUNGE_OK;
  memset(&t, 0, sizeof t);
  s.point = NULL;
  if (i >= n_base || j >= n_base || i == j)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_decision_regions_slice: features must be distinct and in range");
  if (n_feature_names != 0 && n_feature_names != n_base)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions_slice: one feature name per feature");
  CHECK(class_fills(n_classes, &fills));
  ALLOC(s.point, n_base);
  memcpy(s.point, base, n_base * sizeof *base);
  s.classify = classify, s.user = user, s.n = n_base, s.i = i, s.j = j;
  CHECK(datamunge_plot_add_class_regions(p, slice_row, &s, box[0], box[1], box[2], box[3], resolution, fills,
                                         n_classes));
  /* texts: held, x name, y name */
  {
    const size_t start = t.bytes.size;
    bool first = true;
    if (t.cap == 0) {
      t.offsets = (size_t*)datamunge_alloc(6 * sizeof *t.offsets);
      if (!t.offsets) {
        st = no_memory();
        goto done;
      }
      t.cap = 3;
    }
    for (k = 0; k < n_base; ++k) {
      char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      if (k == i || k == j) continue;
      datamunge_text_appendf(&t.bytes, "%s", first ? "held: " : ", ");
      if (n_feature_names == 0)
        datamunge_text_appendf(&t.bytes, "x%zu", k + 1);
      else
        datamunge_text_appendf(&t.bytes, "%.*s", TXT(feature_names[k]));
      datamunge_plot_format_value(base[k], 3, v, sizeof v);
      datamunge_text_appendf(&t.bytes, " = %s", v);
      first = false;
    }
    if (t.bytes.failed) {
      st = no_memory();
      goto done;
    }
    t.offsets[0] = start, t.offsets[1] = t.bytes.size - start, t.n = 1;
  }
  if (n_feature_names == 0) {
    CHECK(text_list_addf(&t, "x%zu", i + 1));
    CHECK(text_list_addf(&t, "x%zu", j + 1));
  } else {
    CHECK(text_list_addf(&t, "%.*s", TXT(feature_names[i])));
    CHECK(text_list_addf(&t, "%.*s", TXT(feature_names[j])));
  }
  CHECK(text_list_views(&t));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Decision regions")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, t.views[0]));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, t.views[1]));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, t.views[2]));
  if (n_classes != 0) CHECK(datamunge_plot_legend(p, class_names, n_classes, fills, n_classes));
done:
  datamunge_free(fills);
  datamunge_free(s.point);
  text_list_free(&t);
  return st;
}

/* Top two eigenvectors of a symmetric p x p matrix (row-major, modified) by power iteration with
 * deflation; the largest-magnitude entry of each is made positive. */
static void top_two_eigen(double* a, size_t p, double* vecs /* 2 x p */, double vals[2], double* w) {
  int k, it;
  size_t i, j;
  for (k = 0; k < 2; ++k) {
    double* v = vecs + (size_t)k * p;
    double lambda = 0;
    size_t big = 0;
    for (i = 0; i < p; ++i) v[i] = 1.0 + 0.1 * (double)i;
    for (it = 0; it < 500; ++it) {
      double nrm = 0.0, diff = 0;
      for (i = 0; i < p; ++i) {
        w[i] = 0.0;
        for (j = 0; j < p; ++j) w[i] += a[i * p + j] * v[j];
      }
      for (i = 0; i < p; ++i) nrm = nrm + w[i] * w[i];
      nrm = sqrt(nrm);
      if (nrm == 0) break;
      for (i = 0; i < p; ++i) w[i] /= nrm;
      lambda = nrm;
      for (i = 0; i < p; ++i) {
        const double d = fabs(w[i] - v[i]);
        diff = diff < d ? d : diff;
      }
      memcpy(v, w, p * sizeof *v);
      if (diff < 1e-12) break;
    }
    /* Sign convention: largest-magnitude entry positive (first of equal magnitudes). */
    for (i = 1; i < p; ++i)
      if (fabs(v[big]) < fabs(v[i])) big = i;
    if (p != 0 && v[big] < 0)
      for (i = 0; i < p; ++i) v[i] = -v[i];
    vals[k] = lambda;
    for (i = 0; i < p; ++i)
      for (j = 0; j < p; ++j) a[i * p + j] -= lambda * v[i] * v[j];
  }
}

/* Feature classifier at a point of the principal-component plane. */
typedef struct pca_ctx {
  datamunge_stats_FeatureClassifierFn classify;
  void* user;
  const double *mean, *v;
  double* point;
  size_t p;
} pca_ctx;

static datamunge_status pca_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  pca_ctx* s = (pca_ctx*)user;
  size_t q, k;
  *done = 0;
  for (q = 0; q < n; ++q) {
    for (k = 0; k < s->p; ++k) s->point[k] = s->mean[k] + x[q] * s->v[k] + y * s->v[s->p + k];
    DATAMUNGE_TRY(s->classify(s->user, s->point, s->p, &out[q]));
    *done = q + 1;
  }
  return DATAMUNGE_OK;
}

/* First minimum and last maximum (std::ranges::minmax). */
static void minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

static double pad(double span, double share) {
  const double v = share * span;
  return 1e-6 < v ? v : 1e-6;
}

datamunge_status datamunge_stats_plot_decision_regions_pca(datamunge_plot_PlotBuilder* p, const double* const* data,
                                                          const size_t* lengths, size_t n, const size_t* truth,
                                                          size_t n_truth, datamunge_stats_FeatureClassifierFn classify,
                                                          void* user, const datamunge_text* class_names,
                                                          size_t n_classes, size_t resolution) {
  size_t pp, r, k, a, b, c, region_wrong = 0, observation_wrong = 0;
  double *mean = NULL, *cov = NULL, *vecs = NULL, *w = NULL, *s1 = NULL, *s2 = NULL, *point = NULL, *xs = NULL,
         lambda[2], total = 0, x0, x1, y0, y1, px, py, denom;
  datamunge_plot_RGB* fills = NULL;
  pca_ctx ctx;
  char text[160];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0 || n != n_truth) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions_pca: sizes differ");
  pp = lengths[0];
  if (pp < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions_pca: need at least two features");
  if (pp > 65536) return no_memory();
  ALLOC(mean, pp);
  for (k = 0; k < pp; ++k) mean[k] = 0.0;
  for (r = 0; r < n; ++r) {
    if (lengths[r] != pp) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions_pca: ragged data");
      goto done;
    }
    for (k = 0; k < pp; ++k) mean[k] += data[r][k] / (double)n;
  }
  ALLOC(cov, pp * pp);
  for (k = 0; k < pp * pp; ++k) cov[k] = 0.0;
  denom = (double)(n - (n > 1));
  for (r = 0; r < n; ++r)
    for (a = 0; a < pp; ++a)
      for (b = 0; b < pp; ++b) cov[a * pp + b] += (data[r][a] - mean[a]) * (data[r][b] - mean[b]) / denom;
  for (k = 0; k < pp; ++k) total += cov[k * pp + k];
  ALLOC(vecs, 2 * pp);
  ALLOC(w, pp);
  top_two_eigen(cov, pp, vecs, lambda, w);
  ALLOC(s1, 2 * n);
  s2 = s1 + n;
  for (r = 0; r < n; ++r) {
    double sa = 0, sb = 0;
    for (k = 0; k < pp; ++k) sa += (data[r][k] - mean[k]) * vecs[k], sb += (data[r][k] - mean[k]) * vecs[pp + k];
    s1[r] = sa, s2[r] = sb;
  }
  minmax(s1, n, &x0, &x1);
  minmax(s2, n, &y0, &y1);
  px = pad(x1 - x0, 0.06), py = pad(y1 - y0, 0.08);
  CHECK(class_fills(n_classes, &fills));
  ALLOC(point, pp);
  ctx.classify = classify, ctx.user = user, ctx.mean = mean, ctx.v = vecs, ctx.point = point, ctx.p = pp;
  CHECK(datamunge_plot_add_class_regions(p, pca_row, &ctx, x0 - px, x1 + px, y0 - py, y1 + py, resolution, fills,
                                         n_classes));
  ALLOC(xs, 2 * n);
  for (c = 0; c < n_classes; ++c) {
    size_t m = 0;
    for (r = 0; r < n; ++r)
      if (truth[r] == c) xs[m] = s1[r], xs[n + m] = s2[r], ++m;
    if (m != 0) {
      CHECK(datamunge_plot_points(p, xs, m, xs + n, m, class_names[c], datamunge_plot_class_color(c), 4.0));
      CHECK(datamunge_plot_marker(p, datamunge_plot_class_marker(c)));
    }
  }
  /* A point's region is the class of its two-component reconstruction, which can differ from the
   * class of the observation itself. */
  for (r = 0; r < n; ++r) {
    size_t got;
    for (k = 0; k < pp; ++k) point[k] = mean[k] + s1[r] * vecs[k] + s2[r] * vecs[pp + k];
    CHECK(classify(user, point, pp, &got));
    region_wrong += got != truth[r];
    CHECK(classify(user, data[r], pp, &got));
    observation_wrong += got != truth[r];
  }
  datamunge_text_snprintf(text, sizeof text, "%zu of %zu points lie in another class's region; %zu are misclassified",
                          region_wrong, n, observation_wrong);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(text)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE,
                                datamunge_text_of("Decision regions in principal-component coordinates")));
  datamunge_text_snprintf(text, sizeof text, "PC1 (%.1f%% of variance)", total > 0 ? 100 * lambda[0] / total : 0.0);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(text)));
  datamunge_text_snprintf(text, sizeof text, "PC2 (%.1f%% of variance)", total > 0 ? 100 * lambda[1] / total : 0.0);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(text)));
done:
  datamunge_free(mean);
  datamunge_free(cov);
  datamunge_free(vecs);
  datamunge_free(w);
  datamunge_free(s1);
  datamunge_free(point);
  datamunge_free(xs);
  datamunge_free(fills);
  return st;
}

datamunge_status datamunge_stats_decision_region_box(const double* x, size_t nx, const double* y, size_t ny,
                                                    double box[4]) {
  double x0, x1, y0, y1, px, py;
  if (nx == 0 || ny == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions: x and y must be non-empty");
  minmax(x, nx, &x0, &x1);
  minmax(y, ny, &y0, &y1);
  px = pad(x1 - x0, 0.06), py = pad(y1 - y0, 0.08);
  box[0] = x0 - px, box[1] = x1 + px, box[2] = y0 - py, box[3] = y1 + py;
  return DATAMUNGE_OK;
}

/* Plane classifier over grid rows. */
typedef struct plane_ctx {
  datamunge_stats_PlaneClassifierFn classify;
  void* user;
} plane_ctx;

static datamunge_status plane_row(void* user, const double* x, size_t n, double y, size_t* out, size_t* done) {
  plane_ctx* s = (plane_ctx*)user;
  size_t q;
  *done = 0;
  for (q = 0; q < n; ++q) {
    DATAMUNGE_TRY(s->classify(s->user, x[q], y, &out[q]));
    *done = q + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_add_misclassifications(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                                       const double* y, size_t ny, const size_t* truth,
                                                       size_t n_truth, const size_t* predicted, size_t n_predicted,
                                                       size_t* wrong) {
  double* buf = NULL;
  datamunge_plot_RGB* cols = NULL;
  size_t i, nc = 0, ne = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (nx != ny || nx != n_truth || nx != n_predicted)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_misclassifications: sizes differ");
  ALLOC(buf, 4 * nx);
  ALLOC(cols, 2 * nx);
  {
    double *cx = buf, *cy = buf + nx, *ex = buf + 2 * nx, *ey = buf + 3 * nx;
    datamunge_plot_RGB *cc = cols, *ec = cols + nx;
    for (i = 0; i < nx; ++i) {
      if (truth[i] == predicted[i])
        cx[nc] = x[i], cy[nc] = y[i], cc[nc] = datamunge_plot_class_color(truth[i]), ++nc;
      else
        ex[ne] = x[i], ey[ne] = y[i], ec[ne] = datamunge_plot_class_color(truth[i]), ++ne;
    }
    if (nc != 0) CHECK(datamunge_plot_points_colored(p, cx, nc, cy, nc, cc, nc, 3.5));
    if (ne != 0) {
      CHECK(datamunge_plot_points(p, ex, ne, ey, ne, empty_text(), rgb(17, 24, 39, 1.0), 7.5));
      CHECK(datamunge_plot_points_colored(p, ex, ne, ey, ne, ec, ne, 5.0));
    }
  }
  *wrong = ne;
done:
  datamunge_free(buf);
  datamunge_free(cols);
  return st;
}

datamunge_status datamunge_stats_plot_decision_regions(datamunge_plot_PlotBuilder* p,
                                                      datamunge_stats_PlaneClassifierFn classify, void* user,
                                                      const double* x, size_t nx, const double* y, size_t ny,
                                                      const size_t* truth, size_t n_truth,
                                                      const datamunge_text* class_names, size_t n_classes,
                                                      const datamunge_stats_DecisionRegionOptions* o) {
  double box[4];
  datamunge_plot_RGB *fills = NULL, *colors = NULL;
  size_t *predicted = NULL, r, c, wrong = 0;
  plane_ctx ctx;
  char sub[96];
  datamunge_status st = DATAMUNGE_OK;
  if (nx == 0 || nx != ny || nx != n_truth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_decision_regions: x, y and truth must be non-empty and the same size");
  for (r = 0; r < n_truth; ++r)
    if (truth[r] >= n_classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_decision_regions: class index out of range");
  if (o->has_box)
    memcpy(box, o->box, sizeof box);
  else
    DATAMUNGE_TRY(datamunge_stats_decision_region_box(x, nx, y, ny, box));
  CHECK(class_fills(n_classes, &fills));
  ctx.classify = classify, ctx.user = user;
  CHECK(datamunge_plot_add_class_regions(p, plane_row, &ctx, box[0], box[1], box[2], box[3],
                                         o->resolution < 2 ? 2 : o->resolution, fills, n_classes));
  ALLOC(predicted, nx);
  for (r = 0; r < nx; ++r) CHECK(classify(user, x[r], y[r], &predicted[r]));
  CHECK(datamunge_stats_add_misclassifications(p, x, nx, y, ny, truth, n_truth, predicted, nx, &wrong));
  ALLOC(colors, n_classes);
  for (c = 0; c < n_classes; ++c) colors[c] = datamunge_plot_class_color(c);
  if (o->legend) CHECK(datamunge_plot_legend(p, class_names, n_classes, colors, n_classes));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o->title));
  datamunge_text_snprintf(sub, sizeof sub, "%zu of %zu points misclassified", wrong, nx);
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(sub)));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->y_label));
done:
  datamunge_free(fills);
  datamunge_free(colors);
  datamunge_free(predicted);
  return st;
}
