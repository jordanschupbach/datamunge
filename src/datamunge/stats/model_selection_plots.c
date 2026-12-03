/** @file model_selection_plots.c
 *  @brief Model selection and resampling figures (see datamunge/stats/model_selection_plots.h).
 */
#include <datamunge/stats/model_selection_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

#define LIT(s) {s, sizeof(s) - 1}
#define TRY(expr)                      \
  do {                                 \
    st = (expr);                       \
    if (st != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kTrain = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kValid = {220, 38, 38, 1.0};
static const datamunge_plot_RGB kGrey = {107, 114, 128, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

/* ------------------------------------------------------------------ helpers */

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief True when one of @p n views is not contiguous (the views are read as plain arrays). */
static bool strided(const datamunge_cvec_f64* v, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i)
    if (v[i].size > 1 && v[i].stride != 1) return true;
  return false;
}

static datamunge_status not_contiguous(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "model_selection_plots: vector views must be contiguous (stride 1)");
}

static void* alloc_array(size_t count, size_t size) {
  if (size && count > SIZE_MAX / size) return NULL;
  return datamunge_alloc(count && size ? count * size : 1);
}

static datamunge_text tx(const char* s) { return datamunge_text_of(s); }

static void sb_clear(datamunge_text_buffer* b) {
  b->size = 0;
  if (b->data) b->data[0] = '\0';
}

static datamunge_text sb_text(const datamunge_text_buffer* b) { return datamunge_text_n(b->data ? b->data : "", b->size); }

static const char* fv(char* buf, double v, int digits) {
  datamunge_plot_format_value(v, digits, buf, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  return buf;
}

static datamunge_status set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text t) {
  return datamunge_plot_set_text(p, f, t);
}

static datamunge_plot_RGB with_alpha(datamunge_plot_RGB c, double a) {
  c.alpha = a;
  return c;
}

/** @brief {mean, sample SD} (SD 0 for one value); the sum runs left to right. */
static void mean_sd(const double* v, size_t count, double out[2]) {
  const double n = (double)count;
  double s = 0.0, m, ss = 0;
  size_t i;
  for (i = 0; i < count; ++i) s = s + v[i];
  m = s / n;
  for (i = 0; i < count; ++i) ss += (v[i] - m) * (v[i] - m);
  out[0] = m;
  out[1] = count > 1 ? sqrt(ss / (n - 1)) : 0.0;
}

static bool better(double a, double b, bool lower) { return lower ? a < b : a > b; }

/** @brief Rows of 0 ... n-1 not in the sorted @p fold; returns the count. */
static size_t complement(size_t n, const size_t* fold, size_t nf, size_t* out) {
  size_t k = 0, i, c = 0;
  for (i = 0; i < n; ++i) {
    if (k < nf && fold[k] == i) {
      ++k;
      continue;
    }
    out[c++] = i;
  }
  return c;
}

/** @brief Stable merge sort of doubles with operator<. */
static void sort_doubles(double* v, double* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[o++] = v[a++];
      while (b < end) tmp[o++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

/** @brief Stable merge sort of indices by key (operator<). */
static void sort_by_key(size_t* idx, size_t* tmp, size_t n, const double* key) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = key[idx[b]] < key[idx[a]] ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < end) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

/** @brief Ascending sort of distinct indices (insertion into a merge sort). */
static void sort_sizes(size_t* v, size_t* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) tmp[o++] = v[b] < v[a] ? v[b++] : v[a++];
      while (a < mid) tmp[o++] = v[a++];
      while (b < end) tmp[o++] = v[b++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

static double quantile_sorted(const double* s, size_t n, double p) {
  const double h = p * (double)(n - 1);
  const size_t k = (size_t)h;
  return k + 1 < n ? s[k] + (h - (double)k) * (s[k + 1] - s[k]) : s[n - 1];
}

/** @brief std::ranges::minmax of a non-empty array (first smallest, last largest). */
static void minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = v[0], *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

/** @brief Fisher-Yates shuffle (replaces std::shuffle). */
static datamunge_status shuffle(size_t* v, size_t n, datamunge_random_Source* src) {
  size_t i;
  for (i = n; i > 1; --i) {
    uint64_t pick = 0;
    size_t t;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(src, 0, (uint64_t)(i - 1), &pick));
    t = v[i - 1], v[i - 1] = v[(size_t)pick], v[(size_t)pick] = t;
  }
  return DATAMUNGE_OK;
}

/** @brief log10 of every value under @p log_x (copy otherwise). */
static datamunge_status axis_values(const double* v, size_t n, bool log_x, double* out) {
  size_t i;
  for (i = 0; i < n; ++i) {
    if (log_x && !(v[i] > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "log axis needs positive parameter values");
    out[i] = log_x ? log10(v[i]) : v[i];
  }
  return DATAMUNGE_OK;
}

/** @brief x ticks at the powers of ten covering @p v, labelled with the original values. */
static datamunge_status log_ticks(datamunge_plot_PlotBuilder* p, const double* v, size_t n) {
  datamunge_status st = DATAMUNGE_OK;
  double lo, hi, *t = NULL;
  char* store = NULL;
  datamunge_text* l = NULL;
  int e, e0, e1;
  size_t c = 0, cnt;
  minmax(v, n, &lo, &hi);
  e0 = (int)floor(log10(lo)), e1 = (int)ceil(log10(hi));
  cnt = e1 >= e0 ? (size_t)(e1 - e0) + 1 : 0;
  t = alloc_array(cnt, sizeof *t);
  l = alloc_array(cnt, sizeof *l);
  store = alloc_array(cnt, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  if (!t || !l || !store) TRY(no_memory());
  for (e = e0; e <= e1; ++e, ++c) {
    char* b = store + c * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE;
    t[c] = e;
    l[c] = datamunge_text_n(b, datamunge_plot_format_value(pow(10.0, e), 6, b, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE));
  }
  TRY(datamunge_plot_x_ticks(p, t, cnt, l, cnt));
done:
  datamunge_free(t);
  datamunge_free(l);
  datamunge_free(store);
  return st;
}

/** @brief Histogram of @p values as polygons; bins whose centre satisfies the shade rule get
 *         @p shade_color. Returns the peak count. */
typedef struct shade_rule {
  bool active;
  datamunge_stats_Alternative alternative;
  double observed, centre;
} shade_rule;

static bool shaded(const shade_rule* r, double v) {
  if (!r->active) return false;
  switch (r->alternative) {
    case DATAMUNGE_STATS_ALTERNATIVE_GREATER: return v >= r->observed;
    case DATAMUNGE_STATS_ALTERNATIVE_LESS: return v <= r->observed;
    default: return fabs(v - r->centre) >= fabs(r->observed - r->centre);
  }
}

static datamunge_status histogram_bars(datamunge_plot_PlotBuilder* p, const double* values, size_t n, size_t bins,
                                       datamunge_plot_RGB color, const shade_rule* shade, datamunge_plot_RGB shade_color,
                                       double* peak) {
  double lo, hi, width, *count;
  size_t i, b;
  datamunge_status st = DATAMUNGE_OK;
  minmax(values, n, &lo, &hi);
  width = hi > lo ? (hi - lo) / (double)bins : 1.0;
  count = alloc_array(bins, sizeof *count);
  if (!count) return no_memory();
  for (b = 0; b < bins; ++b) count[b] = 0.0;
  for (i = 0; i < n; ++i) {
    const size_t k = (size_t)((values[i] - lo) / width);
    count[bins - 1 < k ? bins - 1 : k] += 1;
  }
  for (b = 0; b < bins; ++b) {
    double l, xs[4], ys[4];
    bool s;
    if (count[b] <= 0) continue;
    l = lo + width * (double)b;
    s = shade && shaded(shade, l + width / 2);
    xs[0] = l, xs[1] = l + width, xs[2] = l + width, xs[3] = l;
    ys[0] = 0, ys[1] = 0, ys[2] = count[b], ys[3] = count[b];
    TRY(datamunge_plot_polygon(p, xs, 4, ys, 4, s ? shade_color : color, true));
  }
  *peak = count[0];
  for (b = 1; b < bins; ++b)
    if (*peak < count[b]) *peak = count[b];
done:
  datamunge_free(count);
  return st;
}

/* ------------------------------------------------------------------ k-fold */

/** @brief kfold_indices() into @p indices / @p offsets, drawing from @p src (validated). */
static datamunge_status kfold(size_t n, size_t k, uint64_t seed, size_t* indices, size_t* offsets) {
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source src;
  size_t *idx = NULL, *tmp = NULL, f, i, at = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (k < 2 || k > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kfold_indices: need 2 <= k <= n");
  idx = alloc_array(n, sizeof *idx);
  tmp = alloc_array(n, sizeof *tmp);
  if (!idx || !tmp) TRY(no_memory());
  for (i = 0; i < n; ++i) idx[i] = i;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  src = datamunge_random_MersenneTwister64_source(&engine);
  TRY(shuffle(idx, n, &src));
  for (f = 0; f < k; ++f) {
    offsets[f] = at;
    for (i = f; i < n; i += k) indices[at++] = idx[i];
    sort_sizes(indices + offsets[f], tmp, at - offsets[f]);
  }
  offsets[k] = at;
done:
  datamunge_free(idx);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_stats_kfold_indices(size_t n, size_t k, uint64_t seed, size_t* indices, size_t* offsets) {
  return kfold(n, k, seed, indices, offsets);
}

/* ------------------------------------------------------------------ learning curve */

void datamunge_stats_LearningCurve_free(datamunge_stats_LearningCurve* c) {
  if (!c) return;
  datamunge_free(c->sizes);
  datamunge_free(c->train);
  datamunge_free(c->valid);
  datamunge_free(c->train_mean);
  datamunge_free(c->train_sd);
  datamunge_free(c->valid_mean);
  datamunge_free(c->valid_sd);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_stats_learning_curve(size_t n, datamunge_stats_FitScore fit_score, void* user,
                                                const double* fractions, size_t n_fractions, size_t folds, uint64_t seed,
                                                datamunge_stats_LearningCurve* out) {
  static const double kDefault[10] = {1 / 10.0, 2 / 10.0, 3 / 10.0, 4 / 10.0, 5 / 10.0,
                                      6 / 10.0, 7 / 10.0, 8 / 10.0, 9 / 10.0, 10 / 10.0};
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_LearningCurve lc;
  size_t *indices = NULL, *offsets = NULL, *shuffled = NULL, *sub = NULL, *tmp = NULL, *lens = NULL, s, k;
  double *tr = NULL, *va = NULL;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source src;
  memset(&lc, 0, sizeof lc);
  if (n_fractions == 0) fractions = kDefault, n_fractions = 10;
  for (s = 0; s < n_fractions; ++s)
    if (!(fractions[s] > 0 && fractions[s] <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "learning_curve: fractions must lie in (0, 1]");
  if (folds < 2 || folds > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kfold_indices: need 2 <= k <= n");
  indices = alloc_array(n, sizeof *indices);
  offsets = alloc_array(folds + 1, sizeof *offsets);
  lens = alloc_array(folds, sizeof *lens);
  if (n > SIZE_MAX / folds) TRY(no_memory());
  shuffled = alloc_array(n * folds, sizeof *shuffled);
  sub = alloc_array(n, sizeof *sub);
  tmp = alloc_array(n, sizeof *tmp);
  tr = alloc_array(folds, sizeof *tr);
  va = alloc_array(folds, sizeof *va);
  if (!indices || !offsets || !lens || !shuffled || !sub || !tmp || !tr || !va) TRY(no_memory());
  TRY(kfold(n, folds, seed, indices, offsets));
  datamunge_random_MersenneTwister64_seed(&engine, seed + 1);
  src = datamunge_random_MersenneTwister64_source(&engine);
  for (k = 0; k < folds; ++k) {
    lens[k] = complement(n, indices + offsets[k], offsets[k + 1] - offsets[k], shuffled + k * n);
    TRY(shuffle(shuffled + k * n, lens[k], &src));
  }
  lc.count = n_fractions;
  lc.folds = folds;
  lc.sizes = alloc_array(n_fractions, sizeof(double));
  lc.train = alloc_array(n_fractions * folds, sizeof(double));
  lc.valid = alloc_array(n_fractions * folds, sizeof(double));
  lc.train_mean = alloc_array(n_fractions, sizeof(double));
  lc.train_sd = alloc_array(n_fractions, sizeof(double));
  lc.valid_mean = alloc_array(n_fractions, sizeof(double));
  lc.valid_sd = alloc_array(n_fractions, sizeof(double));
  if (!lc.sizes || !lc.train || !lc.valid || !lc.train_mean || !lc.train_sd || !lc.valid_mean || !lc.valid_sd ||
      n_fractions > SIZE_MAX / folds)
    TRY(no_memory());
  for (s = 0; s < n_fractions; ++s) {
    const double f = fractions[s];
    double size = 0, a[2], b[2];
    for (k = 0; k < folds; ++k) {
      size_t m = (size_t)ceil(f * (double)lens[k]);
      double sc[2] = {0, 0};
      m = m < 1 ? 1 : m;
      memcpy(sub, shuffled + k * n, m * sizeof *sub);
      sort_sizes(sub, tmp, m);
      TRY(fit_score(user, sub, m, indices + offsets[k], offsets[k + 1] - offsets[k], sc));
      tr[k] = sc[0], va[k] = sc[1], size += (double)m / (double)folds;
    }
    mean_sd(tr, folds, a);
    mean_sd(va, folds, b);
    lc.sizes[s] = round(size);
    memcpy(lc.train + s * folds, tr, folds * sizeof *tr);
    memcpy(lc.valid + s * folds, va, folds * sizeof *va);
    lc.train_mean[s] = a[0], lc.train_sd[s] = a[1], lc.valid_mean[s] = b[0], lc.valid_sd[s] = b[1];
  }
  *out = lc;
  memset(&lc, 0, sizeof lc);
done:
  datamunge_stats_LearningCurve_free(&lc);
  datamunge_free(indices);
  datamunge_free(offsets);
  datamunge_free(lens);
  datamunge_free(shuffled);
  datamunge_free(sub);
  datamunge_free(tmp);
  datamunge_free(tr);
  datamunge_free(va);
  return st;
}

static datamunge_status band(datamunge_plot_PlotBuilder* p, datamunge_cvec_f64 x, datamunge_cvec_f64 m, datamunge_cvec_f64 s,
                             datamunge_plot_RGB c) {
  datamunge_status st = DATAMUNGE_OK;
  double *lo = alloc_array(m.size, sizeof *lo), *hi = alloc_array(m.size, sizeof *hi);
  size_t k;
  if (!lo || !hi) TRY(no_memory());
  if (s.size < m.size) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_learning_curve: one SD per mean"));
  for (k = 0; k < m.size; ++k) lo[k] = m.data[k] - s.data[k], hi[k] = m.data[k] + s.data[k];
  TRY(datamunge_plot_ribbon(p, x.data, x.size, lo, m.size, hi, m.size, with_alpha(c, 0.18)));
done:
  datamunge_free(lo);
  datamunge_free(hi);
  return st;
}

datamunge_status datamunge_stats_plot_learning_curve(datamunge_plot_PlotBuilder* p, const datamunge_stats_LearningCurveView* c,
                                                     datamunge_text score_name) {
  if (strided(&c->sizes, 1) || strided(&c->train_mean, 1) || strided(&c->train_sd, 1) || strided(&c->valid_mean, 1) || strided(&c->valid_sd, 1)) return not_contiguous();
  const datamunge_text names[2] = {LIT("training"), LIT("validation")};
  const datamunge_plot_RGB cols[2] = {kTrain, kValid};
  DATAMUNGE_TRY(band(p, c->sizes, c->train_mean, c->train_sd, kTrain));
  DATAMUNGE_TRY(band(p, c->sizes, c->valid_mean, c->valid_sd, kValid));
  DATAMUNGE_TRY(datamunge_plot_line(p, c->sizes.data, c->sizes.size, c->train_mean.data, c->train_mean.size, tx(""), kTrain, 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(p, c->sizes.data, c->sizes.size, c->train_mean.data, c->train_mean.size, tx(""), kTrain, 3.5));
  DATAMUNGE_TRY(datamunge_plot_line(p, c->sizes.data, c->sizes.size, c->valid_mean.data, c->valid_mean.size, tx(""), kValid, 2.0));
  DATAMUNGE_TRY(datamunge_plot_points(p, c->sizes.data, c->sizes.size, c->valid_mean.data, c->valid_mean.size, tx(""), kValid, 3.5));
  DATAMUNGE_TRY(datamunge_plot_legend(p, names, 2, cols, 2));
  DATAMUNGE_TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Learning curve")));
  DATAMUNGE_TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("Training-set size")));
  return set_text(p, DATAMUNGE_PLOT_Y_LABEL, score_name);
}

/* ------------------------------------------------------------------ validation curve */

datamunge_stats_ValidationCurveOptions datamunge_stats_ValidationCurveOptions_default(void) {
  datamunge_stats_ValidationCurveOptions o;
  o.folds = 5;
  o.seed = 1;
  o.lower_is_better = false;
  o.larger_is_simpler = true;
  return o;
}

void datamunge_stats_ValidationCurve_free(datamunge_stats_ValidationCurve* c) {
  if (!c) return;
  datamunge_free(c->params);
  datamunge_free(c->train_mean);
  datamunge_free(c->train_sd);
  datamunge_free(c->valid_mean);
  datamunge_free(c->valid_se);
  memset(c, 0, sizeof *c);
}

datamunge_status datamunge_stats_validation_curve(size_t n, const double* params, size_t np,
                                                  datamunge_stats_ParamFitScore fit_score, void* user,
                                                  const datamunge_stats_ValidationCurveOptions* options,
                                                  datamunge_stats_ValidationCurve* out) {
  const datamunge_stats_ValidationCurveOptions def = datamunge_stats_ValidationCurveOptions_default();
  const datamunge_stats_ValidationCurveOptions* o = options ? options : &def;
  const size_t folds = o->folds;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_ValidationCurve vc;
  size_t *indices = NULL, *offsets = NULL, *train = NULL, q, f;
  double *tr = NULL, *va = NULL, bound;
  memset(&vc, 0, sizeof vc);
  if (np == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "validation_curve: need at least one parameter value");
  if (folds < 2 || folds > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kfold_indices: need 2 <= k <= n");
  indices = alloc_array(n, sizeof *indices);
  offsets = alloc_array(folds + 1, sizeof *offsets);
  train = alloc_array(n, sizeof *train);
  tr = alloc_array(folds, sizeof *tr);
  va = alloc_array(folds, sizeof *va);
  vc.count = np;
  vc.params = alloc_array(np, sizeof(double));
  vc.train_mean = alloc_array(np, sizeof(double));
  vc.train_sd = alloc_array(np, sizeof(double));
  vc.valid_mean = alloc_array(np, sizeof(double));
  vc.valid_se = alloc_array(np, sizeof(double));
  if (!indices || !offsets || !train || !tr || !va || !vc.params || !vc.train_mean || !vc.train_sd || !vc.valid_mean ||
      !vc.valid_se)
    TRY(no_memory());
  TRY(kfold(n, folds, o->seed, indices, offsets));
  memcpy(vc.params, params, np * sizeof *params);
  for (q = 0; q < np; ++q) {
    double a[2], b[2];
    for (f = 0; f < folds; ++f) {
      const size_t* fold = indices + offsets[f];
      const size_t nf = offsets[f + 1] - offsets[f], nt = complement(n, fold, nf, train);
      double s[2] = {0, 0};
      TRY(fit_score(user, params[q], train, nt, fold, nf, s));
      tr[f] = s[0], va[f] = s[1];
    }
    mean_sd(tr, folds, a);
    mean_sd(va, folds, b);
    vc.train_mean[q] = a[0], vc.train_sd[q] = a[1];
    vc.valid_mean[q] = b[0], vc.valid_se[q] = b[1] / sqrt((double)folds);
  }
  for (q = 1; q < np; ++q)
    if (better(vc.valid_mean[q], vc.valid_mean[vc.best], o->lower_is_better)) vc.best = q;
  bound = o->lower_is_better ? vc.valid_mean[vc.best] + vc.valid_se[vc.best] : vc.valid_mean[vc.best] - vc.valid_se[vc.best];
  vc.one_se = vc.best;
  for (q = 0; q < np; ++q) {
    const bool within = o->lower_is_better ? vc.valid_mean[q] <= bound : vc.valid_mean[q] >= bound;
    bool simpler;
    if (!within) continue;
    simpler = o->larger_is_simpler ? params[q] > params[vc.one_se] : params[q] < params[vc.one_se];
    if (simpler) vc.one_se = q;
  }
  *out = vc;
  memset(&vc, 0, sizeof vc);
done:
  datamunge_stats_ValidationCurve_free(&vc);
  datamunge_free(indices);
  datamunge_free(offsets);
  datamunge_free(train);
  datamunge_free(tr);
  datamunge_free(va);
  return st;
}

datamunge_status datamunge_stats_plot_validation_curve(datamunge_plot_PlotBuilder* p, const datamunge_stats_ValidationCurveView* c,
                                                       datamunge_text param_name, bool log_x) {
  if (strided(&c->params, 1) || strided(&c->train_mean, 1) || strided(&c->valid_mean, 1) || strided(&c->valid_se, 1)) return not_contiguous();
  datamunge_status st = DATAMUNGE_OK;
  const size_t n = c->params.size;
  double *x = alloc_array(n, sizeof *x), *lo = alloc_array(n, sizeof *lo), *hi = alloc_array(n, sizeof *hi);
  datamunge_text_buffer b1 = {0}, b2 = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t k;
  if (!x || !lo || !hi) TRY(no_memory());
  TRY(axis_values(c->params.data, n, log_x, x));
  if (c->valid_mean.size < n || c->valid_se.size < n || c->best >= n || c->one_se >= n)
    TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                        "plot_validation_curve: one mean and SE per parameter and valid best/one_se"));
  for (k = 0; k < n; ++k)
    lo[k] = c->valid_mean.data[k] - c->valid_se.data[k], hi[k] = c->valid_mean.data[k] + c->valid_se.data[k];
  TRY(datamunge_plot_line(p, x, n, c->train_mean.data, c->train_mean.size, tx(""), kTrain, 2.0));
  TRY(datamunge_plot_error_bars(p, x, n, lo, n, hi, n, 0.0, kValid, 1.2));
  TRY(datamunge_plot_line(p, x, n, c->valid_mean.data, c->valid_mean.size, tx(""), kValid, 2.0));
  TRY(datamunge_plot_points(p, x, n, c->valid_mean.data, c->valid_mean.size, tx(""), kValid, 3.5));
  TRY(datamunge_plot_abline_v(p, x[c->best], kValid, 1.0));
  TRY(datamunge_plot_abline_v(p, x[c->one_se], kGrey, 1.0));
  datamunge_text_appendf(&b1, "best: %s", fv(f1, c->params.data[c->best], 4));
  datamunge_text_appendf(&b2, "one-SE: %s", fv(f1, c->params.data[c->one_se], 4));
  if (b1.failed || b2.failed) TRY(no_memory());
  {
    const datamunge_text labels[4] = {LIT("training"), LIT("validation \xc2\xb1 SE"), sb_text(&b1), sb_text(&b2)};
    const datamunge_plot_RGB cols[4] = {kTrain, kValid, kValid, kGrey};
    TRY(datamunge_plot_legend(p, labels, 4, cols, 4));
  }
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Validation curve")));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, param_name));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Score")));
  if (log_x) TRY(log_ticks(p, c->params.data, n));
done:
  datamunge_free(x);
  datamunge_free(lo);
  datamunge_free(hi);
  datamunge_text_buffer_free(&b1);
  datamunge_text_buffer_free(&b2);
  return st;
}

/* ------------------------------------------------------------------ fold scores */

datamunge_status datamunge_stats_plot_fold_scores(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* scores, size_t nm,
                                                  const datamunge_text* names, size_t n_names, datamunge_text score_name) {
  if (strided(scores, nm)) return not_contiguous();
  datamunge_status st = DATAMUNGE_OK;
  size_t folds, m, f;
  double *pos = NULL, *s = NULL, *tmp = NULL, *y = NULL, *px = NULL;
  datamunge_text* labels = NULL;
  datamunge_text_buffer lb = {0};
  size_t* ends = NULL;
  if (nm == 0 || n_names != nm) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fold_scores: one name per model");
  folds = scores[0].size;
  for (m = 0; m < nm; ++m)
    if (scores[m].size != folds || folds == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fold_scores: models need equal fold counts");
  pos = alloc_array(nm, sizeof *pos);
  s = alloc_array(folds, sizeof *s);
  tmp = alloc_array(folds, sizeof *tmp);
  y = alloc_array(nm, sizeof *y);
  px = alloc_array(folds, sizeof *px);
  labels = alloc_array(nm, sizeof *labels);
  ends = alloc_array(nm, sizeof *ends);
  if (!pos || !s || !tmp || !y || !px || !labels || !ends) TRY(no_memory());
  for (m = 0; m < nm; ++m) pos[m] = (double)m;
  for (m = 0; m < nm; ++m) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(m);
    const double x = pos[m];
    double q1, q2, q3;
    memcpy(s, scores[m].data, folds * sizeof *s);
    sort_doubles(s, tmp, folds);
    q1 = quantile_sorted(s, folds, 0.25), q2 = quantile_sorted(s, folds, 0.5), q3 = quantile_sorted(s, folds, 0.75);
    {
      const double bx[4] = {x - 0.25, x + 0.25, x + 0.25, x - 0.25}, by[4] = {q1, q1, q3, q3};
      const double x0[3] = {x - 0.25, x, x}, y0[3] = {q2, q3, q1}, x1[3] = {x + 0.25, x, x}, y1[3] = {q2, s[folds - 1], s[0]};
      TRY(datamunge_plot_polygon(p, bx, 4, by, 4, with_alpha(c, 0.2), true));
      TRY(datamunge_plot_segments(p, x0, 3, y0, 3, x1, 3, y1, 3, c, 1.6));
    }
  }
  for (f = 0; f < folds; ++f) {
    const datamunge_plot_RGB grey = {156, 163, 175, 0.6};
    for (m = 0; m < nm; ++m) y[m] = scores[m].data[f];
    TRY(datamunge_plot_line(p, pos, nm, y, nm, tx(""), grey, 0.8));
  }
  for (m = 0; m < nm; ++m) {
    for (f = 0; f < folds; ++f) px[f] = pos[m];
    TRY(datamunge_plot_points(p, px, folds, scores[m].data, folds, tx(""), datamunge_plot_class_color(m), 3.5));
  }
  for (m = 0; m < nm; ++m) {
    double ms[2];
    mean_sd(scores[m].data, folds, ms);
    datamunge_text_append(&lb, names[m]);
    datamunge_text_appendf(&lb, " (%.3f)", ms[0]);
    ends[m] = lb.size;
  }
  if (lb.failed) TRY(no_memory());
  for (m = 0; m < nm; ++m) labels[m] = datamunge_text_n(lb.data + (m ? ends[m - 1] : 0), ends[m] - (m ? ends[m - 1] : 0));
  TRY(datamunge_plot_x_ticks(p, pos, nm, labels, nm));
  TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.6, (double)nm - 0.4));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Cross-validation scores by fold")));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, score_name));
done:
  datamunge_free(pos);
  datamunge_free(s);
  datamunge_free(tmp);
  datamunge_free(y);
  datamunge_free(px);
  datamunge_free(labels);
  datamunge_free(ends);
  datamunge_text_buffer_free(&lb);
  return st;
}

/* ------------------------------------------------------------------ hyperparameter grid */

/** @brief format_value(v[i], 4) labels into one buffer. */
static datamunge_status value_labels(const double* v, size_t n, int digits, char** store, datamunge_text* out) {
  size_t i;
  *store = alloc_array(n, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  if (!*store) return no_memory();
  for (i = 0; i < n; ++i) {
    char* b = *store + i * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE;
    out[i] = datamunge_text_n(b, datamunge_plot_format_value(v[i], digits, b, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE));
  }
  return DATAMUNGE_OK;
}

static datamunge_status outline(datamunge_plot_PlotBuilder* p, double cx, double cy, double h, datamunge_plot_RGB c, double w) {
  const double x0[4] = {cx - h, cx + h, cx + h, cx - h}, y0[4] = {cy - h, cy - h, cy + h, cy + h};
  const double x1[4] = {cx + h, cx + h, cx - h, cx - h}, y1[4] = {cy - h, cy + h, cy + h, cy - h};
  return datamunge_plot_segments(p, x0, 4, y0, 4, x1, 4, y1, 4, c, w);
}

datamunge_status datamunge_stats_plot_hyperparameter_grid(datamunge_plot_PlotBuilder* p, const double* xv, size_t nx,
                                                          const double* yv, size_t ny, const datamunge_cvec_f64* scores,
                                                          size_t nr, datamunge_text x_name, datamunge_text y_name,
                                                          bool lower) {
  if (strided(scores, nr)) return not_contiguous();
  datamunge_status st = DATAMUNGE_OK;
  size_t bi = 0, bj = 0, i, j, ties = 0;
  char *rs = NULL, *cs = NULL;
  datamunge_text *rows = NULL, *cols = NULL;
  double *flat = NULL, lo = 0.0, hi = 1.0, tol, best;
  datamunge_plot_RGB* pal = NULL;
  datamunge_plot_HeatmapOptions ho = datamunge_plot_HeatmapOptions_default();
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (nr != ny || ny == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hyperparameter_grid: one row per y value");
  for (i = 0; i < nr; ++i)
    if (scores[i].size != nx) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hyperparameter_grid: one column per x value");
  for (i = 0; i < nr; ++i)
    for (j = 0; j < nx; ++j)
      if (better(scores[i].data[j], scores[bi].data[bj], lower)) bi = i, bj = j;
  rows = alloc_array(ny, sizeof *rows);
  cols = alloc_array(nx, sizeof *cols);
  if (nx && nr > SIZE_MAX / nx) TRY(no_memory());
  flat = alloc_array(nr * nx, sizeof *flat);
  pal = alloc_array(256, sizeof *pal);
  if (!rows || !cols || !flat || !pal) TRY(no_memory());
  TRY(value_labels(yv, ny, 4, &rs, rows));
  TRY(value_labels(xv, nx, 4, &cs, cols));
  for (i = 0; i < nr; ++i) memcpy(flat + i * nx, scores[i].data, nx * sizeof *flat);
  TRY(datamunge_plot_viridis_colors(256, pal));
  if (lower)
    for (i = 0; i < 128; ++i) {
      const datamunge_plot_RGB t = pal[i];
      pal[i] = pal[255 - i], pal[255 - i] = t;
    }
  datamunge_plot_ColorScale_fit_range(flat, nr * nx, &lo, &hi);
  TRY(datamunge_plot_ColorScale_sequential(lo, hi, pal, 256, &ho.scale));
  ho.has_scale = true;
  ho.row_labels = rows, ho.n_row_labels = ny;
  ho.col_labels = cols, ho.n_col_labels = nx;
  ho.show_values = true;
  ho.digits = 3;
  ho.color_bar_label = tx("score");
  TRY(datamunge_plot_heatmap(p, scores, nr, &ho));
  if (nx == 0) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_hyperparameter_grid: one column per x value"));
  best = scores[bi].data[bj];
  tol = 1e-12 * (1.0 < fabs(best) ? fabs(best) : 1.0);
  for (i = 0; i < nr; ++i)
    for (j = 0; j < nx; ++j) {
      const datamunge_plot_RGB orange = {249, 115, 22, 1.0};
      if (!(fabs(scores[i].data[j] - best) <= tol)) continue;
      ++ties;
      if (i == bi && j == bj) continue;
      TRY(outline(p, (double)j, (double)(nr - 1 - i), 0.45, orange, 2.0));
    }
  TRY(outline(p, (double)bj, (double)(nr - 1 - bi), 0.5, kValid, 3.0));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Validation score over the hyperparameter grid")));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, x_name));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, y_name));
  datamunge_text_appendf(&sb, "best %s at ", fv(f1, best, 4));
  datamunge_text_append(&sb, x_name);
  datamunge_text_append(&sb, tx(" = "));
  datamunge_text_append(&sb, cols[bj]);
  datamunge_text_append(&sb, tx(", "));
  datamunge_text_append(&sb, y_name);
  datamunge_text_append(&sb, tx(" = "));
  datamunge_text_append(&sb, rows[bi]);
  if (ties > 1) datamunge_text_appendf(&sb, "; %zu cells tie", ties);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
done:
  datamunge_free(rs);
  datamunge_free(cs);
  datamunge_free(rows);
  datamunge_free(cols);
  datamunge_free(flat);
  datamunge_free(pal);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ search history, trials */

datamunge_status datamunge_stats_plot_search_history(datamunge_plot_PlotBuilder* p, const double* scores, size_t n, bool lower) {
  datamunge_status st = DATAMUNGE_OK;
  double *trial = NULL, *best = NULL;
  size_t t;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_search_history: no trials");
  trial = alloc_array(n, sizeof *trial);
  best = alloc_array(n, sizeof *best);
  if (!trial || !best) TRY(no_memory());
  for (t = 0; t < n; ++t) {
    trial[t] = (double)(t + 1);
    best[t] = t == 0 || better(scores[t], best[t - 1], lower) ? scores[t] : best[t - 1];
  }
  {
    const datamunge_plot_RGB light = {147, 197, 253, 1.0};
    TRY(datamunge_plot_points(p, trial, n, scores, n, tx("trial"), light, 3.5));
  }
  TRY(datamunge_plot_steps(p, trial, n, best, n, tx("best so far"), kValid, 2.2));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Search history")));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("Trial")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Score")));
done:
  datamunge_free(trial);
  datamunge_free(best);
  return st;
}

datamunge_status datamunge_stats_plot_trials_parallel(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* params,
                                                      size_t nt, const datamunge_text* names, size_t k,
                                                      const double* scores, size_t ns) {
  if (strided(params, nt)) return not_contiguous();
  const datamunge_plot_RGB label_grey = {75, 85, 99, 1.0};
  datamunge_status st = DATAMUNGE_OK;
  double *lo = NULL, *hi = NULL, *axes = NULL, *y = NULL, slo = 0.0, shi = 1.0;
  size_t *order = NULL, *tmp = NULL, t, j;
  datamunge_plot_RGB* pal = NULL;
  datamunge_plot_ColorScale scale;
  datamunge_text* labels = NULL;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (nt != ns || nt == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_trials_parallel: one score per trial");
  for (t = 0; t < nt; ++t)
    if (params[t].size != k) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_trials_parallel: one value per hyperparameter");
  lo = alloc_array(k + 1, sizeof *lo);
  hi = alloc_array(k + 1, sizeof *hi);
  axes = alloc_array(k + 1, sizeof *axes);
  y = alloc_array(k + 1, sizeof *y);
  order = alloc_array(nt, sizeof *order);
  tmp = alloc_array(nt, sizeof *tmp);
  pal = alloc_array(256, sizeof *pal);
  labels = alloc_array(k + 1, sizeof *labels);
  if (!lo || !hi || !axes || !y || !order || !tmp || !pal || !labels) TRY(no_memory());
  for (j = 0; j <= k; ++j) lo[j] = INFINITY, hi[j] = -INFINITY;
  for (t = 0; t < nt; ++t)
    for (j = 0; j <= k; ++j) {
      const double v = j < k ? params[t].data[j] : scores[t];
      lo[j] = v < lo[j] ? v : lo[j], hi[j] = hi[j] < v ? v : hi[j];
    }
  TRY(datamunge_plot_viridis_colors(256, pal));
  datamunge_plot_ColorScale_fit_range(scores, nt, &slo, &shi);
  TRY(datamunge_plot_ColorScale_sequential(slo, shi, pal, 256, &scale));
  for (t = 0; t < nt; ++t) order[t] = t;
  sort_by_key(order, tmp, nt, scores);
  for (j = 0; j <= k; ++j) axes[j] = (double)j;
  for (j = 0; j <= k; ++j) {
    const double x0[1] = {axes[j]}, y0[1] = {0}, y1[1] = {1};
    TRY(datamunge_plot_segments(p, x0, 1, y0, 1, x0, 1, y1, 1, kInk, 1.0));
  }
  for (t = 0; t < nt; ++t) {
    const size_t r = order[t];
    datamunge_plot_RGB c = kInk;
    for (j = 0; j <= k; ++j) {
      const double v = j < k ? params[r].data[j] : scores[r];
      y[j] = hi[j] > lo[j] ? (v - lo[j]) / (hi[j] - lo[j]) : 0.5;
    }
    TRY(datamunge_plot_ColorScale_color(&scale, scores[r], &c));
    TRY(datamunge_plot_line(p, axes, k + 1, y, k + 1, tx(""), with_alpha(c, 0.75), 1.4));
  }
  for (j = 0; j < k; ++j) labels[j] = names[j];
  labels[k] = tx("score");
  for (j = 0; j <= k; ++j) {
    TRY(datamunge_plot_text(p, axes[j], -0.06, tx(fv(f1, lo[j], 3)), label_grey, 10, 0.5));
    TRY(datamunge_plot_text(p, axes[j], 1.06, tx(fv(f1, hi[j], 3)), label_grey, 10, 0.5));
  }
  TRY(datamunge_plot_x_ticks(p, axes, k + 1, labels, k + 1));
  TRY(datamunge_plot_y_ticks(p, NULL, 0, NULL, 0));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.12, 1.12));
  datamunge_plot_settings(p)->show_grid = false;
  {
    datamunge_plot_ColorBarOptions cb = datamunge_plot_ColorBarOptions_default();
    cb.label = tx("score");
    TRY(datamunge_plot_add_color_bar(p, &scale, &cb));
  }
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Search trials in parallel coordinates")));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("")));
done:
  datamunge_free(lo);
  datamunge_free(hi);
  datamunge_free(axes);
  datamunge_free(y);
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(pal);
  datamunge_free(labels);
  return st;
}

/* ------------------------------------------------------------------ nested cross-validation */

void datamunge_stats_NestedCv_free(datamunge_stats_NestedCv* r) {
  if (!r) return;
  datamunge_free(r->outer_score);
  datamunge_free(r->selected);
  datamunge_free(r->inner_mean);
  datamunge_free(r->params);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_nested_cross_validation(size_t n, const double* params, size_t np,
                                                         datamunge_stats_ParamFitScore fit_score, void* user, size_t outer,
                                                         size_t inner, bool lower, uint64_t seed, datamunge_stats_NestedCv* out) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_NestedCv r;
  size_t *oidx = NULL, *ooff = NULL, *train = NULL, *iidx = NULL, *ioff = NULL, *rest = NULL, *te = NULL, *tr = NULL;
  size_t o, q, f, i;
  memset(&r, 0, sizeof r);
  if (np == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nested_cross_validation: need candidate values");
  if (outer < 2 || outer > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kfold_indices: need 2 <= k <= n");
  oidx = alloc_array(n, sizeof *oidx);
  ooff = alloc_array(outer + 1, sizeof *ooff);
  train = alloc_array(n, sizeof *train);
  iidx = alloc_array(n, sizeof *iidx);
  ioff = alloc_array(inner + 1 < inner ? SIZE_MAX : inner + 1, sizeof *ioff);
  rest = alloc_array(n, sizeof *rest);
  te = alloc_array(n, sizeof *te);
  tr = alloc_array(n, sizeof *tr);
  r.outer = outer, r.count = np;
  r.outer_score = alloc_array(outer, sizeof(double));
  r.selected = alloc_array(outer, sizeof(double));
  r.inner_mean = outer > SIZE_MAX / np ? NULL : alloc_array(outer * np, sizeof(double));
  r.params = alloc_array(np, sizeof(double));
  if (!oidx || !ooff || !train || !iidx || !ioff || !rest || !te || !tr || !r.outer_score || !r.selected || !r.inner_mean ||
      !r.params)
    TRY(no_memory());
  memcpy(r.params, params, np * sizeof *params);
  TRY(kfold(n, outer, seed, oidx, ooff));
  for (o = 0; o < outer; ++o) {
    const size_t* ofold = oidx + ooff[o];
    const size_t nof = ooff[o + 1] - ooff[o], ntr = complement(n, ofold, nof, train);
    double* means = r.inner_mean + o * np;
    size_t best = 0;
    double s[2] = {0, 0};
    TRY(kfold(ntr, inner, seed + 1 + o, iidx, ioff));
    for (q = 0; q < np; ++q) {
      double sum = 0;
      for (f = 0; f < inner; ++f) {
        const size_t* fold = iidx + ioff[f];
        const size_t nf = ioff[f + 1] - ioff[f], nr = complement(ntr, fold, nf, rest);
        double sc[2] = {0, 0};
        for (i = 0; i < nf; ++i) te[i] = train[fold[i]];
        for (i = 0; i < nr; ++i) tr[i] = train[rest[i]];
        TRY(fit_score(user, params[q], tr, nr, te, nf, sc));
        sum += sc[1];
      }
      means[q] = sum / (double)inner;
    }
    for (q = 1; q < np; ++q)
      if (better(means[q], means[best], lower)) best = q;
    r.selected[o] = params[best];
    TRY(fit_score(user, params[best], train, ntr, ofold, nof, s));
    r.outer_score[o] = s[1];
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_NestedCv_free(&r);
  datamunge_free(oidx);
  datamunge_free(ooff);
  datamunge_free(train);
  datamunge_free(iidx);
  datamunge_free(ioff);
  datamunge_free(rest);
  datamunge_free(te);
  datamunge_free(tr);
  return st;
}

datamunge_status datamunge_stats_plot_nested_cv(datamunge_plot_PlotBuilder* left, datamunge_plot_PlotBuilder* right,
                                                const datamunge_stats_NestedCvView* r, datamunge_text param_name, bool log_x) {
  if (strided(&r->outer_score, 1) || strided(&r->selected, 1) || strided(&r->params, 1) || strided(r->inner_mean, r->n_inner_mean)) return not_contiguous();
  const size_t outer = r->outer_score.size, np = r->params.size;
  datamunge_status st = DATAMUNGE_OK;
  double *fold = NULL, ms[2], se, span = 0, *x = NULL;
  datamunge_plot_RGB* cols = NULL;
  datamunge_text_buffer sb = {0}, tick = {0};
  datamunge_text* labels = NULL;
  size_t *ends = NULL, o;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (r->selected.size < outer || r->n_inner_mean < outer)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_nested_cv: one selected value and inner curve per outer fold, each among the params");
  fold = alloc_array(outer, sizeof *fold);
  cols = alloc_array(outer, sizeof *cols);
  labels = alloc_array(outer, sizeof *labels);
  ends = alloc_array(outer, sizeof *ends);
  x = alloc_array(np, sizeof *x);
  if (!fold || !cols || !labels || !ends || !x) TRY(no_memory());
  for (o = 0; o < outer; ++o) fold[o] = (double)(o + 1);
  mean_sd(r->outer_score.data, outer, ms);
  se = ms[1] / sqrt((double)outer);
  {
    const double rx[2] = {0.5, (double)outer + 0.5}, rl[2] = {ms[0] - se, ms[0] - se}, rh[2] = {ms[0] + se, ms[0] + se};
    const datamunge_plot_RGB band_c = {220, 38, 38, 0.15};
    TRY(datamunge_plot_ribbon(left, rx, 2, rl, 2, rh, 2, band_c));
  }
  TRY(datamunge_plot_abline(left, ms[0], 0.0, kValid, 1.5));
  for (o = 0; o < outer; ++o) cols[o] = datamunge_plot_class_color(o);
  TRY(datamunge_plot_points_colored(left, fold, outer, r->outer_score.data, outer, cols, outer, 6.0));
  for (o = 0; o < outer; ++o) {
    const double d = fabs(r->outer_score.data[o] - ms[0]);
    span = span < d ? d : span;
  }
  for (o = 0; o < outer; ++o) {
    const datamunge_plot_RGB c = {55, 65, 81, 1.0};
    sb_clear(&sb);
    datamunge_text_append(&sb, param_name);
    datamunge_text_appendf(&sb, " = %s", fv(f1, r->selected.data[o], 4));
    if (sb.failed) TRY(no_memory());
    TRY(datamunge_plot_text(left, fold[o], r->outer_score.data[o] + 0.25 * (span < 1e-9 ? 1e-9 : span), sb_text(&sb), c, 10,
                            0.5));
  }
  for (o = 0; o < outer; ++o) {
    datamunge_text_appendf(&tick, "fold %d", (int)fold[o]);
    ends[o] = tick.size;
  }
  if (tick.failed) TRY(no_memory());
  for (o = 0; o < outer; ++o) labels[o] = datamunge_text_n(tick.data + (o ? ends[o - 1] : 0), ends[o] - (o ? ends[o - 1] : 0));
  TRY(datamunge_plot_x_ticks(left, fold, outer, labels, outer));
  TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(left), 0.5, (double)outer + 0.5));
  TRY(set_text(left, DATAMUNGE_PLOT_TITLE, tx("Outer-fold scores")));
  sb_clear(&sb);
  datamunge_text_appendf(&sb, "mean %s \xc2\xb1 %s (SE)", fv(f1, ms[0], 4), fv(f2, se, 3));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(left, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(left, DATAMUNGE_PLOT_X_LABEL, tx("")));
  TRY(set_text(left, DATAMUNGE_PLOT_Y_LABEL, tx("Outer test score")));
  TRY(axis_values(r->params.data, np, log_x, x));
  for (o = 0; o < outer; ++o) {
    const datamunge_plot_RGB c = datamunge_plot_class_color(o);
    const datamunge_cvec_f64 im = r->inner_mean[o];
    size_t k = 0;
    TRY(datamunge_plot_line(right, x, np, im.data, im.size, tx(""), with_alpha(c, 0.8), 1.6));
    while (k < np && !(r->params.data[k] == r->selected.data[o])) ++k;
    if (k == np || k >= im.size)
      TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                          "plot_nested_cv: one selected value and inner curve per outer fold, each among the params"));
    TRY(datamunge_plot_points(right, &x[k], 1, &im.data[k], 1, tx(""), c, 6.0));
  }
  TRY(set_text(right, DATAMUNGE_PLOT_TITLE, tx("Inner cross-validation per outer fold")));
  TRY(set_text(right, DATAMUNGE_PLOT_X_LABEL, param_name));
  TRY(set_text(right, DATAMUNGE_PLOT_Y_LABEL, tx("Inner CV score")));
  if (log_x) TRY(log_ticks(right, r->params.data, np));
done:
  datamunge_free(fold);
  datamunge_free(cols);
  datamunge_free(labels);
  datamunge_free(ends);
  datamunge_free(x);
  datamunge_text_buffer_free(&sb);
  datamunge_text_buffer_free(&tick);
  return st;
}

/* ------------------------------------------------------------------ corrected comparison */

datamunge_status datamunge_stats_corrected_comparison(const double* a, size_t na, const double* b, size_t nb, double ratio,
                                                      double level, datamunge_stats_ModelComparison* out) {
  datamunge_stats_ModelComparison c;
  double *d, ms[2], J, t = 0;
  size_t k;
  datamunge_status st;
  if (na != nb || na < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "corrected_comparison: need at least two paired folds");
  d = alloc_array(na, sizeof *d);
  if (!d) return no_memory();
  for (k = 0; k < na; ++k) d[k] = a[k] - b[k];
  mean_sd(d, na, ms);
  datamunge_free(d);
  J = (double)na;
  c.mean_difference = ms[0];
  c.standard_error = sqrt((1 / J + ratio) * ms[1] * ms[1]);
  st = datamunge_random_student_t_quantile(0.5 + level / 2, J - 1, &t);
  if (st != DATAMUNGE_OK) return st;
  c.lower = ms[0] - t * c.standard_error, c.upper = ms[0] + t * c.standard_error;
  if (c.standard_error > 0) {
    const double stat = fabs(ms[0]) / c.standard_error;
    double cdf = 0;
    st = datamunge_random_student_t_cdf(stat, J - 1, &cdf);
    if (st != DATAMUNGE_OK) return st;
    c.p_value = 2 * (1 - cdf);
  } else {
    c.p_value = ms[0] == 0 ? 1.0 : 0.0;
  }
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_model_comparison(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* scores, size_t nm,
                                                       const datamunge_text* names, size_t n_names, size_t reference,
                                                       double ratio) {
  if (strided(scores, nm)) return not_contiguous();
  datamunge_status st = DATAMUNGE_OK;
  double *ys = NULL, y = 0;
  datamunge_text* labels = NULL;
  datamunge_text_buffer lb = {0}, xl = {0};
  size_t *ends = NULL, m, nl = 0;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (nm != n_names || reference >= nm)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_model_comparison: bad names or reference");
  ys = alloc_array(nm, sizeof *ys);
  labels = alloc_array(nm, sizeof *labels);
  ends = alloc_array(nm, sizeof *ends);
  if (!ys || !labels || !ends) TRY(no_memory());
  for (m = 0; m < nm; ++m) {
    datamunge_stats_ModelComparison c;
    datamunge_plot_RGB col;
    if (m == reference) continue;
    TRY(datamunge_stats_corrected_comparison(scores[m].data, scores[m].size, scores[reference].data, scores[reference].size,
                                             ratio, 0.95, &c));
    if (c.lower > 0) col.r = 22, col.g = 163, col.b = 74, col.alpha = 1.0;
    else col = c.upper < 0 ? kValid : kGrey;
    TRY(datamunge_plot_segments(p, &c.lower, 1, &y, 1, &c.upper, 1, &y, 1, col, 3.0));
    TRY(datamunge_plot_points(p, &c.mean_difference, 1, &y, 1, tx(""), col, 5.5));
    ys[nl] = y;
    datamunge_text_append(&lb, names[m]);
    datamunge_text_appendf(&lb, " (p = %s)", fv(f1, c.p_value, 3));
    ends[nl++] = lb.size;
    y -= 1;
  }
  if (lb.failed) TRY(no_memory());
  for (m = 0; m < nl; ++m) labels[m] = datamunge_text_n(lb.data + (m ? ends[m - 1] : 0), ends[m] - (m ? ends[m - 1] : 0));
  TRY(datamunge_plot_abline_v(p, 0.0, kInk, 1.0));
  TRY(datamunge_plot_y_ticks(p, ys, nl, labels, nl));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), y + 0.4, 0.6));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Corrected paired comparison (95%)")));
  datamunge_text_append(&xl, tx("Score difference from "));
  datamunge_text_append(&xl, names[reference]);
  if (xl.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, sb_text(&xl)));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("")));
done:
  datamunge_free(ys);
  datamunge_free(labels);
  datamunge_free(ends);
  datamunge_text_buffer_free(&lb);
  datamunge_text_buffer_free(&xl);
  return st;
}

/* ------------------------------------------------------------------ bootstrap, permutation */

datamunge_status datamunge_stats_plot_bootstrap(datamunge_plot_PlotBuilder* p, const datamunge_stats_BootstrapPlotView* r,
                                                datamunge_text statistic_name) {
  static const char* const kNames[5] = {"percentile", "basic", "normal", "BCa", "studentized"};
  const double* rows[5];
  const datamunge_plot_RGB light = {191, 219, 254, 1.0};
  datamunge_status st = DATAMUNGE_OK;
  datamunge_text_buffer lb = {0}, sb = {0};
  datamunge_text labels[5];
  datamunge_plot_RGB colors[5];
  size_t ends[5], nr, k, bins;
  double peak = 0, step;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f3[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (r->n_replicates == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bootstrap: no replicates");
  bins = (size_t)sqrt((double)r->n_replicates);
  bins = bins < 5 ? 5 : bins;
  bins = 50 < bins ? 50 : bins;
  TRY(histogram_bars(p, r->replicates, r->n_replicates, bins, light, NULL, light, &peak));
  rows[0] = r->percentile, rows[1] = r->basic, rows[2] = r->normal, rows[3] = r->bca, rows[4] = r->studentized;
  nr = r->has_studentized ? 5 : 4;
  step = 0.09 * peak;
  for (k = 0; k < nr; ++k) {
    const double y = peak * 1.08 + step * (double)k, lo = rows[k][0], hi = rows[k][1];
    const double x0[3] = {lo, lo, hi}, y0[3] = {y, y - step * 0.25, y - step * 0.25};
    const double x1[3] = {hi, lo, hi}, y1[3] = {y, y + step * 0.25, y + step * 0.25};
    TRY(datamunge_plot_segments(p, x0, 3, y0, 3, x1, 3, y1, 3, datamunge_plot_class_color(k), 2.2));
  }
  TRY(datamunge_plot_abline_v(p, r->estimate, kInk, 1.5));
  for (k = 0; k < nr; ++k) {
    datamunge_text_appendf(&lb, "%s: [%s, %s]", kNames[k], fv(f1, rows[k][0], 4), fv(f2, rows[k][1], 4));
    ends[k] = lb.size;
    colors[k] = datamunge_plot_class_color(k);
  }
  if (lb.failed) TRY(no_memory());
  for (k = 0; k < nr; ++k) labels[k] = datamunge_text_n(lb.data + (k ? ends[k - 1] : 0), ends[k] - (k ? ends[k - 1] : 0));
  TRY(datamunge_plot_legend(p, labels, nr, colors, nr));
  datamunge_text_appendf(&sb, "Bootstrap distribution (B = %zu)", r->n_replicates);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, sb_text(&sb)));
  sb_clear(&sb);
  datamunge_text_appendf(&sb, "estimate %s, bias %s, SE %s, %.0f%% intervals", fv(f1, r->estimate, 4), fv(f2, r->bias, 3),
                         fv(f3, r->standard_error, 3), 100 * r->confidence_level);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, statistic_name));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Replicates")));
done:
  datamunge_text_buffer_free(&lb);
  datamunge_text_buffer_free(&sb);
  return st;
}

datamunge_status datamunge_stats_plot_permutation_null(datamunge_plot_PlotBuilder* p, const double* null_distribution, size_t n,
                                                       double obs, double centre, double p_value,
                                                       datamunge_stats_Alternative alternative, datamunge_text statistic_name) {
  const datamunge_plot_RGB light = {191, 219, 254, 1.0}, red = {248, 113, 113, 1.0};
  datamunge_status st = DATAMUNGE_OK;
  shade_rule rule;
  size_t bins;
  double peak = 0;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_permutation_null: empty null distribution");
  rule.active = true, rule.alternative = alternative, rule.observed = obs, rule.centre = centre;
  bins = (size_t)sqrt((double)n);
  bins = bins < 10 ? 10 : bins;
  bins = 60 < bins ? 60 : bins;
  TRY(histogram_bars(p, null_distribution, n, bins, light, &rule, with_alpha(red, 0.9), &peak));
  TRY(datamunge_plot_abline_v(p, obs, kInk, 2.0));
  if (alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED) TRY(datamunge_plot_abline_v(p, 2 * centre - obs, with_alpha(kInk, 0.4), 1.2));
  {
    const datamunge_text labels[3] = {LIT("null distribution"), LIT("at least as extreme"), LIT("observed")};
    const datamunge_plot_RGB cols[3] = {light, red, kInk};
    TRY(datamunge_plot_legend(p, labels, 3, cols, 3));
  }
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Permutation null distribution")));
  datamunge_text_appendf(&sb, "observed %s, p = %s from %zu permutations", fv(f1, obs, 4), fv(f2, p_value, 3), n);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, statistic_name));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Permutations")));
done:
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ jackknife-after-bootstrap */

void datamunge_stats_JackAfterBoot_free(datamunge_stats_JackAfterBoot* r) {
  if (!r) return;
  datamunge_free(r->probabilities);
  datamunge_free(r->influence);
  datamunge_free(r->quantiles);
  datamunge_free(r->overall);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_jackknife_after_bootstrap(const double* data, size_t n,
                                                           datamunge_stats_SampleStatisticFn statistic, void* user,
                                                           size_t resamples, uint64_t seed, const double* probs, size_t np,
                                                           datamunge_stats_JackAfterBoot* out) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_JackAfterBoot r;
  double theta = 0, *reps = NULL, *sample = NULL, *jack = NULL, *rest = NULL, *sorted = NULL, *tmp = NULL, jbar, ss = 0, sd;
  unsigned char* uses = NULL;
  size_t b, i, k, q;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source src;
  memset(&r, 0, sizeof r);
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife_after_bootstrap: need at least three observations");
  if (resamples == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife_after_bootstrap: need at least one resample");
  if (resamples > SIZE_MAX / n || np > SIZE_MAX / n) return no_memory();
  reps = alloc_array(resamples, sizeof *reps);
  uses = alloc_array(resamples * n, 1);
  sample = alloc_array(n, sizeof *sample);
  jack = alloc_array(n, sizeof *jack);
  rest = alloc_array(n, sizeof *rest);
  sorted = alloc_array(resamples, sizeof *sorted);
  tmp = alloc_array(resamples, sizeof *tmp);
  r.count = np, r.n = n;
  r.probabilities = alloc_array(np, sizeof(double));
  r.influence = alloc_array(n, sizeof(double));
  r.quantiles = alloc_array(np * n, sizeof(double));
  r.overall = alloc_array(np, sizeof(double));
  if (!reps || !uses || !sample || !jack || !rest || !sorted || !tmp || !r.probabilities || !r.influence || !r.quantiles ||
      !r.overall)
    TRY(no_memory());
  TRY(statistic(user, data, n, &theta));
  memset(uses, 0, resamples * n);
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  src = datamunge_random_MersenneTwister64_source(&engine);
  for (b = 0; b < resamples; ++b) {
    double v = 0;
    for (i = 0; i < n; ++i) {
      uint64_t j = 0;
      TRY(datamunge_random_uniform_u64(&src, 0, (uint64_t)(n - 1), &j));
      sample[i] = data[j], uses[b * n + j] = 1;
    }
    TRY(statistic(user, sample, n, &v));
    reps[b] = v - theta;
  }
  for (i = 0; i < n; ++i) {
    size_t c = 0;
    for (k = 0; k < n; ++k)
      if (k != i) rest[c++] = data[k];
    TRY(statistic(user, rest, c, &jack[i]));
  }
  {
    double s = 0.0;
    for (i = 0; i < n; ++i) s = s + jack[i];
    jbar = s / (double)n;
  }
  for (i = 0; i < n; ++i) r.influence[i] = (double)(n - 1) * (jbar - jack[i]), ss += r.influence[i] * r.influence[i];
  sd = sqrt(ss / (double)(n - 1));
  memcpy(r.probabilities, probs, np * sizeof *probs);
  for (i = 0; i < n; ++i) r.influence[i] = sd > 0 ? r.influence[i] / sd : 0.0;
  memcpy(sorted, reps, resamples * sizeof *reps);
  sort_doubles(sorted, tmp, resamples);
  for (q = 0; q < np * n; ++q) r.quantiles[q] = NAN;
  for (q = 0; q < np; ++q) r.overall[q] = quantile_sorted(sorted, resamples, probs[q]);
  for (i = 0; i < n; ++i) {
    size_t c = 0;
    for (b = 0; b < resamples; ++b)
      if (!uses[b * n + i]) sorted[c++] = reps[b];
    if (c < 2) continue;
    sort_doubles(sorted, tmp, c);
    for (q = 0; q < np; ++q) r.quantiles[q * n + i] = quantile_sorted(sorted, c, probs[q]);
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_JackAfterBoot_free(&r);
  datamunge_free(reps);
  datamunge_free(uses);
  datamunge_free(sample);
  datamunge_free(jack);
  datamunge_free(rest);
  datamunge_free(sorted);
  datamunge_free(tmp);
  return st;
}

datamunge_status datamunge_stats_plot_jackknife_after_bootstrap(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_stats_JackAfterBootView* r) {
  if (strided(&r->probabilities, 1) || strided(&r->influence, 1) || strided(&r->overall, 1) || strided(r->quantiles, r->n_quantiles)) return not_contiguous();
  const size_t n = r->influence.size, np = r->probabilities.size;
  const datamunge_plot_RGB blue = {37, 99, 235, 1.0}, grey = {156, 163, 175, 1.0}, label_grey = {75, 85, 99, 1.0};
  datamunge_status st = DATAMUNGE_OK;
  size_t *order = NULL, *tmp = NULL, q, t, c;
  double *x = NULL, *y = NULL, ymin = INFINITY, span;
  datamunge_text_buffer lv = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], num[32];
  if (r->n_quantiles < np || r->overall.size < np)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_jackknife_after_bootstrap: one quantile row and overall value per "
                                                       "level, one entry per observation");
  for (q = 0; q < np; ++q)
    if (r->quantiles[q].size < n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_jackknife_after_bootstrap: one quantile row and overall value "
                                                         "per level, one entry per observation");
  order = alloc_array(n, sizeof *order);
  tmp = alloc_array(n, sizeof *tmp);
  x = alloc_array(n, sizeof *x);
  y = alloc_array(n, sizeof *y);
  if (!order || !tmp || !x || !y) TRY(no_memory());
  for (t = 0; t < n; ++t) order[t] = t;
  sort_by_key(order, tmp, n, r->influence.data);
  for (q = 0; q < np; ++q) {
    const double* qr = r->quantiles[q].data;
    bool median;
    datamunge_plot_RGB col;
    c = 0;
    for (t = 0; t < n; ++t) {
      const size_t i = order[t];
      if (isfinite(qr[i])) {
        x[c] = r->influence.data[i], y[c] = qr[i];
        ymin = y[c] < ymin ? y[c] : ymin;
        ++c;
      }
    }
    median = fabs(r->probabilities.data[q] - 0.5) < 1e-12;
    col = median ? kValid : blue;
    TRY(datamunge_plot_abline(p, r->overall.data[q], 0.0, grey, 0.8));
    TRY(datamunge_plot_line(p, x, c, y, c, tx(""), col, median ? 2.0 : 1.3));
    TRY(datamunge_plot_points(p, x, c, y, c, tx(""), col, 2.5));
  }
  span = fabs(ymin) * 0.15 + 1e-9;
  for (t = 0; t < n; ++t) {
    const size_t i = order[t];
    if (fabs(r->influence.data[i]) > 1) {
      const int len = datamunge_text_snprintf(num, sizeof num, "%zu", i + 1);
      TRY(datamunge_plot_text(p, r->influence.data[i], ymin - span, datamunge_text_n(num, (size_t)len), label_grey, 10, 0.5));
    }
  }
  datamunge_text_append(&lv, tx("quantiles ("));
  for (q = 0; q < np; ++q) datamunge_text_appendf(&lv, "%s%s", q ? ", " : "", fv(f1, 100 * r->probabilities.data[q], 3));
  datamunge_text_append(&lv, tx("%) of the centred replicates omitting each observation"));
  if (lv.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Jackknife-after-bootstrap")));
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&lv)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("Standardized jackknife influence")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Replicate \xe2\x88\x92 estimate")));
done:
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_text_buffer_free(&lv);
  return st;
}

/* ------------------------------------------------------------------ stability path */

datamunge_status datamunge_stats_plot_stability_path(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 freq, const double* levels,
                                                     size_t nl, const double* maxf, size_t nmax, const datamunge_text* names,
                                                     size_t n_names, double threshold, bool log_x) {
  const size_t pf = freq.cols;
  datamunge_status st = DATAMUNGE_OK;
  size_t *order = NULL, *tmp = NULL, *ends = NULL, k, f, shown = 0;
  double *lv = NULL, *x = NULL, *y = NULL;
  datamunge_text* labels = NULL;
  datamunge_plot_RGB* colors = NULL;
  datamunge_text_buffer lb = {0}, sb = {0};
  int pass;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (n_names != 0 && n_names != pf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_stability_path: one name per feature");
  if (nmax < pf || (pf && freq.rows < nl))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_stability_path: one frequency row per level and one maximum per feature");
  order = alloc_array(nl, sizeof *order);
  tmp = alloc_array(nl, sizeof *tmp);
  lv = alloc_array(nl, sizeof *lv);
  x = alloc_array(nl, sizeof *x);
  y = alloc_array(nl, sizeof *y);
  labels = alloc_array(pf, sizeof *labels);
  colors = alloc_array(pf, sizeof *colors);
  ends = alloc_array(pf, sizeof *ends);
  if (!order || !tmp || !lv || !x || !y || !labels || !colors || !ends) TRY(no_memory());
  for (k = 0; k < nl; ++k) order[k] = k;
  sort_by_key(order, tmp, nl, levels);
  for (k = 0; k < nl; ++k) lv[k] = levels[order[k]];
  TRY(axis_values(lv, nl, log_x, x));
  for (pass = 0; pass < 2; ++pass)
    for (f = 0; f < pf; ++f) {
      const bool stable = maxf[f] >= threshold;
      if (stable != (pass == 1)) continue;
      for (k = 0; k < nl; ++k) y[k] = datamunge_cmat_f64_get(freq, order[k], f);
      if (stable) {
        const datamunge_plot_RGB c = datamunge_plot_class_color(shown);
        TRY(datamunge_plot_line(p, x, nl, y, nl, tx(""), c, 2.2));
        if (n_names == 0) datamunge_text_appendf(&lb, "x%zu", f + 1);
        else datamunge_text_append(&lb, names[f]);
        ends[shown] = lb.size;
        colors[shown++] = c;
      } else {
        const datamunge_plot_RGB g = {156, 163, 175, 0.7};
        TRY(datamunge_plot_line(p, x, nl, y, nl, tx(""), g, 1.0));
      }
    }
  if (lb.failed) TRY(no_memory());
  for (k = 0; k < shown; ++k) labels[k] = datamunge_text_n(lb.data + (k ? ends[k - 1] : 0), ends[k] - (k ? ends[k - 1] : 0));
  TRY(datamunge_plot_abline(p, threshold, 0.0, kInk, 1.2));
  if (shown) TRY(datamunge_plot_legend(p, labels, shown, colors, shown));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1.02));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Stability-selection path")));
  datamunge_text_appendf(&sb, "%zu of %zu features reach the threshold %s", shown, pf, fv(f1, threshold, 3));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("Regularization level")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Selection probability")));
  if (log_x) TRY(log_ticks(p, lv, nl));
done:
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(lv);
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(labels);
  datamunge_free(colors);
  datamunge_free(ends);
  datamunge_text_buffer_free(&lb);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ bias-variance */

void datamunge_stats_BiasVariance_free(datamunge_stats_BiasVariance* r) {
  if (!r) return;
  datamunge_free(r->bias2);
  datamunge_free(r->variance);
  datamunge_free(r->error);
  memset(r, 0, sizeof *r);
}

datamunge_status datamunge_stats_bias_variance(const double* truth, size_t nt, const datamunge_cvec_f64* preds,
                                               const size_t* counts, size_t nc, double noise, datamunge_stats_BiasVariance* out) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_BiasVariance r;
  const double m = (double)nt;
  size_t c, i, at = 0, k;
  memset(&r, 0, sizeof r);
  r.noise = noise;
  if (nt == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_variance: no test points");
  r.count = nc;
  r.bias2 = alloc_array(nc, sizeof(double));
  r.variance = alloc_array(nc, sizeof(double));
  r.error = alloc_array(nc, sizeof(double));
  if (!r.bias2 || !r.variance || !r.error) TRY(no_memory());
  for (c = 0; c < nc; ++c) {
    const datamunge_cvec_f64* reps = preds + at;
    const size_t R = counts[c];
    double b2 = 0, var = 0;
    at += R;
    if (R < 2) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_variance: need at least two replicates per complexity"));
    for (k = 0; k < R; ++k)
      if (reps[k].size != nt) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bias_variance: one prediction per test point"));
    if (strided(reps, R)) TRY(not_contiguous());
    for (i = 0; i < nt; ++i) {
      double mean = 0, v = 0;
      for (k = 0; k < R; ++k) mean += reps[k].data[i] / (double)R;
      for (k = 0; k < R; ++k) v += (reps[k].data[i] - mean) * (reps[k].data[i] - mean) / (double)R;
      b2 += (mean - truth[i]) * (mean - truth[i]) / m, var += v / m;
    }
    r.bias2[c] = b2, r.variance[c] = var, r.error[c] = b2 + var + noise;
  }
  *out = r;
  memset(&r, 0, sizeof r);
done:
  datamunge_stats_BiasVariance_free(&r);
  return st;
}

datamunge_status datamunge_stats_plot_bias_variance(datamunge_plot_PlotBuilder* p, const double* cx, size_t n,
                                                    datamunge_cvec_f64 bias2, datamunge_cvec_f64 variance,
                                                    datamunge_cvec_f64 error, double noise, datamunge_text name) {
  if (strided(&bias2, 1) || strided(&variance, 1) || strided(&error, 1)) return not_contiguous();
  datamunge_status st = DATAMUNGE_OK;
  double* nv = NULL;
  size_t best = 0, i;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (n != error.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_bias_variance: one complexity per entry");
  nv = alloc_array(n, sizeof *nv);
  if (!nv) TRY(no_memory());
  for (i = 0; i < n; ++i) nv[i] = noise;
  TRY(datamunge_plot_line(p, cx, n, bias2.data, bias2.size, tx("squared bias"), datamunge_plot_class_color(0), 2.0));
  TRY(datamunge_plot_line(p, cx, n, variance.data, variance.size, tx("variance"), datamunge_plot_class_color(3), 2.0));
  TRY(datamunge_plot_line(p, cx, n, nv, n, tx("noise"), kGrey, 1.2));
  TRY(datamunge_plot_line(p, cx, n, error.data, error.size, tx("expected error"), kInk, 2.6));
  for (i = 1; i < n; ++i)
    if (error.data[i] < error.data[best]) best = i;
  TRY(datamunge_plot_abline_v(p, cx[best], kValid, 1.0));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Bias\xe2\x80\x93variance decomposition")));
  datamunge_text_appendf(&sb, "smallest expected error %s at ", fv(f1, error.data[best], 4));
  datamunge_text_append(&sb, name);
  datamunge_text_appendf(&sb, " = %s", fv(f2, cx[best], 4));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, name));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("Squared error")));
done:
  datamunge_free(nv);
  datamunge_text_buffer_free(&sb);
  return st;
}
