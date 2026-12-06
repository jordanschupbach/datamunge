/** @file attention_plots.c
 *  @brief Attention heatmaps and patch maps (see attention_plots.h).
 */
#include <datamunge/plot/attention_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief Reports an invalid shape, label count, or weight. */
static datamunge_status bad(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }
/** @brief Reports allocation or formatting failure. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Computes the mean entropy of renormalized nonzero rows. */
static datamunge_status entropy(const double* w, size_t n, size_t keys, double* out) {
  double total = 0;
  size_t rows = 0;
  if (keys == 0 || n == 0 || n % keys != 0) return bad("attention_entropy: weights must be rows of keys");
  for (size_t r = 0; r < n / keys; ++r) {
    double s = 0, h = 0;
    for (size_t k = 0; k < keys; ++k) {
      const double v = w[r * keys + k];
      if (!(v >= 0) || !isfinite(v)) return bad("attention_entropy: weights must be nonnegative and finite");
      s += v;
    }
    if (s == 0) continue;
    for (size_t k = 0; k < keys; ++k) {
      const double p = w[r * keys + k] / s;
      if (p > 0) h -= p * log2(p);
    }
    total += h, ++rows;
  }
  *out = rows ? total / (double)rows : 0.0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_attention_entropy(const double* weights, size_t n, size_t keys, double* out) {
  return entropy(weights, n, keys, out);
}

/** @brief Largest element (first of equals, as std::max_element). */
static double max_of(const double* v, size_t n) {
  double m = v[0];
  for (size_t i = 1; i < n; ++i)
    if (m < v[i]) m = v[i];
  return m;
}

/** @brief The given labels, or "0", "1", ... written into @p digits (room for 21 bytes each). */
static void index_labels(size_t n, char* digits, datamunge_text* out) {
  for (size_t i = 0; i < n; ++i) {
    char* s = digits + 21 * i;
    const int len = snprintf(s, 21, "%zu", i);
    out[i] = datamunge_text_n(s, (size_t)len);
  }
}

/** @brief Draws heatmaps on the same scale and labels the final panel's color bar. */
static datamunge_status draw_heads(const datamunge_plot_AttentionHead* heads, size_t n, size_t Q, size_t K,
                                   const datamunge_text* rl, const datamunge_text* cl, double top,
                                   datamunge_plot_PlotBuilder* panels, datamunge_cvec_f64* rows,
                                   datamunge_plot_RGB* palette) {
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  datamunge_plot_ColorScale scale;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(0.0, top, NULL, 0, &scale));
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, palette));
  scale.palette = palette;
  scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  o.row_labels = rl;
  o.n_row_labels = Q;
  o.col_labels = cl;
  o.n_col_labels = K;
  o.has_scale = true;
  o.scale = scale;
  o.color_bar_label = datamunge_text_of("weight");
  o.cell_border.r = 255, o.cell_border.g = 255, o.cell_border.b = 255, o.cell_border.alpha = 0.0;
  for (size_t i = 0; i < n; ++i) {
    datamunge_plot_PlotBuilder* p = &panels[i];
    char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], sub[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 64];
    double h = 0;
    size_t len;
    int sl;
    for (size_t q = 0; q < Q; ++q) {
      rows[q].data = heads[i].weights + q * K;
      rows[q].size = K;
      rows[q].stride = 1;
    }
    o.color_bar = i + 1 == n;
    DATAMUNGE_TRY(datamunge_plot_heatmap(p, rows, Q, &o));
    DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, heads[i].title));
    DATAMUNGE_TRY(entropy(heads[i].weights, heads[i].n_weights, K, &h));
    len = datamunge_plot_format_value(max_of(heads[i].weights, heads[i].n_weights), 3, value, sizeof value);
    /* Match the legacy fixed-precision std::format even when the caller changed rounding. */
    const int rounding = fegetround();
    const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
    sl = datamunge_text_snprintf(sub, sizeof sub, "entropy %.2f bits; max %.*s", h, (int)len, value);
    if (restore) (void)fesetround(rounding);
    if (sl < 0 || (size_t)sl >= sizeof sub) return no_memory();
    DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(sub, (size_t)sl)));
    DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("key")));
    DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("query")));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_attention_heads(const datamunge_plot_AttentionHead* heads, size_t n, size_t Q,
                                               size_t K, const datamunge_plot_AttentionHeadsOptions* options,
                                               datamunge_plot_PlotBuilder* panels, size_t* rows, size_t* cols) {
  datamunge_plot_AttentionHeadsOptions defaults;
  const datamunge_text *rl, *cl;
  datamunge_text* labels = NULL;
  char* digits = NULL;
  datamunge_cvec_f64* views = NULL;
  datamunge_plot_RGB* palette = NULL;
  size_t per_row, need = 0;
  double top = 0;
  datamunge_status st;
  if (!options) {
    memset(&defaults, 0, sizeof defaults);
    options = &defaults;
  }
  if (n == 0 || Q == 0 || K == 0) return bad("plot_attention_heads: need heads, queries and keys");
  if (options->n_query_labels != 0 && options->n_query_labels != Q) return bad("plot_attention_heads: one label per query");
  if (options->n_key_labels != 0 && options->n_key_labels != K) return bad("plot_attention_heads: one label per key");
  for (size_t i = 0; i < n; ++i) {
    double h, m;
    if (Q > SIZE_MAX / K || heads[i].n_weights != Q * K)
      return bad("plot_attention_heads: each head needs queries \xC3\x97 keys weights");
    DATAMUNGE_TRY(entropy(heads[i].weights, heads[i].n_weights, K, &h)); /* validates */
    m = max_of(heads[i].weights, heads[i].n_weights);
    top = top < m ? m : top;
  }
  if (top == 0) top = 1;
  if (options->n_query_labels == 0) need += Q;
  if (options->n_key_labels == 0) need += K;
  if (need) {
    labels = (datamunge_text*)datamunge_alloc(need * sizeof *labels);
    digits = (char*)datamunge_alloc(need * 21);
  }
  views = (datamunge_cvec_f64*)datamunge_alloc(Q * sizeof *views);
  palette = (datamunge_plot_RGB*)datamunge_alloc(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE * sizeof *palette);
  if ((need && (!labels || !digits)) || !views || !palette) {
    st = no_memory();
  } else {
    size_t used = 0;
    if (options->n_query_labels == 0) {
      index_labels(Q, digits, labels);
      rl = labels;
      used = Q;
    } else {
      rl = options->query_labels;
    }
    if (options->n_key_labels == 0) {
      index_labels(K, digits + 21 * used, labels + used);
      cl = labels + used;
    } else {
      cl = options->key_labels;
    }
    per_row = options->columns ? options->columns : n;
    *rows = n / per_row + (n % per_row != 0);
    *cols = per_row;
    st = draw_heads(heads, n, Q, K, rl, cl, top, panels, views, palette);
  }
  datamunge_free(labels);
  datamunge_free(digits);
  datamunge_free(views);
  datamunge_free(palette);
  return st;
}

datamunge_status datamunge_plot_expand_patch_map(const double* v, size_t n, size_t gr, size_t gc, size_t H, size_t W,
                                                double** out) {
  double* o;
  if (gr == 0 || gc == 0 || gc > SIZE_MAX / gr || n != gr * gc || H % gr != 0 || W % gc != 0 || H == 0 || W == 0)
    return bad("expand_patch_map: the image sides must be multiples of the patch grid");
  /* std::vector<double>(H * W) refuses more than max_size() elements. */
  if (W > (size_t)PTRDIFF_MAX / sizeof(double) / H)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  o = (double*)datamunge_alloc(H * W * sizeof *o);
  if (!o) return no_memory();
  for (size_t y = 0; y < H; ++y)
    for (size_t x = 0; x < W; ++x) o[y * W + x] = v[(y / (H / gr)) * gc + x / (W / gc)];
  *out = o;
  return DATAMUNGE_OK;
}
