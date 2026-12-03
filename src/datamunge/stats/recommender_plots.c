/** @file recommender_plots.c
 *  @brief Latent-factor maps and precision at k (C port of recommender_plots.cpp).
 */
#include <datamunge/stats/recommender_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "recommender plots: out of memory"); }

/** @brief Sets one of the plot's texts from a printf format (numbers as in the C locale). */
static datamunge_status set_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                  ...) {
  datamunge_text_buffer b = {0};
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&b, format, args);
  va_end(args);
  if (b.failed) {
    datamunge_text_buffer_free(&b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, which, datamunge_text_n(b.data ? b.data : "", b.size));
  datamunge_text_buffer_free(&b);
  return st;
}

/** @brief std::ranges::minmax of a nonempty array: the first smallest and the last largest. */
static void minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

datamunge_stats_LatentFactorPlotOptions datamunge_stats_LatentFactorPlotOptions_default(void) {
  datamunge_stats_LatentFactorPlotOptions o;
  o.factor_x = 0;
  o.factor_y = 1;
  o.item_values = NULL;
  o.n_item_values = 0;
  o.item_value_label = datamunge_text_of("value");
  o.item_labels = NULL;
  o.n_item_labels = 0;
  o.title = datamunge_text_of("Latent factors");
  return o;
}

datamunge_status datamunge_stats_plot_latent_factors(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 U,
                                                    datamunge_cmat_f64 V,
                                                    const datamunge_stats_LatentFactorPlotOptions* options) {
  static const datamunge_plot_RGB axis = {226, 232, 240, 1.0}, grey = {148, 163, 184, 1.0},
                                  orange = {234, 88, 12, 1.0}, ink = {17, 24, 39, 1.0};
  const datamunge_stats_LatentFactorPlotOptions o =
      options ? *options : datamunge_stats_LatentFactorPlotOptions_default();
  size_t d, i, j, c, nu, nv;
  double *ux = NULL, *uy, *vx, *vy;
  double shown = 0, total = 0, lo_x = 0, hi_x = 0, lo_y = 0, hi_y = 0, a, b, px, py, nudge;
  datamunge_plot_RGB *palette = NULL, *col = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (U.rows == 0 || V.rows == 0 || U.cols != V.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_factors: need users and items of the same rank");
  d = V.cols;
  if (o.factor_x >= d || o.factor_y >= d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_factors: factor out of range");
  if ((o.n_item_values != 0 && o.n_item_values != V.rows) || (o.n_item_labels != 0 && o.n_item_labels != V.rows))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_latent_factors: one value and label per item");
  nu = U.rows, nv = V.rows;
  if (nu > SIZE_MAX / sizeof(double) / 2 - nv || nu + nv > SIZE_MAX / sizeof(double) / 2) return no_memory();
  ux = (double*)datamunge_alloc(2 * (nu + nv) * sizeof(double));
  if (!ux) return no_memory();
  uy = ux + nu, vx = uy + nu, vy = vx + nv;
  for (i = 0; i < nu; ++i) ux[i] = datamunge_cmat_f64_get(U, i, o.factor_x), uy[i] = datamunge_cmat_f64_get(U, i, o.factor_y);
  for (j = 0; j < nv; ++j) {
    const double fx = datamunge_cmat_f64_get(V, j, o.factor_x), fy = datamunge_cmat_f64_get(V, j, o.factor_y);
    vx[j] = fx, vy[j] = fy;
    for (c = 0; c < d; ++c) total += datamunge_cmat_f64_get(V, j, c) * datamunge_cmat_f64_get(V, j, c);
    shown += fx * fx + (o.factor_y != o.factor_x ? fy * fy : 0.0);
  }
  minmax(ux, nu, &a, &b);
  lo_x = a < lo_x ? a : lo_x, hi_x = hi_x < b ? b : hi_x;
  minmax(vx, nv, &a, &b);
  lo_x = a < lo_x ? a : lo_x, hi_x = hi_x < b ? b : hi_x;
  minmax(uy, nu, &a, &b);
  lo_y = a < lo_y ? a : lo_y, hi_y = hi_y < b ? b : hi_y;
  minmax(vy, nv, &a, &b);
  lo_y = a < lo_y ? a : lo_y, hi_y = hi_y < b ? b : hi_y;
  {
    const double hx[2] = {lo_x, hi_x}, hy[2] = {0.0, 0.0}, vx2[2] = {0.0, 0.0}, vy2[2] = {lo_y, hi_y};
    TRY_GOTO(datamunge_plot_line(p, hx, 2, hy, 2, datamunge_text_of(""), axis, 1.0));
    TRY_GOTO(datamunge_plot_line(p, vx2, 2, vy2, 2, datamunge_text_of(""), axis, 1.0));
  }
  TRY_GOTO(datamunge_plot_points(p, ux, nu, uy, nu, datamunge_text_of("users"), grey, 3.5));
  /* Fix the window before any colour bar, which otherwise widens the x range. */
  px = 0.06 * (hi_x - lo_x > 0 ? hi_x - lo_x : 1.0), py = 0.06 * (hi_y - lo_y > 0 ? hi_y - lo_y : 1.0);
  TRY_GOTO(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lo_x - px, hi_x + px));
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo_y - py, hi_y + 4 * py));
  if (o.n_item_values == 0) {
    TRY_GOTO(datamunge_plot_points(p, vx, nv, vy, nv, datamunge_text_of("items"), orange, 6.0));
  } else {
    datamunge_plot_ColorScale scale;
    datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
    minmax(o.item_values, o.n_item_values, &a, &b);
    TRY_GOTO(datamunge_plot_ColorScale_sequential(a, b > a ? b : a + 1, NULL, 0, &scale));
    palette = (datamunge_plot_RGB*)datamunge_alloc(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE * sizeof(datamunge_plot_RGB));
    col = nv <= SIZE_MAX / sizeof(datamunge_plot_RGB) ? (datamunge_plot_RGB*)datamunge_alloc(nv * sizeof(datamunge_plot_RGB))
                                                     : NULL;
    if (!palette || !col) {
      st = no_memory();
      goto done;
    }
    TRY_GOTO(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, palette));
    scale.palette = palette, scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
    for (j = 0; j < nv; ++j) TRY_GOTO(datamunge_plot_ColorScale_color(&scale, o.item_values[j], &col[j]));
    TRY_GOTO(datamunge_plot_points_colored(p, vx, nv, vy, nv, col, nv, 6.0));
    bar.label = o.item_value_label;
    TRY_GOTO(datamunge_plot_add_color_bar(p, &scale, &bar));
  }
  nudge = 0.015 * (hi_x - lo_x > 0 ? hi_x - lo_x : 1.0);
  for (j = 0; j < o.n_item_labels; ++j)
    TRY_GOTO(datamunge_plot_text(p, vx[j] + nudge, vy[j], o.item_labels[j], ink, 11.0, 0.0));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, o.title));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE,
                     "%zu users, %zu items, rank %zu; these factors hold %.1f%% of the item-factor sum of squares", nu, nv,
                     d, total > 0 ? 100 * shown / total : 0.0));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_X_LABEL, "factor %zu", o.factor_x + 1));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_Y_LABEL, "factor %zu", o.factor_y + 1));
done:
  datamunge_free(ux);
  datamunge_free(palette);
  datamunge_free(col);
  return st;
}

void datamunge_stats_PrecisionAtK_free(datamunge_stats_PrecisionAtK* p) {
  if (!p) return;
  datamunge_free(p->precision);
  datamunge_free(p->users);
  p->precision = NULL, p->users = NULL, p->max_k = 0;
}

datamunge_status datamunge_stats_precision_at_k(const datamunge_cvec_f64* S, size_t n_scores,
                                               const datamunge_cvec_i32* R, size_t n_relevant, size_t K,
                                               datamunge_stats_PrecisionAtK* out) {
  size_t u, k, i, width, longest = 0, *o = NULL, *tmp = NULL;
  datamunge_status st = DATAMUNGE_OK;
  out->precision = NULL, out->users = NULL, out->max_k = 0;
  if (n_scores != n_relevant)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "precision_at_k: one relevance list per user");
  if (K == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "precision_at_k: max_k must be positive");
  if (K > PTRDIFF_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  out->precision = (double*)datamunge_alloc(K * sizeof(double));
  out->users = (size_t*)datamunge_alloc(K * sizeof(size_t));
  if (!out->precision || !out->users) {
    st = no_memory();
    goto done;
  }
  out->max_k = K;
  for (k = 0; k < K; ++k) out->precision[k] = 0.0, out->users[k] = 0;
  for (u = 0; u < n_scores; ++u) longest = longest < S[u].size ? S[u].size : longest;
  if (longest) {
    if (longest > SIZE_MAX / sizeof(size_t) / 2) {
      st = no_memory();
      goto done;
    }
    o = (size_t*)datamunge_alloc(2 * longest * sizeof(size_t));
    if (!o) {
      st = no_memory();
      goto done;
    }
    tmp = o + longest;
  }
  for (u = 0; u < n_scores; ++u) {
    const datamunge_cvec_f64 s = S[u];
    const size_t n = s.size;
    size_t hits = 0, top;
    if (n != R[u].size) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "precision_at_k: scores and relevance differ in length");
      goto done;
    }
    for (i = 0; i < n; ++i)
      if (!isfinite(datamunge_cvec_f64_get(s, i))) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "precision_at_k: scores must be finite");
        goto done;
      }
    for (i = 0; i < n; ++i) o[i] = i;
    /* Stable merge sort by decreasing score. */
    for (width = 1; width < n; width *= 2) {
      for (i = 0; i < n; i += 2 * width) {
        const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
        size_t l = i, r = mid, q = i;
        while (l < mid && r < end)
          tmp[q++] = datamunge_cvec_f64_get(s, o[r]) > datamunge_cvec_f64_get(s, o[l]) ? o[r++] : o[l++];
        while (l < mid) tmp[q++] = o[l++];
        while (r < end) tmp[q++] = o[r++];
      }
      memcpy(o, tmp, n * sizeof(size_t));
    }
    top = K < n ? K : n;
    for (k = 1; k <= top; ++k) {
      hits += datamunge_cvec_i32_get(R[u], o[k - 1]) != 0;
      out->precision[k - 1] += (double)hits / (double)k;
      ++out->users[k - 1];
    }
  }
  for (k = 0; k < K; ++k)
    out->precision[k] = out->users[k] ? out->precision[k] / (double)out->users[k] : NAN;
done:
  datamunge_free(o);
  if (st != DATAMUNGE_OK) datamunge_stats_PrecisionAtK_free(out);
  return st;
}

datamunge_status datamunge_stats_plot_precision_at_k(datamunge_plot_PlotBuilder* p,
                                                    const datamunge_stats_PrecisionAtKView* curves, size_t n,
                                                    double baseline) {
  static const datamunge_plot_RGB chance = {100, 116, 139, 1.0};
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  size_t K, q, k, last = 0;
  double *x = NULL, *y = NULL, top;
  datamunge_text_buffer sub = {0};
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_precision_at_k: no curves");
  K = curves[0].size;
  for (q = 0; q < n; ++q)
    if (curves[q].size != K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_precision_at_k: curves differ in length");
  if (K > SIZE_MAX / sizeof(double) / 2) return no_memory();
  x = (double*)datamunge_alloc((2 * K + 1) * sizeof(double));
  if (!x) return no_memory();
  y = x + K;
  for (k = 0; k < K; ++k) {
    int all = 1;
    for (q = 0; q < n; ++q) all = all && isfinite(curves[q].precision[k]);
    if (all) last = k + 1;
  }
  if (last) datamunge_text_appendf(&sub, "at k = %zu:", last);
  else datamunge_text_appendf(&sub, "no k defined for every curve");
  for (q = 0; q < n; ++q) {
    size_t m = 0;
    for (k = 0; k < K; ++k)
      if (isfinite(curves[q].precision[k])) x[m] = (double)(k + 1), y[m] = curves[q].precision[k], ++m;
    if (m == 0) continue;
    TRY_GOTO(datamunge_plot_line(p, x, m, y, m, curves[q].name, pal[q % np], 2.0));
    TRY_GOTO(datamunge_plot_points(p, x, m, y, m, datamunge_text_of(""), pal[q % np], 4.0));
    if (last) {
      char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      datamunge_plot_format_value(curves[q].precision[last - 1], 3, v, sizeof v);
      datamunge_text_appendf(&sub, "%s ", q ? ";" : "");
      datamunge_text_append(&sub, curves[q].name);
      datamunge_text_appendf(&sub, " %s", v);
    }
  }
  if (isfinite(baseline)) {
    const double lx[2] = {1.0, (double)K}, ly[2] = {baseline, baseline};
    char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    TRY_GOTO(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of("chance"), chance, 1.4));
    datamunge_plot_format_value(baseline, 3, v, sizeof v);
    datamunge_text_appendf(&sub, "; chance %s", v);
  }
  top = isfinite(baseline) ? baseline : 0.0;
  for (q = 0; q < n; ++q)
    for (k = 0; k < K; ++k) {
      const double v = curves[q].precision[k];
      if (isfinite(v)) top = top < v ? v : top;
    }
  if (sub.failed) {
    st = no_memory();
    goto done;
  }
  {
    const double m = 0.1 < 1.6 * top ? 1.6 * top : 0.1;
    TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, m < 1.35 ? m : 1.35));
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Precision at k")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(sub.data ? sub.data : "", sub.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("k (items recommended)")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("precision")));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(x);
  return st;
}
