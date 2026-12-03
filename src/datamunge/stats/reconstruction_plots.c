/** @file reconstruction_plots.c
 *  @brief Reconstruction-error curves and image grids (C port of reconstruction_plots.cpp).
 */
#include <datamunge/stats/reconstruction_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <stdint.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "reconstruction plots: out of memory");
}

datamunge_status datamunge_stats_reconstruction_error_curve(datamunge_cmat_f64 X, datamunge_stats_ReconstructFn reconstruct,
                                                           void* user, const size_t* ks, size_t nk, double* out) {
  const size_t n = X.rows, p = X.cols;
  double total = 0;
  size_t c, i, q;
  if (n == 0 || p == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_error_curve: empty data");
  if (nk == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_error_curve: no component counts");
  for (c = 0; c < p; ++c) {
    double m = 0;
    for (i = 0; i < n; ++i) m += datamunge_cmat_f64_get(X, i, c);
    m /= (double)n;
    for (i = 0; i < n; ++i) total += (datamunge_cmat_f64_get(X, i, c) - m) * (datamunge_cmat_f64_get(X, i, c) - m);
  }
  if (total <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_error_curve: data are constant");
  for (q = 0; q < nk; ++q) {
    datamunge_cmat_f64 R = {NULL, 0, 0, 0, 0};
    double sse = 0;
    DATAMUNGE_TRY(reconstruct(user, ks[q], &R));
    if (R.rows != n || R.cols != p)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reconstruction_error_curve: reconstruction has the wrong shape");
    for (i = 0; i < n; ++i)
      for (c = 0; c < p; ++c) {
        const double e = datamunge_cmat_f64_get(X, i, c) - datamunge_cmat_f64_get(R, i, c);
        sse += e * e;
      }
    out[q] = sse / total;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_reconstruction_error(datamunge_plot_PlotBuilder* p,
                                                          const datamunge_stats_ReconstructionCurveView* curves,
                                                          size_t n, double threshold) {
  static const datamunge_plot_RGB line = {148, 163, 184, 1.0};
  const datamunge_plot_RGB* pal = NULL;
  const size_t np = datamunge_plot_class_palette(&pal);
  double kmin = 1e300, kmax = 0, top = threshold, *k = NULL;
  size_t c, q, longest = 0;
  char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_text_buffer sub = {0};
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstruction_error: no curves");
  for (c = 0; c < n; ++c) longest = longest < curves[c].n_components ? curves[c].n_components : longest;
  if (longest > SIZE_MAX / sizeof(double)) return no_memory();
  k = (double*)datamunge_alloc((longest + 1) * sizeof(double));
  if (!k) return no_memory();
  datamunge_plot_format_value(100 * threshold, 3, v, sizeof v);
  datamunge_text_appendf(&sub, "below %s%%: ", v);
  for (c = 0; c < n; ++c) {
    const datamunge_stats_ReconstructionCurveView cv = curves[c];
    const size_t m = cv.n_components;
    const datamunge_plot_RGB color = pal[c % np];
    if (m == 0 || m != cv.n_relative_error) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_reconstruction_error: empty or misaligned curve");
      goto done;
    }
    for (q = 0; q < m; ++q) k[q] = (double)cv.components[q];
    TRY_GOTO(datamunge_plot_line(p, k, m, cv.relative_error, m, cv.name, color, 2.0));
    TRY_GOTO(datamunge_plot_points(p, k, m, cv.relative_error, m, datamunge_text_of(""), color, 3.0));
    if (c) datamunge_text_appendf(&sub, "; ");
    datamunge_text_append(&sub, cv.name);
    for (q = 0; q < m; ++q)
      if (cv.relative_error[q] < threshold) break;
    if (q < m) datamunge_text_appendf(&sub, " k = %zu", cv.components[q]);
    else datamunge_text_appendf(&sub, " none");
    kmin = k[0] < kmin ? k[0] : kmin, kmax = kmax < k[m - 1] ? k[m - 1] : kmax;
    for (q = 0; q < m; ++q) top = top < cv.relative_error[q] ? cv.relative_error[q] : top;
  }
  if (sub.failed) {
    st = no_memory();
    goto done;
  }
  {
    const double lx[2] = {kmin, kmax}, ly[2] = {threshold, threshold};
    TRY_GOTO(datamunge_plot_line(p, lx, 2, ly, 2, datamunge_text_of(""), line, 1.0));
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, 1.25 * top));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Reconstruction error")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(sub.data ? sub.data : "", sub.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("components retained")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("relative squared error")));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(k);
  return st;
}

datamunge_status datamunge_stats_plot_image_grid(datamunge_plot_PlotBuilder* const* panels,
                                                const datamunge_cvec_f64* images, size_t n, size_t width,
                                                const datamunge_text* titles, size_t n_titles, size_t columns,
                                                size_t* layout_rows, size_t* layout_cols) {
  static const datamunge_plot_RGB ramp[2] = {{255, 255, 255, 1.0}, {17, 24, 39, 1.0}};
  static const datamunge_plot_RGB clear = {255, 255, 255, 0.0};
  static const double zero = 0.0;
  const datamunge_text empty = {"", 0};
  double lo = 1e300, hi = -1e300;
  size_t len, h, cols, q, r, i;
  datamunge_cvec_f64* z = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0 || width == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_image_grid: need images and a positive width");
  len = images[0].size;
  if (len == 0 || len % width != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_image_grid: image length must be a multiple of width");
  if (n_titles != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_image_grid: one title per image");
  for (q = 0; q < n; ++q) {
    if (images[q].size != len) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_image_grid: images differ in size");
    for (i = 0; i < len; ++i) {
      const double v = datamunge_cvec_f64_get(images[q], i);
      lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
  }
  if (hi <= lo) hi = lo + 1;
  h = len / width;
  cols = columns < n ? columns : n;
  cols = 1 < cols ? cols : 1;
  *layout_rows = (n + cols - 1) / cols, *layout_cols = cols;
  z = (datamunge_cvec_f64*)datamunge_alloc(h * sizeof(datamunge_cvec_f64));
  if (!z) return no_memory();
  for (q = 0; q < n; ++q) {
    datamunge_plot_PlotBuilder* p = panels[q];
    datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
    TRY_GOTO(datamunge_plot_ColorScale_sequential(lo, hi, ramp, 2, &o.scale));
    o.has_scale = true;
    o.color_bar = false;
    o.cell_border = clear;
    for (r = 0; r < h; ++r) {
      z[r].data = images[q].data + (ptrdiff_t)(r * width) * images[q].stride;
      z[r].size = width;
      z[r].stride = images[q].stride;
    }
    TRY_GOTO(datamunge_plot_heatmap(p, z, h, &o));
    TRY_GOTO(datamunge_plot_x_ticks(p, &zero, 1, &empty, 1));
    TRY_GOTO(datamunge_plot_y_ticks(p, &zero, 1, &empty, 1));
    TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, titles[q]));
    TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, empty));
    TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, empty));
  }
done:
  datamunge_free(z);
  return st;
}
