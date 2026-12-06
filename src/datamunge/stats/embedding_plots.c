/** @file embedding_plots.c
 *  @brief Annotated embedding plots and embedding diagnostics written into plot builders
 *         (see datamunge/stats/embedding_plots.h).
 */
#include <datamunge/stats/embedding_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/convex_hull.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/stats/embedding_quality.h>
#include <datamunge/stats/isotonic_regression.h>
#include <datamunge/stats/silhouette.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define TRY(expr)                        \
  do {                                   \
    st = (expr);                         \
    if (st != DATAMUNGE_OK) goto done;   \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kOrange = {234, 88, 12, 1.0};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};
static const datamunge_plot_RGB kSlate = {148, 163, 184, 1.0};

/* ------------------------------------------------------------------ small helpers */

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief datamunge_alloc of count * size bytes (NULL on overflow); count 0 allocates 1 byte. */
static void* alloc_array(size_t count, size_t size) {
  if (size && count > SIZE_MAX / size) return NULL;
  return datamunge_alloc(count && size ? count * size : 1);
}

static datamunge_text tx(const char* s) { return datamunge_text_of(s); }

static bool text_eq(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

static void sb_clear(datamunge_text_buffer* b) {
  b->size = 0;
  if (b->data) b->data[0] = '\0';
}

static datamunge_text sb_text(const datamunge_text_buffer* b) { return datamunge_text_n(b->data ? b->data : "", b->size); }

/** @brief graphics::format_value into @p buf. */
static const char* fv(char* buf, double v, int digits) {
  datamunge_plot_format_value(v, digits, buf, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  return buf;
}

static double cm(datamunge_cmat_f64 m, size_t i, size_t j) { return datamunge_cmat_f64_get(m, i, j); }

static double row_distance(datamunge_cmat_f64 a, size_t i, size_t j) {
  double s = 0;
  size_t c;
  for (c = 0; c < a.cols; ++c) s += (cm(a, i, c) - cm(a, j, c)) * (cm(a, i, c) - cm(a, j, c));
  return sqrt(s);
}

static double sd(const double* v, size_t n) {
  double m = 0, s = 0;
  size_t i;
  if (n < 2) return 0.0;
  for (i = 0; i < n; ++i) m += v[i];
  m /= (double)n;
  for (i = 0; i < n; ++i) s += (v[i] - m) * (v[i] - m);
  return sqrt(s / (double)(n - 1));
}

/** @brief Stable merge sort of indices by key[idx] with operator< (tmp has room for n). */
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

static datamunge_status average_ranks(const double* v, size_t n, double* r) {
  size_t *idx = alloc_array(n, sizeof *idx), *tmp = alloc_array(n, sizeof *tmp), i;
  if (!idx || !tmp) {
    datamunge_free(idx);
    datamunge_free(tmp);
    return no_memory();
  }
  for (i = 0; i < n; ++i) idx[i] = i;
  sort_by_key(idx, tmp, n, v);
  for (i = 0; i < n;) {
    size_t j = i, q;
    while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) ++j;
    for (q = i; q <= j; ++q) r[idx[q]] = 0.5 * (double)(i + j) + 1.0;
    i = j + 1;
  }
  datamunge_free(idx);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

static double pearson(const double* a, const double* b, size_t count) {
  const double n = (double)count;
  double ma = 0, mb = 0, sab = 0, saa = 0, sbb = 0;
  size_t i;
  for (i = 0; i < count; ++i) ma += a[i], mb += b[i];
  ma /= n, mb /= n;
  for (i = 0; i < count; ++i)
    sab += (a[i] - ma) * (b[i] - mb), saa += (a[i] - ma) * (a[i] - ma), sbb += (b[i] - mb) * (b[i] - mb);
  return saa > 0 && sbb > 0 ? sab / sqrt(saa * sbb) : 0.0;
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

/** @brief Distinct names in first-appearance order: @p first[g] is the first index of name g,
 *         @p gid[i] the name index of entry i. */
static size_t distinct_names(const datamunge_text* names, size_t n, size_t* first, size_t* gid) {
  size_t count = 0, i, g;
  for (i = 0; i < n; ++i) {
    for (g = 0; g < count; ++g)
      if (text_eq(names[first[g]], names[i])) break;
    if (g == count) first[count++] = i;
    if (gid) gid[i] = g;
  }
  return count;
}

static datamunge_status set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text t) {
  return datamunge_plot_set_text(p, f, t);
}

/* ------------------------------------------------------------------ annotated embedding */

datamunge_stats_EmbeddingPlotOptions datamunge_stats_EmbeddingPlotOptions_default(void) {
  datamunge_stats_EmbeddingPlotOptions o;
  memset(&o, 0, sizeof o);
  o.column_x = 0;
  o.column_y = 1;
  o.title = tx("Embedding");
  return o;
}

/** @brief plot_embedding_annotated(); with groups of at least two names, *silhouette receives the
 *         mean silhouette width and *has_silhouette is set. */
static datamunge_status annotated(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 e,
                                  const datamunge_stats_EmbeddingPlotOptions* o, double* silhouette,
                                  bool* has_silhouette) {
  const size_t n = e.rows;
  datamunge_status st = DATAMUNGE_OK;
  double *x = NULL, *y = NULL, *gx = NULL, *gy = NULL, *hx = NULL, *hy = NULL, *ax = NULL, *ay = NULL, *z = NULL,
         *d = NULL, *bx = NULL, *by = NULL;
  size_t *first = NULL, *gid = NULL;
  datamunge_geometry_Point2D* pts = NULL;
  datamunge_plot_RGB* viridis = NULL;
  datamunge_cvec_f64* zrows = NULL;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  bool have_scale = false;
  datamunge_plot_ColorScale scale = datamunge_plot_ColorScale_default();
  size_t i;
  if (has_silhouette) *has_silhouette = false;
  if (o->column_x >= e.cols || o->column_y >= e.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: embedding column out of range");
  if (o->n_groups != 0 && o->n_groups != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: one group per point");
  if (o->n_values != 0 && o->n_values != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: one value per point");
  if (o->n_point_labels != 0 && o->n_point_labels != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: one label per point");
  for (i = 0; i < o->n_label_points; ++i)
    if (o->label_points[i] >= n || o->n_point_labels == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "plot_embedding_annotated: labelled points need point_labels and valid indices");
  if (o->n_window != 0 && o->n_window != 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: window needs {x0, x1, y0, y1}");
  x = alloc_array(n, sizeof *x);
  y = alloc_array(n, sizeof *y);
  if (!x || !y) TRY(no_memory());
  for (i = 0; i < n; ++i) x[i] = cm(e, i, o->column_x), y[i] = cm(e, i, o->column_y);
  datamunge_text_appendf(&sb, "%zu points", n);
  if (o->n_groups != 0) {
    size_t names, g;
    double x0, x1, y0, y1, px, py;
    first = alloc_array(n, sizeof *first);
    gid = alloc_array(n, sizeof *gid);
    gx = alloc_array(n, sizeof *gx);
    gy = alloc_array(n, sizeof *gy);
    pts = alloc_array(n, sizeof *pts);
    hx = alloc_array(n + 1, sizeof *hx);
    hy = alloc_array(n + 1, sizeof *hy);
    if (!first || !gid || !gx || !gy || !pts || !hx || !hy) TRY(no_memory());
    names = distinct_names(o->groups, n, first, gid);
    x0 = x[0], x1 = x[0], y0 = y[0], y1 = y[0];
    for (i = 1; i < n; ++i) {
      if (x[i] < x0) x0 = x[i];
      if (x1 < x[i]) x1 = x[i];
      if (y[i] < y0) y0 = y[i];
      if (y1 < y[i]) y1 = y[i];
    }
    px = 0.08 * (x1 - x0 + 1e-12), py = 0.08 * (y1 - y0 + 1e-12);
    for (g = 0; g < names; ++g) {
      const datamunge_plot_RGB col = datamunge_plot_class_color(g);
      size_t cnt = 0;
      for (i = 0; i < n; ++i)
        if (gid[i] == g) gx[cnt] = x[i], gy[cnt] = y[i], pts[cnt].x = x[i], pts[cnt].y = y[i], ++cnt;
      sb_clear(&sb);
      datamunge_text_append(&sb, o->groups[first[g]]);
      datamunge_text_appendf(&sb, " (%zu)", cnt);
      if (sb.failed) TRY(no_memory());
      TRY(datamunge_plot_points(p, gx, cnt, gy, cnt, sb_text(&sb), col, 4.0));
      if (o->hulls && cnt >= 3) {
        datamunge_geometry_ConvexHullOptions ho = {0, 0};
        datamunge_geometry_ConvexHullTrace hull;
        memset(&hull, 0, sizeof hull);
        TRY(datamunge_geometry_convex_hull_run(pts, cnt, &ho, 0, &hull));
        if (hull.hull_count >= 3) {
          size_t q, hn = hull.hull_count;
          datamunge_plot_RGB fill = col;
          for (q = 0; q < hn; ++q) hx[q] = hull.hull[q].x, hy[q] = hull.hull[q].y;
          hx[hn] = hull.hull[0].x, hy[hn] = hull.hull[0].y;
          fill.alpha = 0.12;
          st = datamunge_plot_polygon(p, hx, hn + 1, hy, hn + 1, fill, true);
          if (st == DATAMUNGE_OK) st = datamunge_plot_line(p, hx, hn + 1, hy, hn + 1, tx(""), col, 1.3);
        }
        datamunge_geometry_ConvexHullTrace_free(&hull);
        if (st != DATAMUNGE_OK) goto done;
      }
      if (o->density_contours && cnt >= 3) {
        const size_t m = 60;
        double hxw = 1.06 * sd(gx, cnt) * pow((double)cnt, -0.2), hyw = 1.06 * sd(gy, cnt) * pow((double)cnt, -0.2);
        const double fx = 1e-6 * (x1 - x0 + 1), fy = 1e-6 * (y1 - y0 + 1);
        double peak = 0;
        size_t r, c, q;
        hxw = hxw < fx ? fx : hxw;
        hyw = hyw < fy ? fy : hyw;
        if (!ax) {
          ax = alloc_array(m, sizeof *ax);
          ay = alloc_array(m, sizeof *ay);
          z = alloc_array(m * m, sizeof *z);
          zrows = alloc_array(m, sizeof *zrows);
          if (!ax || !ay || !z || !zrows) TRY(no_memory());
        }
        for (q = 0; q < m; ++q)
          ax[q] = x0 - px + (x1 - x0 + 2 * px) * (double)q / (double)(m - 1),
          ay[q] = y0 - py + (y1 - y0 + 2 * py) * (double)q / (double)(m - 1);
        for (r = 0; r < m; ++r)
          for (c = 0; c < m; ++c) {
            double s = 0;
            for (i = 0; i < cnt; ++i) s += exp(-0.5 * (pow((ax[c] - gx[i]) / hxw, 2) + pow((ay[r] - gy[i]) / hyw, 2)));
            z[r * m + c] = s, peak = peak < s ? s : peak;
          }
        for (r = 0; r < m; ++r) zrows[r] = datamunge_cvec_f64_of(z + r * m, m);
        if (peak > 0) {
          const datamunge_plot_RGB dark = {(unsigned char)(col.r * 0.55), (unsigned char)(col.g * 0.55),
                                           (unsigned char)(col.b * 0.55), 1.0};
          TRY(datamunge_plot_contour(p, ax, m, ay, m, zrows, m, 0.5 * peak, dark, 1.8));
        }
      }
    }
    TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), y0 - py,
                                                  y1 + py + 0.06 * (y1 - y0 + 1e-12) * (double)(names + 1)));
    sb_clear(&sb);
    if (names >= 2) {
      datamunge_stats_SilhouetteResult sil;
      size_t j;
      if (n > SIZE_MAX / n) TRY(no_memory());
      d = alloc_array(n * n, sizeof *d);
      if (!d) TRY(no_memory());
      for (i = 0; i < n; ++i)
        for (j = 0; j < n; ++j) d[i * n + j] = hypot(x[i] - x[j], y[i] - y[j]);
      memset(&sil, 0, sizeof sil);
      TRY(datamunge_stats_silhouette_analysis(datamunge_cmat_f64_of(d, n, n), gid, n, &sil));
      datamunge_text_appendf(&sb, "%zu groups; mean silhouette %s in the embedding", names, fv(f1, sil.mean_width, 3));
      if (silhouette) *silhouette = sil.mean_width;
      if (has_silhouette) *has_silhouette = true;
      datamunge_stats_SilhouetteResult_free(&sil);
    } else {
      datamunge_text_appendf(&sb, "1 group; %zu points", n);
    }
  } else if (o->n_values != 0) {
    const size_t bins = 32;
    double lo, hi;
    size_t b;
    for (i = 0; i < n; ++i)
      if (!isfinite(o->values[i]))
        TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_annotated: values must be finite"));
    minmax(o->values, n, &lo, &hi);
    viridis = alloc_array(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, sizeof *viridis);
    bx = alloc_array(n, sizeof *bx);
    by = alloc_array(n, sizeof *by);
    if (!viridis || !bx || !by) TRY(no_memory());
    TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, viridis));
    TRY(datamunge_plot_ColorScale_sequential(lo, hi > lo ? hi : lo + 1, viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE,
                                             &scale));
    have_scale = true;
    for (b = 0; b < bins; ++b) {
      const double a = lo + (hi - lo) * (double)b / (double)bins, c = lo + (hi - lo) * (double)(b + 1) / (double)bins;
      size_t cnt = 0;
      for (i = 0; i < n; ++i)
        if ((o->values[i] >= a && o->values[i] < c) || (b + 1 == bins && o->values[i] == hi)) bx[cnt] = x[i], by[cnt++] = y[i];
      if (cnt) {
        datamunge_plot_RGB col;
        TRY(datamunge_plot_ColorScale_color(&scale, 0.5 * (a + c), &col));
        TRY(datamunge_plot_points(p, bx, cnt, by, cnt, tx(""), col, 4.0));
      }
    }
    sb_clear(&sb);
    datamunge_text_append(&sb, tx("colour: "));
    if (o->value_label.size == 0) datamunge_text_append(&sb, tx("value"));
    else datamunge_text_append(&sb, o->value_label);
    datamunge_text_appendf(&sb, " from %s to %s", fv(f1, lo, 4), fv(f2, hi, 4));
  } else {
    TRY(datamunge_plot_points(p, x, n, y, n, tx(""), kBlue, 4.0));
  }
  if (o->n_label_points != 0) {
    double xa, xb, nudge;
    minmax(x, n, &xa, &xb);
    nudge = 0.012 * (xb - xa > 0 ? xb - xa : 1.0);
    for (i = 0; i < o->n_label_points; ++i) {
      const size_t k = o->label_points[i];
      TRY(datamunge_plot_points(p, &x[k], 1, &y[k], 1, tx(""), kInk, 6.0));
      TRY(datamunge_plot_text(p, x[k] + nudge, y[k], o->point_labels[k], kInk, 12.0, 0.0));
    }
  }
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, o->title));
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  if (o->x_label.size == 0) {
    sb_clear(&sb);
    datamunge_text_appendf(&sb, "dimension %zu", o->column_x + 1);
    if (sb.failed) TRY(no_memory());
    TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, sb_text(&sb)));
  } else {
    TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  }
  if (o->y_label.size == 0) {
    sb_clear(&sb);
    datamunge_text_appendf(&sb, "dimension %zu", o->column_y + 1);
    if (sb.failed) TRY(no_memory());
    TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, sb_text(&sb)));
  } else {
    TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->y_label));
  }
  if (o->n_window != 0) {
    TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), o->window[0], o->window[1]));
    TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), o->window[2], o->window[3]));
  }
  if (have_scale) {
    datamunge_plot_ColorBarOptions cb = datamunge_plot_ColorBarOptions_default();
    cb.label = o->value_label;
    TRY(datamunge_plot_add_color_bar(p, &scale, &cb));
  }
done:
  datamunge_free(x);
  datamunge_free(y);
  datamunge_free(gx);
  datamunge_free(gy);
  datamunge_free(hx);
  datamunge_free(hy);
  datamunge_free(ax);
  datamunge_free(ay);
  datamunge_free(z);
  datamunge_free(zrows);
  datamunge_free(d);
  datamunge_free(bx);
  datamunge_free(by);
  datamunge_free(first);
  datamunge_free(gid);
  datamunge_free(pts);
  datamunge_free(viridis);
  datamunge_text_buffer_free(&sb);
  return st;
}

datamunge_status datamunge_stats_plot_embedding_annotated(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 embedding,
                                                          const datamunge_stats_EmbeddingPlotOptions* options) {
  const datamunge_stats_EmbeddingPlotOptions def = datamunge_stats_EmbeddingPlotOptions_default();
  return annotated(p, embedding, options ? options : &def, NULL, NULL);
}

/* ------------------------------------------------------------------ neighbourhood quality */

datamunge_status datamunge_stats_plot_neighbourhood_quality(datamunge_plot_PlotBuilder* t, datamunge_plot_PlotBuilder* c,
                                                            datamunge_cmat_f64 data,
                                                            const datamunge_stats_NamedEmbedding* embs, size_t m,
                                                            size_t max_k, size_t report_k) {
  datamunge_status st = DATAMUNGE_OK;
  double *k = NULL, *tr = NULL, *co = NULL, *qn = NULL, vt = -1, vc = -1, lo = 1;
  size_t bt = 0, bc = 0, e, q, alloc_k;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_PlotBuilder* both[2];
  const bool ok = !(max_k < 1 || 2 * max_k >= data.rows);
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_neighbourhood_quality: no embeddings");
  report_k = report_k < 1 ? 1 : report_k;
  report_k = max_k < report_k ? max_k : report_k;
  both[0] = t, both[1] = c;
  alloc_k = ok ? max_k : 0;
  k = alloc_array(alloc_k, sizeof *k);
  tr = alloc_array(alloc_k, sizeof *tr);
  co = alloc_array(alloc_k, sizeof *co);
  qn = alloc_array(alloc_k, sizeof *qn);
  if (!k || !tr || !co || !qn) TRY(no_memory());
  for (e = 0; e < m; ++e) {
    const datamunge_plot_RGB col = datamunge_plot_class_color(e);
    const double width = 2.0 + 1.6 * (double)(m - 1 - e);
    TRY(datamunge_stats_neighbourhood_quality(data, embs[e].embedding, max_k, ok ? tr : NULL, ok ? co : NULL,
                                              ok ? qn : NULL));
    for (q = 0; q < max_k; ++q) k[q] = (double)(q + 1);
    TRY(datamunge_plot_line(t, k, max_k, tr, max_k, embs[e].name, col, width));
    TRY(datamunge_plot_line(c, k, max_k, co, max_k, embs[e].name, col, width));
    if (tr[report_k - 1] > vt) vt = tr[report_k - 1], bt = e;
    if (co[report_k - 1] > vc) vc = co[report_k - 1], bc = e;
  }
  for (q = 0; q < 2; ++q) {
    const double xs[2] = {(double)report_k, (double)report_k}, ys[2] = {0.0, 1.0};
    TRY(datamunge_plot_line(both[q], xs, 2, ys, 2, tx(""), kSlate, 1.0));
  }
  TRY(set_text(t, DATAMUNGE_PLOT_TITLE, tx("Trustworthiness")));
  datamunge_text_appendf(&sb, "at k = %zu: ", report_k);
  datamunge_text_append(&sb, embs[bt].name);
  datamunge_text_appendf(&sb, " best (%s)", fv(f1, vt, 3));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(t, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(t, DATAMUNGE_PLOT_X_LABEL, tx("neighbourhood size k")));
  TRY(set_text(t, DATAMUNGE_PLOT_Y_LABEL, tx("trustworthiness")));
  TRY(set_text(c, DATAMUNGE_PLOT_TITLE, tx("Continuity")));
  sb_clear(&sb);
  datamunge_text_appendf(&sb, "at k = %zu: ", report_k);
  datamunge_text_append(&sb, embs[bc].name);
  datamunge_text_appendf(&sb, " best (%s)", fv(f1, vc, 3));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(c, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(c, DATAMUNGE_PLOT_X_LABEL, tx("neighbourhood size k")));
  TRY(set_text(c, DATAMUNGE_PLOT_Y_LABEL, tx("continuity")));
  for (q = 0; q < 2; ++q) {
    datamunge_plot_PlotBuilder* b = both[q];
    const size_t ns = b->vt->series_count(b->self);
    size_t s, i;
    for (s = 0; s < ns; ++s) {
      datamunge_plot_DataSeriesView v;
      b->vt->series_at(b->self, s, &v);
      if (v.label.size != 0 || v.ny > 2)
        for (i = 0; i < v.ny; ++i) lo = v.y[i] < lo ? v.y[i] : lo;
    }
  }
  for (q = 0; q < 2; ++q) {
    const double a = lo - 0.05 * (1 - lo + 1e-9);
    TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(both[q]), 0.0 < a ? a : 0.0,
                                                  1.0 + 0.35 * (1 - lo + 1e-9)));
  }
done:
  datamunge_free(k);
  datamunge_free(tr);
  datamunge_free(co);
  datamunge_free(qn);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ co-ranking */

datamunge_status datamunge_stats_plot_co_ranking(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 Q, size_t R,
                                                 datamunge_text title) {
  static const datamunge_plot_RGB pal[3] = {{255, 255, 255, 1.0}, {96, 165, 250, 1.0}, {30, 58, 138, 1.0}};
  datamunge_status st = DATAMUNGE_OK;
  double *z = NULL, *pos = NULL, *ypos = NULL, diag = 0, intr = 0, extr = 0, total = 0, mx = 0;
  datamunge_cvec_f64* rows = NULL;
  char* labels = NULL;
  datamunge_text* lab = NULL;
  size_t a, b, step, np = 0;
  datamunge_plot_HeatmapOptions ho = datamunge_plot_HeatmapOptions_default();
  datamunge_text_buffer sb = {0};
  char p1[64], p2[64], p3[64];
  if (Q.rows != Q.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_co_ranking: Q must be square");
  if (R == 0 || R > Q.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_co_ranking: max_rank out of range");
  z = alloc_array(R * R, sizeof *z);
  rows = alloc_array(R, sizeof *rows);
  if (!z || !rows) TRY(no_memory());
  for (a = 0; a < R; ++a) {
    for (b = 0; b < R; ++b) z[a * R + b] = log1p(cm(Q, a, b));
    for (b = 0; b < Q.cols; ++b) {
      total += cm(Q, a, b);
      if (b == a) diag += cm(Q, a, b);
      else if (b < a) intr += cm(Q, a, b);
      else extr += cm(Q, a, b);
    }
    rows[a] = datamunge_cvec_f64_of(z + a * R, R);
  }
  for (a = 0; a < R * R; ++a) mx = mx < z[a] ? z[a] : mx;
  TRY(datamunge_plot_ColorScale_sequential(0.0, 1e-9 < mx ? mx : 1e-9, pal, 3, &ho.scale));
  ho.has_scale = true;
  ho.cell_border.r = 255, ho.cell_border.g = 255, ho.cell_border.b = 255, ho.cell_border.alpha = 0.0;
  ho.color_bar_label = tx("log(1 + pairs)");
  TRY(datamunge_plot_heatmap(p, rows, R, &ho));
  step = R / 5 > 1 ? R / 5 : 1;
  np = (R + step - 1) / step;
  pos = alloc_array(np, sizeof *pos);
  ypos = alloc_array(np, sizeof *ypos);
  lab = alloc_array(np, sizeof *lab);
  labels = alloc_array(np, 24);
  if (!pos || !ypos || !lab || !labels) TRY(no_memory());
  for (a = 0, b = 0; a < R; a += step, ++b) {
    const int len = datamunge_text_snprintf(labels + 24 * b, 24, "%zu", a + 1);
    pos[b] = (double)a;
    lab[b] = datamunge_text_n(labels + 24 * b, (size_t)len);
  }
  TRY(datamunge_plot_x_ticks(p, pos, np, lab, np));
  for (b = 0; b < np; ++b) ypos[b] = (double)(R - 1) - pos[b];
  TRY(datamunge_plot_y_ticks(p, ypos, np, lab, np));
  {
    const double den = total < 1.0 ? 1.0 : total;
    datamunge_text_snprintf(p1, sizeof p1, "%.1f", 100 * diag / den);
    datamunge_text_snprintf(p2, sizeof p2, "%.1f", 100 * intr / den);
    datamunge_text_snprintf(p3, sizeof p3, "%.1f", 100 * extr / den);
  }
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_text_appendf(&sb, "within rank %zu: %s%% on the diagonal, %s%% intrusions, %s%% extrusions", R, p1, p2, p3);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("rank in the embedding")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("rank in the data")));
done:
  datamunge_free(z);
  datamunge_free(rows);
  datamunge_free(pos);
  datamunge_free(ypos);
  datamunge_free(lab);
  datamunge_free(labels);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ Shepard */

void datamunge_stats_ShepardDiagram_free(datamunge_stats_ShepardDiagram* s) {
  if (!s) return;
  datamunge_free(s->data_distance);
  datamunge_free(s->embedded_distance);
  datamunge_free(s->disparity);
  memset(s, 0, sizeof *s);
}

datamunge_status datamunge_stats_shepard_diagram(datamunge_cmat_f64 X, datamunge_cmat_f64 Y,
                                                 datamunge_stats_ShepardDiagram* out) {
  const size_t n = X.rows;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_stats_ShepardDiagram s;
  datamunge_stats_IsotonicModel model;
  double *ra = NULL, *rb = NULL, num = 0, den = 0;
  size_t i, j, q = 0, m;
  memset(&s, 0, sizeof s);
  memset(&model, 0, sizeof model);
  if (Y.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shepard_diagram: data and embedding have different row counts");
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shepard_diagram: need at least three rows");
  m = n * (n - 1) / 2;
  s.data_distance = alloc_array(m, sizeof(double));
  s.embedded_distance = alloc_array(m, sizeof(double));
  if (!s.data_distance || !s.embedded_distance) TRY(no_memory());
  for (i = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j, ++q) s.data_distance[q] = row_distance(X, i, j), s.embedded_distance[q] = row_distance(Y, i, j);
  s.count = m;
  TRY(datamunge_stats_fit_isotonic(s.data_distance, s.embedded_distance, m, DATAMUNGE_STATS_ISOTONIC_INCREASING, NULL, 0,
                                   &model));
  s.disparity = model.fitted;
  model.fitted = NULL;
  for (q = 0; q < m; ++q) {
    const double d = s.embedded_distance[q];
    num += (d - s.disparity[q]) * (d - s.disparity[q]), den += d * d;
  }
  s.stress1 = den > 0 ? sqrt(num / den) : 0.0;
  ra = alloc_array(m, sizeof *ra);
  rb = alloc_array(m, sizeof *rb);
  if (!ra || !rb) TRY(no_memory());
  TRY(average_ranks(s.data_distance, m, ra));
  TRY(average_ranks(s.embedded_distance, m, rb));
  s.spearman = pearson(ra, rb, m);
  *out = s;
  memset(&s, 0, sizeof s);
done:
  datamunge_stats_IsotonicModel_free(&model);
  datamunge_stats_ShepardDiagram_free(&s);
  datamunge_free(ra);
  datamunge_free(rb);
  return st;
}

datamunge_status datamunge_stats_plot_shepard_diagram(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 X,
                                                      datamunge_cmat_f64 Y, datamunge_text title) {
  datamunge_status st;
  datamunge_stats_ShepardDiagram s;
  size_t *o = NULL, *tmp = NULL, m, q, nf = 0;
  double *fx = NULL, *fy = NULL, alpha, size;
  datamunge_plot_RGB col = kBlue;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  memset(&s, 0, sizeof s);
  st = datamunge_stats_shepard_diagram(X, Y, &s);
  if (st != DATAMUNGE_OK) return st;
  m = s.count;
  alpha = 60.0 / sqrt((double)m);
  alpha = alpha < 0.08 ? 0.08 : alpha;
  alpha = 0.8 < alpha ? 0.8 : alpha;
  size = m > 2000 ? 1.8 : 3.0;
  col.alpha = alpha;
  TRY(datamunge_plot_points(p, s.data_distance, m, s.embedded_distance, m, tx(""), col, size));
  o = alloc_array(m, sizeof *o);
  tmp = alloc_array(m, sizeof *tmp);
  fx = alloc_array(2 * m, sizeof *fx);
  fy = alloc_array(2 * m, sizeof *fy);
  if (!o || !tmp || !fx || !fy) TRY(no_memory());
  for (q = 0; q < m; ++q) o[q] = q;
  sort_by_key(o, tmp, m, s.data_distance);
  for (q = 0; q < m; ++q) {
    const double xq = s.data_distance[o[q]], yq = s.disparity[o[q]];
    if (nf && yq != fy[nf - 1]) fx[nf] = xq, fy[nf] = fy[nf - 1], ++nf;
    fx[nf] = xq, fy[nf] = yq, ++nf;
  }
  TRY(datamunge_plot_line(p, fx, nf, fy, nf, tx("isotonic fit"), kOrange, 2.2));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_text_appendf(&sb, "stress-1 %s; Spearman %s; %zu pairs", fv(f1, s.stress1, 3), fv(f2, s.spearman, 3), m);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("distance in the data")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("distance in the embedding")));
done:
  datamunge_stats_ShepardDiagram_free(&s);
  datamunge_free(o);
  datamunge_free(tmp);
  datamunge_free(fx);
  datamunge_free(fy);
  datamunge_text_buffer_free(&sb);
  return st;
}

datamunge_status datamunge_stats_plot_shepard_comparison(datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 X,
                                                         const datamunge_stats_NamedEmbedding* embs, size_t m) {
  size_t e;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_shepard_comparison: no embeddings");
  for (e = 0; e < m; ++e) DATAMUNGE_TRY(datamunge_stats_plot_shepard_diagram(panels[e], X, embs[e].embedding, embs[e].name));
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ dimension selection */

datamunge_status datamunge_stats_euclidean_distances(datamunge_cmat_f64 P, double* D) {
  const size_t n = P.rows;
  size_t i, j;
  for (i = 0; i < n; ++i) D[i * n + i] = 0.0;
  for (i = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j) D[i * n + j] = D[j * n + i] = row_distance(P, i, j);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_dimension_fit(datamunge_cmat_f64 R, const datamunge_cmat_f64* embs, size_t m,
                                               size_t* dimension, double* residual_variance, double* stress1) {
  const size_t n = R.rows;
  datamunge_status st = DATAMUNGE_OK;
  double *ref = NULL, *d = NULL;
  size_t i, j, q, e, np;
  if (R.cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dimension_fit: reference distances must be square");
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dimension_fit: no embeddings");
  np = n ? n * (n - 1) / 2 : 0;
  ref = alloc_array(np, sizeof *ref);
  d = alloc_array(np, sizeof *d);
  if (!ref || !d) TRY(no_memory());
  for (i = 0, q = 0; i < n; ++i)
    for (j = i + 1; j < n; ++j) ref[q++] = cm(R, i, j);
  for (e = 0; e < m; ++e) {
    datamunge_stats_IsotonicModel model;
    double r, num = 0, den = 0;
    if (embs[e].rows != n)
      TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dimension_fit: embedding row count differs from the reference"));
    for (i = 0, q = 0; i < n; ++i)
      for (j = i + 1; j < n; ++j) d[q++] = row_distance(embs[e], i, j);
    r = pearson(ref, d, np);
    memset(&model, 0, sizeof model);
    TRY(datamunge_stats_fit_isotonic(ref, d, np, DATAMUNGE_STATS_ISOTONIC_INCREASING, NULL, 0, &model));
    for (q = 0; q < np; ++q) num += (d[q] - model.fitted[q]) * (d[q] - model.fitted[q]), den += d[q] * d[q];
    datamunge_stats_IsotonicModel_free(&model);
    dimension[e] = embs[e].cols;
    residual_variance[e] = 1.0 - r * r;
    stress1[e] = den > 0 ? sqrt(num / den) : 0.0;
  }
done:
  datamunge_free(ref);
  datamunge_free(d);
  return st;
}

datamunge_status datamunge_stats_plot_dimension_selection(datamunge_plot_PlotBuilder* rv, datamunge_plot_PlotBuilder* stp,
                                                          const datamunge_stats_NamedDimensionFit* fits, size_t nf,
                                                          double threshold) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_text_buffer sub = {0};
  double dmin = 1e300, dmax = 0, top_rv = threshold, top_st = 0, *d = NULL, *ticks = NULL;
  char* tick_text = NULL;
  datamunge_text* labels = NULL;
  size_t m, q, nt = 0, cap = 0;
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (nf == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dimension_selection: no curves");
  datamunge_text_appendf(&sub, "below %s: ", fv(f1, threshold, 3));
  for (m = 0; m < nf; ++m) {
    const datamunge_stats_NamedDimensionFit* f = &fits[m];
    const datamunge_plot_RGB col = datamunge_plot_class_color(m);
    size_t k;
    if (f->n_dimension == 0) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dimension_selection: empty curve"));
    datamunge_free(d);
    d = alloc_array(f->n_dimension, sizeof *d);
    if (!d) TRY(no_memory());
    for (k = 0; k < f->n_dimension; ++k) d[k] = (double)f->dimension[k];
    TRY(datamunge_plot_line(rv, d, f->n_dimension, f->residual_variance, f->n_residual_variance, f->name, col, 2.0));
    TRY(datamunge_plot_points(rv, d, f->n_dimension, f->residual_variance, f->n_residual_variance, tx(""), col, 4.0));
    TRY(datamunge_plot_line(stp, d, f->n_dimension, f->stress1, f->n_stress1, f->name, col, 2.0));
    TRY(datamunge_plot_points(stp, d, f->n_dimension, f->stress1, f->n_stress1, tx(""), col, 4.0));
    if (m) datamunge_text_append(&sub, tx("; "));
    datamunge_text_append(&sub, f->name);
    datamunge_text_append(&sub, tx(": "));
    for (k = 0; k < f->n_dimension; ++k)
      if (f->residual_variance[k] < threshold) break;
    if (k < f->n_dimension) datamunge_text_appendf(&sub, "d = %zu", f->dimension[k]);
    else datamunge_text_append(&sub, tx("none"));
    dmin = d[0] < dmin ? d[0] : dmin;
    dmax = dmax < d[f->n_dimension - 1] ? d[f->n_dimension - 1] : dmax;
  }
  {
    const double xs[2] = {dmin, dmax}, ys[2] = {threshold, threshold};
    TRY(datamunge_plot_line(rv, xs, 2, ys, 2, tx(""), kSlate, 1.0));
  }
  if (sub.failed) TRY(no_memory());
  {
    double v;
    size_t used = 0;
    for (v = dmin; v <= dmax + 1e-9; v += 1) {
      if (nt == cap) {
        size_t nc = cap ? 2 * cap : 16;
        double* nt2 = datamunge_realloc(ticks, nc * sizeof *ticks);
        char* tt;
        if (!nt2) TRY(no_memory());
        ticks = nt2;
        tt = datamunge_realloc(tick_text, nc * 32);
        if (!tt) TRY(no_memory());
        tick_text = tt;
        cap = nc;
      }
      ticks[nt++] = v;
    }
    labels = alloc_array(nt, sizeof *labels);
    if (!labels) TRY(no_memory());
    for (q = 0; q < nt; ++q) {
      const size_t len = datamunge_text_format_double(ticks[q], tick_text + used, 32);
      labels[q] = datamunge_text_n(tick_text + used, len);
      used += 32;
    }
  }
  for (m = 0; m < nf; ++m) {
    for (q = 0; q < fits[m].n_residual_variance; ++q)
      top_rv = top_rv < fits[m].residual_variance[q] ? fits[m].residual_variance[q] : top_rv;
    for (q = 0; q < fits[m].n_stress1; ++q) top_st = top_st < fits[m].stress1[q] ? fits[m].stress1[q] : top_st;
  }
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(rv), 0.0, 1.3 * top_rv + 1e-9));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(stp), 0.0, 1.3 * top_st + 1e-9));
  TRY(datamunge_plot_x_ticks(rv, ticks, nt, labels, nt));
  TRY(set_text(rv, DATAMUNGE_PLOT_X_LABEL, tx("embedding dimension")));
  TRY(datamunge_plot_x_ticks(stp, ticks, nt, labels, nt));
  TRY(set_text(stp, DATAMUNGE_PLOT_X_LABEL, tx("embedding dimension")));
  TRY(set_text(rv, DATAMUNGE_PLOT_TITLE, tx("Residual variance")));
  TRY(set_text(rv, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sub)));
  TRY(set_text(rv, DATAMUNGE_PLOT_Y_LABEL, tx("1 \xe2\x88\x92 R\xc2\xb2 of distances")));
  TRY(set_text(stp, DATAMUNGE_PLOT_TITLE, tx("Stress-1")));
  TRY(set_text(stp, DATAMUNGE_PLOT_Y_LABEL, tx("stress-1 (isotonic)")));
done:
  datamunge_free(d);
  datamunge_free(ticks);
  datamunge_free(tick_text);
  datamunge_free(labels);
  datamunge_text_buffer_free(&sub);
  return st;
}

/* ------------------------------------------------------------------ neighbour graph */

void datamunge_stats_NeighbourGraph_free(datamunge_stats_NeighbourGraph* g) {
  if (!g) return;
  datamunge_free(g->edges);
  memset(g, 0, sizeof *g);
}

/** @brief Stable merge sort of edge pairs (2 entries each) in lexicographic order. */
static void sort_edges(size_t* e, size_t* tmp, size_t n) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, o = i;
      while (a < mid && b < end) {
        const bool take_b = e[2 * b] < e[2 * a] || (e[2 * b] == e[2 * a] && e[2 * b + 1] < e[2 * a + 1]);
        const size_t s = take_b ? b++ : a++;
        tmp[2 * o] = e[2 * s], tmp[2 * o + 1] = e[2 * s + 1], ++o;
      }
      while (a < mid) tmp[2 * o] = e[2 * a], tmp[2 * o + 1] = e[2 * a + 1], ++o, ++a;
      while (b < end) tmp[2 * o] = e[2 * b], tmp[2 * o + 1] = e[2 * b + 1], ++o, ++b;
    }
    memcpy(e, tmp, 2 * n * sizeof *e);
  }
}

datamunge_status datamunge_stats_neighbour_graph(datamunge_cmat_f64 P, size_t k, datamunge_stats_NeighbourGraph* out) {
  const size_t n = P.rows;
  datamunge_status st = DATAMUNGE_OK;
  size_t *e = NULL, *tmp = NULL, *idx = NULL, *itmp = NULL, *parent = NULL, ne, i, j, q, u = 0, comps;
  double* d = NULL;
  if (k < 1 || k >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "neighbour_graph: k must satisfy 1 <= k < n");
  if (n > SIZE_MAX / 2 / k) return no_memory();
  ne = n * k;
  e = alloc_array(2 * ne, sizeof *e);
  tmp = alloc_array(2 * ne, sizeof *tmp);
  idx = alloc_array(n, sizeof *idx);
  itmp = alloc_array(n, sizeof *itmp);
  parent = alloc_array(n, sizeof *parent);
  d = alloc_array(n, sizeof *d);
  if (!e || !tmp || !idx || !itmp || !parent || !d) TRY(no_memory());
  for (i = 0; i < n; ++i) {
    for (j = 0; j < n; ++j) d[j] = j == i ? INFINITY : row_distance(P, i, j);
    for (j = 0; j < n; ++j) idx[j] = j;
    /* The k smallest under (distance, index): a stable sort by distance keeps index order on ties. */
    sort_by_key(idx, itmp, n, d);
    for (q = 0; q < k; ++q) {
      const size_t a = i < idx[q] ? i : idx[q], b = i < idx[q] ? idx[q] : i;
      e[2 * (i * k + q)] = a, e[2 * (i * k + q) + 1] = b;
    }
  }
  sort_edges(e, tmp, ne);
  for (q = 0; q < ne; ++q)
    if (u == 0 || e[2 * q] != e[2 * (u - 1)] || e[2 * q + 1] != e[2 * (u - 1) + 1])
      e[2 * u] = e[2 * q], e[2 * u + 1] = e[2 * q + 1], ++u;
  for (i = 0; i < n; ++i) parent[i] = i;
  comps = n;
  for (q = 0; q < u; ++q) {
    size_t ra = e[2 * q], rb = e[2 * q + 1];
    while (parent[ra] != ra) ra = parent[ra] = parent[parent[ra]];
    while (parent[rb] != rb) rb = parent[rb] = parent[parent[rb]];
    if (ra != rb) parent[ra] = rb, --comps;
  }
  out->k = k;
  out->edges = e;
  out->edge_count = u;
  out->components = comps;
  e = NULL;
done:
  datamunge_free(e);
  datamunge_free(tmp);
  datamunge_free(idx);
  datamunge_free(itmp);
  datamunge_free(parent);
  datamunge_free(d);
  return st;
}

datamunge_stats_NeighbourGraphPlotOptions datamunge_stats_NeighbourGraphPlotOptions_default(void) {
  datamunge_stats_NeighbourGraphPlotOptions o;
  memset(&o, 0, sizeof o);
  o.long_edge_factor = 4.0;
  o.title = tx("Neighbour graph");
  o.x_label = tx("dimension 1");
  o.y_label = tx("dimension 2");
  return o;
}

datamunge_status datamunge_stats_plot_neighbour_graph(datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 V,
                                                      const datamunge_stats_NeighbourGraph* g,
                                                      const datamunge_stats_NeighbourGraphPlotOptions* options) {
  const datamunge_stats_NeighbourGraphPlotOptions def = datamunge_stats_NeighbourGraphPlotOptions_default();
  const datamunge_stats_NeighbourGraphPlotOptions* o = options ? options : &def;
  const size_t n = V.rows, m = g->edge_count;
  datamunge_status st = DATAMUNGE_OK;
  double *len = NULL, *s = NULL, *buf = NULL, *px = NULL, *py = NULL, median = 0;
  size_t *idx = NULL, *tmp = NULL, q, i, nn = 0, nl = 0;
  datamunge_plot_RGB* colors = NULL;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (V.cols < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_neighbour_graph: view needs two columns");
  if (o->n_values != 0 && o->n_values != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_neighbour_graph: one value per point");
  len = alloc_array(m, sizeof *len);
  if (!len) TRY(no_memory());
  for (q = 0; q < m; ++q) {
    const size_t a = g->edges[2 * q], b = g->edges[2 * q + 1];
    if (a >= n || b >= n) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_neighbour_graph: edge index out of range"));
    len[q] = hypot(cm(V, a, 0) - cm(V, b, 0), cm(V, a, 1) - cm(V, b, 1));
  }
  if (m) {
    s = alloc_array(m, sizeof *s);
    idx = alloc_array(m, sizeof *idx);
    tmp = alloc_array(m, sizeof *tmp);
    if (!s || !idx || !tmp) TRY(no_memory());
    for (q = 0; q < m; ++q) idx[q] = q;
    sort_by_key(idx, tmp, m, len);
    median = len[idx[m / 2]];
  }
  /* x0 y0 x1 y1 for normal edges, then the same for long edges. */
  buf = alloc_array(8 * (m ? m : 1), sizeof *buf);
  if (!buf) TRY(no_memory());
  for (q = 0; q < m; ++q) {
    const size_t a = g->edges[2 * q], b = g->edges[2 * q + 1];
    if (len[q] > o->long_edge_factor * median) {
      double* L = buf + 4 * m;
      L[nl] = cm(V, a, 0), L[m + nl] = cm(V, a, 1), L[2 * m + nl] = cm(V, b, 0), L[3 * m + nl] = cm(V, b, 1), ++nl;
    } else {
      buf[nn] = cm(V, a, 0), buf[m + nn] = cm(V, a, 1), buf[2 * m + nn] = cm(V, b, 0), buf[3 * m + nn] = cm(V, b, 1), ++nn;
    }
  }
  if (nn) {
    const datamunge_plot_RGB c = {100, 116, 139, 0.45};
    TRY(datamunge_plot_segments(p, buf, nn, buf + m, nn, buf + 2 * m, nn, buf + 3 * m, nn, c, 0.8));
  }
  px = alloc_array(n, sizeof *px);
  py = alloc_array(n, sizeof *py);
  if (!px || !py) TRY(no_memory());
  for (i = 0; i < n; ++i) px[i] = cm(V, i, 0), py[i] = cm(V, i, 1);
  if (o->n_values != 0) {
    colors = alloc_array(n, sizeof *colors);
    if (!colors) TRY(no_memory());
    TRY(datamunge_plot_value_colors(o->values, n, NULL, 0, NAN, NAN, colors));
    TRY(datamunge_plot_points_colored(p, px, n, py, n, colors, n, 3.0));
  } else {
    TRY(datamunge_plot_points(p, px, n, py, n, tx(""), kBlue, 3.0));
  }
  if (nl) {
    double a = 12.0 / sqrt((double)nl);
    datamunge_plot_RGB c = kOrange;
    const double* L = buf + 4 * m;
    a = a < 0.15 ? 0.15 : a;
    c.alpha = 1.0 < a ? 1.0 : a;
    TRY(datamunge_plot_segments(p, L, nl, L + m, nl, L + 2 * m, nl, L + 3 * m, nl, c, 1.2));
  }
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, o->title));
  datamunge_text_appendf(&sb, "%zu edges (k = %zu), %zu component(s); %zu long edge(s) (> %s\xc3\x97 median)", m, g->k,
                         g->components, nl, fv(f1, o->long_edge_factor, 3));
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, o->x_label));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, o->y_label));
done:
  datamunge_free(len);
  datamunge_free(s);
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(buf);
  datamunge_free(px);
  datamunge_free(py);
  datamunge_free(colors);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ Procrustes */

static void procrustes_fit(datamunge_cmat_f64 E, datamunge_cmat_f64 R, double ex, double ey, double rx, double ry,
                           double flip, double* norm, double* angle) {
  double a = 0, b = 0;
  size_t i;
  for (i = 0; i < E.rows; ++i) {
    const double yx = cm(E, i, 0) - ex, yy = flip * (cm(E, i, 1) - ey), qx = cm(R, i, 0) - rx, qy = cm(R, i, 1) - ry;
    a += yx * qx + yy * qy, b += yx * qy - yy * qx;
  }
  *norm = hypot(a, b);
  *angle = atan2(b, a);
}

datamunge_status datamunge_stats_procrustes_2d(datamunge_cmat_f64 E, datamunge_cmat_f64 R, double* aligned,
                                               datamunge_stats_Procrustes2D* out) {
  const size_t n = E.rows;
  double ex = 0, ey = 0, rx = 0, ry = 0, nd, plain, th0, flipped, th1, flip, theta, trace, syy = 0, srr = 0, c, sn;
  datamunge_stats_Procrustes2D r;
  size_t i;
  if (R.rows != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "procrustes_2d: row counts differ");
  if (n < 2 || E.cols < 2 || R.cols < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "procrustes_2d: need at least two rows and two columns");
  for (i = 0; i < n; ++i) ex += cm(E, i, 0), ey += cm(E, i, 1), rx += cm(R, i, 0), ry += cm(R, i, 1);
  nd = (double)n;
  ex /= nd, ey /= nd, rx /= nd, ry /= nd;
  procrustes_fit(E, R, ex, ey, rx, ry, 1.0, &plain, &th0);
  procrustes_fit(E, R, ex, ey, rx, ry, -1.0, &flipped, &th1);
  r.reflected = flipped > plain + 1e-12;
  flip = r.reflected ? -1.0 : 1.0;
  theta = r.reflected ? th1 : th0;
  trace = plain < flipped ? flipped : plain;
  for (i = 0; i < n; ++i) {
    syy += pow(cm(E, i, 0) - ex, 2) + pow(cm(E, i, 1) - ey, 2);
    srr += pow(cm(R, i, 0) - rx, 2) + pow(cm(R, i, 1) - ry, 2);
  }
  r.scale = syy > 0 ? trace / syy : 1.0;
  r.size_ratio = syy > 0 ? sqrt(srr / syy) : 1.0;
  if (syy > 0 && srr > 0) {
    const double v = 1.0 - trace * trace / (syy * srr);
    r.residual = 0.0 < v ? v : 0.0;
  } else {
    r.residual = 0.0;
  }
  r.rotation_degrees = theta * 180.0 / 3.141592653589793;
  c = cos(theta), sn = sin(theta);
  for (i = 0; i < n; ++i) {
    const double yx = cm(E, i, 0) - ex, yy = flip * (cm(E, i, 1) - ey);
    aligned[2 * i] = rx + r.scale * (c * yx - sn * yy);
    aligned[2 * i + 1] = ry + r.scale * (sn * yx + c * yy);
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_stats_EmbeddingGridOptions datamunge_stats_EmbeddingGridOptions_default(void) {
  datamunge_stats_EmbeddingGridOptions o;
  memset(&o, 0, sizeof o);
  o.align = true;
  o.k = 10;
  return o;
}

datamunge_status datamunge_stats_plot_embedding_grid(datamunge_plot_PlotBuilder* const* panels,
                                                     const datamunge_stats_NamedEmbedding* embs, size_t m,
                                                     const datamunge_stats_EmbeddingGridOptions* options) {
  const datamunge_stats_EmbeddingGridOptions def = datamunge_stats_EmbeddingGridOptions_default();
  const datamunge_stats_EmbeddingGridOptions* o = options ? options : &def;
  datamunge_status st = DATAMUNGE_OK;
  double* shown = NULL;
  datamunge_text_buffer sub = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t n, q, i;
  if (m == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_grid: no embeddings");
  n = embs[0].embedding.rows;
  for (q = 0; q < m; ++q)
    if (embs[q].embedding.rows != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_embedding_grid: embeddings have different row counts");
  shown = alloc_array(2 * n, sizeof *shown);
  if (!shown) TRY(no_memory());
  for (q = 0; q < m; ++q) {
    datamunge_cmat_f64 view = embs[q].embedding;
    datamunge_stats_EmbeddingPlotOptions eo = datamunge_stats_EmbeddingPlotOptions_default();
    bool has_t = false, has_m = false, has_sil = false;
    double tw = 0, sil = 0;
    datamunge_stats_Procrustes2D pr = {0};
    size_t parts = 0;
    if (o->data.rows > 0) {
      TRY(datamunge_stats_trustworthiness(o->data, embs[q].embedding, o->k, &tw));
      has_t = true;
    }
    if (o->align && q > 0) {
      const datamunge_cmat_f64 ref = embs[0].embedding;
      double cx = 0, cy = 0, f;
      TRY(datamunge_stats_procrustes_2d(embs[q].embedding, ref, shown, &pr));
      view = datamunge_cmat_f64_of(shown, n, 2);
      for (i = 0; i < n; ++i) cx += cm(ref, i, 0), cy += cm(ref, i, 1);
      cx /= (double)n, cy /= (double)n;
      f = pr.scale > 0 ? pr.size_ratio / pr.scale : 1.0;
      for (i = 0; i < n; ++i) shown[2 * i] = cx + f * (shown[2 * i] - cx), shown[2 * i + 1] = cy + f * (shown[2 * i + 1] - cy);
      has_m = true;
    }
    eo.groups = o->groups, eo.n_groups = o->n_groups;
    eo.values = o->values, eo.n_values = o->n_values;
    eo.value_label = o->value_label;
    eo.title = embs[q].name;
    TRY(annotated(panels[q], view, &eo, &sil, &has_sil));
    sb_clear(&sub);
    if (has_t) {
      datamunge_text_appendf(&sub, "T(%zu) = %s", o->k, fv(f1, tw, 3));
      ++parts;
    }
    if (o->n_groups != 0 && has_sil) {
      /* The silhouette value as the annotated subtitle prints it, cut at its first space. */
      const char* v = fv(f1, sil, 3);
      const char* sp = strchr(v, ' ');
      datamunge_text_appendf(&sub, "%ssilhouette ", parts ? "; " : "");
      datamunge_text_append(&sub, datamunge_text_n(v, sp ? (size_t)(sp - v) : strlen(v)));
      ++parts;
    }
    if (has_m) {
      datamunge_text_appendf(&sub, "%sm\xc2\xb2 = %s", parts ? "; " : "", fv(f1, pr.residual, 3));
      ++parts;
    }
    if (sub.failed) TRY(no_memory());
    if (parts) TRY(set_text(panels[q], DATAMUNGE_PLOT_SUBTITLE, sb_text(&sub)));
  }
done:
  datamunge_free(shown);
  datamunge_text_buffer_free(&sub);
  return st;
}

/* ------------------------------------------------------------------ optimisation trace */

datamunge_status datamunge_stats_plot_optimization_trace(datamunge_plot_PlotBuilder* const* panels,
                                                         const datamunge_stats_OptimizationTraceView* t,
                                                         const datamunge_text* groups, size_t n_groups) {
  datamunge_status st = DATAMUNGE_OK;
  datamunge_plot_PlotBuilder* loss = panels[0];
  double *it = NULL, lo, hi;
  size_t q, n;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (t->n_loss == 0 || t->n_loss != t->n_iteration)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_optimization_trace: need aligned, non-empty iteration and loss");
  if (t->n_snapshots != t->n_snapshot_iteration)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_optimization_trace: snapshots and snapshot_iteration differ in length");
  n = t->n_iteration;
  it = alloc_array(n, sizeof *it);
  if (!it) TRY(no_memory());
  for (q = 0; q < n; ++q) it[q] = (double)t->iteration[q];
  TRY(datamunge_plot_line(loss, it, n, t->loss, n, tx(""), kBlue, 2.0));
  TRY(datamunge_plot_points(loss, it, n, t->loss, n, tx(""), kBlue, 2.5));
  minmax(t->loss, n, &lo, &hi);
  datamunge_text_append(&sb, t->loss_name);
  datamunge_text_appendf(&sb, ": %s at step %zu", fv(f1, t->loss[0], 4), t->iteration[0]);
  if (t->phase_change > 0) {
    const double xs[2] = {(double)t->phase_change, (double)t->phase_change}, ys[2] = {lo, hi};
    bool found = false;
    size_t at = 0;
    TRY(datamunge_plot_line(loss, xs, 2, ys, 2, t->phase_label.size == 0 ? tx("phase change") : t->phase_label, kSlate,
                            1.2));
    for (q = 0; q < n; ++q)
      if (t->iteration[q] <= t->phase_change) at = q, found = true;
    if (found && at > 0 && at + 1 < n) datamunge_text_appendf(&sb, ", %s at step %zu", fv(f1, t->loss[at], 4), t->iteration[at]);
  }
  if (n > 1) datamunge_text_appendf(&sb, ", %s at step %zu", fv(f1, t->loss[n - 1], 4), t->iteration[n - 1]);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(loss, DATAMUNGE_PLOT_TITLE, tx("Optimisation trace")));
  TRY(set_text(loss, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(loss, DATAMUNGE_PLOT_X_LABEL, tx("steps")));
  TRY(set_text(loss, DATAMUNGE_PLOT_Y_LABEL, t->loss_name));
  if (hi > lo) TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(loss), lo - 0.05 * (hi - lo), hi + 0.3 * (hi - lo)));
  for (q = 0; q < t->n_snapshots; ++q) {
    datamunge_stats_EmbeddingPlotOptions eo = datamunge_stats_EmbeddingPlotOptions_default();
    sb_clear(&sb);
    datamunge_text_appendf(&sb, "after %zu steps", t->snapshot_iteration[q]);
    if (sb.failed) TRY(no_memory());
    eo.groups = groups, eo.n_groups = n_groups;
    eo.title = sb_text(&sb);
    TRY(annotated(panels[1 + q], t->snapshots[q], &eo, NULL, NULL));
  }
done:
  datamunge_free(it);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ eigen spectrum */

/** @brief Labels "{}" of each value (shortest round trip), 32 bytes per label in @p store. */
static datamunge_status number_labels(const double* v, size_t n, char** store, datamunge_text** labels) {
  size_t q;
  *store = alloc_array(n, 32);
  *labels = alloc_array(n, sizeof **labels);
  if (!*store || !*labels) return no_memory();
  for (q = 0; q < n; ++q) {
    const size_t len = datamunge_text_format_double(v[q], *store + 32 * q, 32);
    (*labels)[q] = datamunge_text_n(*store + 32 * q, len);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_eigen_spectrum(datamunge_plot_PlotBuilder* p, const double* ev, size_t n,
                                                     size_t shown, size_t explained, datamunge_text title) {
  datamunge_status st = DATAMUNGE_OK;
  double total = 0, run = 0, first = 0, *pos = NULL, *share = NULL, *cum = NULL;
  size_t positive = 0, q;
  char* store = NULL;
  datamunge_text* labels = NULL;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_eigen_spectrum: no eigenvalues");
  for (q = 0; q < n; ++q) {
    if (!isfinite(ev[q])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_eigen_spectrum: eigenvalues must be finite");
    if (ev[q] > 0) total += ev[q], ++positive;
  }
  if (positive == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_eigen_spectrum: no positive eigenvalue");
  shown = shown < 1 ? 1 : shown;
  shown = n < shown ? n : shown;
  explained = explained < 1 ? 1 : explained;
  explained = n < explained ? n : explained;
  pos = alloc_array(shown, sizeof *pos);
  share = alloc_array(shown, sizeof *share);
  cum = alloc_array(shown, sizeof *cum);
  if (!pos || !share || !cum) TRY(no_memory());
  for (q = 0; q < shown; ++q) {
    const double v = (0.0 < ev[q] ? ev[q] : 0.0) / total * 100.0;
    run += v;
    pos[q] = (double)(q + 1), share[q] = v, cum[q] = run;
  }
  for (q = 0; q < explained; ++q) first += (0.0 < ev[q] ? ev[q] : 0.0) / total * 100.0;
  TRY(datamunge_plot_bars(p, pos, shown, share, shown, tx("eigenvalue share"), kBlue, 0.7));
  TRY(datamunge_plot_line(p, pos, shown, cum, shown, tx("cumulative"), kOrange, 2.0));
  TRY(datamunge_plot_points(p, pos, shown, cum, shown, tx(""), kOrange, 3.5));
  TRY(number_labels(pos, shown, &store, &labels));
  TRY(datamunge_plot_x_ticks(p, pos, shown, labels, shown));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, 125.0));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_text_appendf(&sb, "first %zu explain %s%%; %zu of %zu eigenvalues positive", explained, fv(f1, first, 3),
                         positive, n);
  if (sb.failed) TRY(no_memory());
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("component")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("% of positive eigenvalue total")));
done:
  datamunge_free(pos);
  datamunge_free(share);
  datamunge_free(cum);
  datamunge_free(store);
  datamunge_free(labels);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ projection contours */

datamunge_status datamunge_stats_plot_projection_contours(datamunge_plot_PlotBuilder* const* panels,
                                                          datamunge_stats_BatchProjector project, void* user,
                                                          const double* x, size_t n, const double* y, size_t ny,
                                                          const size_t* comps, size_t ncomps, const datamunge_text* groups,
                                                          size_t n_groups, size_t res) {
  datamunge_status st = DATAMUNGE_OK;
  double x0, x1, y0, y1, px, py, *gx = NULL, *gy = NULL, *grid = NULL, *scores = NULL, *z = NULL, *ax = NULL, *ay = NULL;
  size_t srows = 0, scols = 0, i, j, q, names = 0, *first = NULL, *gid = NULL;
  datamunge_cvec_f64* zrows = NULL;
  datamunge_plot_RGB* div = NULL;
  datamunge_text_buffer sb = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], f2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (n == 0 || n != ny)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "plot_projection_contours: x and y must be non-empty and equal in length");
  if (ncomps == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_projection_contours: no components");
  if (n_groups != 0 && n_groups != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_projection_contours: one group per point");
  res = res < 3 ? 3 : res;
  minmax(x, n, &x0, &x1);
  minmax(y, n, &y0, &y1);
  px = 0.1 * (x1 - x0 + 1e-12), py = 0.1 * (y1 - y0 + 1e-12);
  if (res > SIZE_MAX / 2 / res) return no_memory();
  gx = alloc_array(res, sizeof *gx);
  gy = alloc_array(res, sizeof *gy);
  grid = alloc_array(2 * res * res, sizeof *grid);
  if (!gx || !gy || !grid) TRY(no_memory());
  for (q = 0; q < res; ++q)
    gx[q] = x0 - px + (x1 - x0 + 2 * px) * (double)q / (double)(res - 1),
    gy[q] = y0 - py + (y1 - y0 + 2 * py) * (double)q / (double)(res - 1);
  for (i = 0; i < res; ++i)
    for (j = 0; j < res; ++j) grid[2 * (i * res + j)] = gx[i], grid[2 * (i * res + j) + 1] = gy[j];
  TRY(project(user, datamunge_cmat_f64_of(grid, res * res, 2), &scores, &srows, &scols));
  if (srows != res * res)
    TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_projection_contours: projector returned the wrong number of rows"));
  first = alloc_array(n_groups, sizeof *first);
  gid = alloc_array(n_groups, sizeof *gid);
  z = alloc_array(res * res, sizeof *z);
  zrows = alloc_array(res, sizeof *zrows);
  ax = alloc_array(n, sizeof *ax);
  ay = alloc_array(n, sizeof *ay);
  div = alloc_array(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, sizeof *div);
  if (!first || !gid || !z || !zrows || !ax || !ay || !div) TRY(no_memory());
  names = distinct_names(groups, n_groups, first, gid);
  TRY(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, div));
  for (q = 0; q < ncomps; ++q) {
    const size_t c = comps[q];
    datamunge_plot_PlotBuilder* p = panels[q];
    datamunge_plot_FilledContourOptions fo = datamunge_plot_FilledContourOptions_default();
    double lo = 1e300, hi = -1e300;
    if (c >= scols) TRY(datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_projection_contours: component out of range"));
    for (i = 0; i < res; ++i) {
      for (j = 0; j < res; ++j) {
        const double v = scores[(i * res + j) * scols + c];
        z[i * res + j] = v;
        lo = v < lo ? v : lo;
        hi = hi < v ? v : hi;
      }
      zrows[i] = datamunge_cvec_f64_of(z + i * res, res);
    }
    if (hi > lo) {
      TRY(datamunge_plot_ColorScale_diverging(lo, hi, lo < 0 && hi > 0 ? 0.0 : 0.5 * (lo + hi), div,
                                              DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, &fo.scale));
      fo.has_scale = true;
    }
    TRY(datamunge_plot_add_filled_contours(p, gx, res, gy, res, zrows, res, &fo));
    if (n_groups == 0) {
      TRY(datamunge_plot_points(p, x, n, y, n, tx(""), kInk, 3.0));
    } else {
      size_t g;
      for (g = 0; g < names; ++g) {
        size_t cnt = 0;
        for (i = 0; i < n; ++i)
          if (gid[i] == g) ax[cnt] = x[i], ay[cnt++] = y[i];
        TRY(datamunge_plot_points(p, ax, cnt, ay, cnt, groups[first[g]], datamunge_plot_class_color(g), 3.5));
      }
    }
    TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), gx[0], gx[res - 1]));
    TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), gy[0], gy[res - 1]));
    sb_clear(&sb);
    datamunge_text_appendf(&sb, "component %zu", c + 1);
    if (sb.failed) TRY(no_memory());
    TRY(set_text(p, DATAMUNGE_PLOT_TITLE, sb_text(&sb)));
    sb_clear(&sb);
    datamunge_text_appendf(&sb, "range %s to %s over the window", fv(f1, lo, 3), fv(f2, hi, 3));
    if (sb.failed) TRY(no_memory());
    TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sb)));
    TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("input 1")));
    TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("input 2")));
  }
done:
  datamunge_free(gx);
  datamunge_free(gy);
  datamunge_free(grid);
  datamunge_free(scores);
  datamunge_free(z);
  datamunge_free(zrows);
  datamunge_free(ax);
  datamunge_free(ay);
  datamunge_free(first);
  datamunge_free(gid);
  datamunge_free(div);
  datamunge_text_buffer_free(&sb);
  return st;
}

/* ------------------------------------------------------------------ diffusion maps */

datamunge_status datamunge_stats_plot_diffusion_decay(datamunge_plot_PlotBuilder* p, const double* ev, size_t n,
                                                      const double* times, size_t nt, double delta) {
  datamunge_status st = DATAMUNGE_OK;
  double *k = NULL, *y = NULL;
  char* store = NULL;
  datamunge_text* labels = NULL;
  datamunge_text_buffer sub = {0}, lab = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t q, a;
  if (n == 0 || nt == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_decay: need eigenvalues and times");
  if (!(delta > 0 && delta < 1)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_decay: delta must be in (0, 1)");
  for (q = 0; q < n; ++q)
    if (!(ev[q] >= 0 && ev[q] <= 1))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_decay: eigenvalues must be in [0, 1]");
  for (q = 0; q < nt; ++q)
    if (!(times[q] >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_decay: times must be nonnegative");
  k = alloc_array(n, sizeof *k);
  y = alloc_array(n, sizeof *y);
  if (!k || !y) TRY(no_memory());
  for (q = 0; q < n; ++q) k[q] = (double)(q + 1);
  datamunge_text_appendf(&sub, "\xce\xb4 = %s: ", fv(f1, delta, 3));
  for (a = 0; a < nt; ++a) {
    const double first = pow(ev[0], times[a]);
    const datamunge_plot_RGB col = datamunge_plot_class_color(a);
    size_t kept = 0;
    for (q = 0; q < n; ++q) {
      const double pv = pow(ev[q], times[a]);
      y[q] = pv;
      kept += pv >= delta * first;
    }
    sb_clear(&lab);
    datamunge_text_appendf(&lab, "t = %s", fv(f1, times[a], 4));
    if (lab.failed) TRY(no_memory());
    TRY(datamunge_plot_line(p, k, n, y, n, sb_text(&lab), col, 2.0));
    TRY(datamunge_plot_points(p, k, n, y, n, tx(""), col, 4.0));
    datamunge_text_appendf(&sub, "%st = %s keeps %zu", a ? "; " : "", f1, kept);
  }
  if (sub.failed) TRY(no_memory());
  TRY(number_labels(k, n, &store, &labels));
  TRY(datamunge_plot_x_ticks(p, k, n, labels, n));
  TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0.0, 1.3));
  TRY(set_text(p, DATAMUNGE_PLOT_TITLE, tx("Eigenvalue decay")));
  TRY(set_text(p, DATAMUNGE_PLOT_SUBTITLE, sb_text(&sub)));
  TRY(set_text(p, DATAMUNGE_PLOT_X_LABEL, tx("nontrivial mode k")));
  TRY(set_text(p, DATAMUNGE_PLOT_Y_LABEL, tx("\xce\xbb_k^t")));
done:
  datamunge_free(k);
  datamunge_free(y);
  datamunge_free(store);
  datamunge_free(labels);
  datamunge_text_buffer_free(&sub);
  datamunge_text_buffer_free(&lab);
  return st;
}

datamunge_status datamunge_stats_plot_diffusion_coordinates(datamunge_plot_PlotBuilder* const* panels, datamunge_cmat_f64 psi,
                                                            const double* ev, size_t nev, const double* times, size_t nt,
                                                            const datamunge_text* groups, size_t n_groups,
                                                            const double* values, size_t n_values,
                                                            datamunge_text value_label) {
  const size_t n = psi.rows;
  datamunge_status st = DATAMUNGE_OK;
  double lim = 0, *e = NULL;
  size_t a, i;
  datamunge_text_buffer title = {0}, sub = {0};
  char f1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  if (psi.cols < 2 || nev < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_coordinates: need two coordinates and two eigenvalues");
  if (nt == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_coordinates: no times");
  if (n_groups != 0 && n_groups != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_coordinates: one group per point");
  if (n_values != 0 && n_values != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_coordinates: one value per point");
  for (a = 0; a < nt; ++a) {
    double s1, s2;
    if (!(times[a] >= 0))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_diffusion_coordinates: times must be nonnegative");
    s1 = pow(ev[0], times[a]), s2 = pow(ev[1], times[a]);
    for (i = 0; i < n; ++i) {
      const double e0 = fabs(s1 * cm(psi, i, 0)), e1 = fabs(s2 * cm(psi, i, 1));
      if (lim < e0) lim = e0;
      if (lim < e1) lim = e1;
    }
  }
  lim = lim > 0 ? 1.08 * lim : 1.0;
  e = alloc_array(2 * n, sizeof *e);
  if (!e) TRY(no_memory());
  for (a = 0; a < nt; ++a) {
    datamunge_stats_EmbeddingPlotOptions o = datamunge_stats_EmbeddingPlotOptions_default();
    const double s1 = pow(ev[0], times[a]), s2 = pow(ev[1], times[a]);
    const double window[4] = {-lim, lim, -lim, (n_groups == 0 ? 1.0 : 1.35) * lim};
    for (i = 0; i < n; ++i) e[2 * i] = s1 * cm(psi, i, 0), e[2 * i + 1] = s2 * cm(psi, i, 1);
    if (n_groups != 0) o.groups = groups, o.n_groups = n_groups;
    else o.values = values, o.n_values = n_values, o.value_label = value_label;
    sb_clear(&title);
    datamunge_text_appendf(&title, "t = %s", fv(f1, times[a], 4));
    if (title.failed) TRY(no_memory());
    o.title = sb_text(&title);
    o.x_label = tx("\xce\xbb" "1^t \xcf\x88" "1");
    o.y_label = tx("\xce\xbb" "2^t \xcf\x88" "2");
    o.window = window, o.n_window = 4;
    TRY(annotated(panels[a], datamunge_cmat_f64_of(e, n, 2), &o, NULL, NULL));
    sb_clear(&sub);
    datamunge_text_appendf(&sub, "axis 2 / axis 1 scale %s", fv(f1, pow(ev[1] / ev[0], times[a]), 3));
    if (sub.failed) TRY(no_memory());
    TRY(set_text(panels[a], DATAMUNGE_PLOT_SUBTITLE, sb_text(&sub)));
  }
done:
  datamunge_free(e);
  datamunge_text_buffer_free(&title);
  datamunge_text_buffer_free(&sub);
  return st;
}
