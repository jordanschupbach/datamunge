/** @file som_plots.c
 *  @brief SOM U-matrix, component planes and hit counts (C port of som_plots.cpp).
 */
#include <datamunge/algorithms/som_plots.h>

#include <datamunge/algorithms/self_organizing_map.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

/** @brief Room for the decimal text of a size_t. */
#define INDEX_SIZE 24
/** @brief Room for "<hits> (c<label>)". */
#define CELL_SIZE 48

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "som plots: out of memory"); }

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

/** @brief format_value() into @p buffer (DATAMUNGE_PLOT_FORMAT_VALUE_SIZE bytes). */
static const char* fv(double value, int digits, char* buffer) {
  datamunge_plot_format_value(value, digits, buffer, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
  return buffer;
}

/** @brief The C++ shape checks of the codebook. */
static datamunge_status check(const datamunge_algorithms_SOMCodebookView* s) {
  size_t u;
  if (s->rows == 0 || s->cols == 0 || s->n_weights != s->rows * s->cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "som plots: codebook size disagrees with the grid");
  for (u = 0; u < s->n_weights; ++u)
    if (s->weights[u].size != s->dim)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "som plots: codebook vector of the wrong dimension");
  return DATAMUNGE_OK;
}

/** @brief Library-allocated texts "0", "1", ..., "n-1": @p store holds the characters. */
static datamunge_status indices(size_t n, char** store, datamunge_text** out) {
  size_t i;
  *store = NULL, *out = NULL;
  if (n > SIZE_MAX / INDEX_SIZE) return no_memory();
  *store = (char*)datamunge_alloc(n * INDEX_SIZE + 1);
  *out = (datamunge_text*)datamunge_alloc((n + 1) * sizeof(datamunge_text));
  if (!*store || !*out) {
    datamunge_free(*store);
    datamunge_free(*out);
    *store = NULL, *out = NULL;
    return no_memory();
  }
  for (i = 0; i < n; ++i) {
    char* s = *store + i * INDEX_SIZE;
    const int len = datamunge_text_snprintf(s, INDEX_SIZE, "%zu", i);
    (*out)[i] = datamunge_text_n(s, (size_t)len);
  }
  return DATAMUNGE_OK;
}

/** @brief Best-matching unit (r * cols + c) of every input, as the C++ som_bmu() finds it. */
static datamunge_status bmu_all(const datamunge_algorithms_SOMCodebookView* s, const datamunge_cvec_f64* data, size_t n,
                                size_t* unit) {
  datamunge_algorithms_SelfOrganizingMap model;
  double *flat = NULL, *x;
  size_t u, k, i;
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return DATAMUNGE_OK;
  if (s->dim > SIZE_MAX / sizeof(double) / (s->n_weights + 1) - 1) return no_memory();
  flat = (double*)datamunge_alloc((s->n_weights + 1) * s->dim * sizeof(double) + sizeof(double));
  if (!flat) return no_memory();
  x = flat + s->n_weights * s->dim;
  for (u = 0; u < s->n_weights; ++u)
    for (k = 0; k < s->dim; ++k) flat[u * s->dim + k] = datamunge_cvec_f64_get(s->weights[u], k);
  model.rows = s->rows, model.cols = s->cols, model.dim = s->dim, model.weights = flat;
  for (i = 0; i < n; ++i) {
    size_t r = 0, c = 0;
    if (data[i].size != s->dim) {
      TRY_GOTO(datamunge_algorithms_som_check_model(&model, datamunge_algorithms_SOMOptions_default()));
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: ragged input");
      goto done;
    }
    for (k = 0; k < s->dim; ++k) x[k] = datamunge_cvec_f64_get(data[i], k);
    TRY_GOTO(datamunge_algorithms_som_bmu(&model, x, &r, &c));
    unit[i] = r * s->cols + c;
  }
done:
  datamunge_free(flat);
  return st;
}

/** @brief Euclidean distance between codebook vectors @p a and @p b. */
static double dist(const datamunge_algorithms_SOMCodebookView* s, size_t a, size_t b) {
  double d = 0;
  size_t k;
  for (k = 0; k < s->dim; ++k) {
    const double e = datamunge_cvec_f64_get(s->weights[a], k) - datamunge_cvec_f64_get(s->weights[b], k);
    d += e * e;
  }
  return sqrt(d);
}

datamunge_status datamunge_algorithms_som_u_matrix(const datamunge_algorithms_SOMCodebookView* s, double** out) {
  size_t r, c;
  double* u;
  *out = NULL;
  DATAMUNGE_TRY(check(s));
  if (s->rows * s->cols < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "som_u_matrix: need at least two units");
  if (s->n_weights > SIZE_MAX / sizeof(double)) return no_memory();
  u = (double*)datamunge_alloc(s->n_weights * sizeof(double));
  if (!u) return no_memory();
  for (r = 0; r < s->rows; ++r)
    for (c = 0; c < s->cols; ++c) {
      const size_t self = r * s->cols + c;
      double sum = 0;
      int n = 0;
      if (r > 0) sum += dist(s, self, (r - 1) * s->cols + c), ++n;
      if (r + 1 < s->rows) sum += dist(s, self, (r + 1) * s->cols + c), ++n;
      if (c > 0) sum += dist(s, self, r * s->cols + c - 1), ++n;
      if (c + 1 < s->cols) sum += dist(s, self, r * s->cols + c + 1), ++n;
      u[self] = sum / n;
    }
  *out = u;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_som_hit_counts(const datamunge_algorithms_SOMCodebookView* s,
                                                    const datamunge_cvec_f64* data, size_t n, size_t** out) {
  size_t *h = NULL, *unit = NULL, i;
  datamunge_status st = DATAMUNGE_OK;
  *out = NULL;
  DATAMUNGE_TRY(check(s));
  if (s->n_weights > SIZE_MAX / sizeof(size_t) || n > SIZE_MAX / sizeof(size_t)) return no_memory();
  h = (size_t*)datamunge_alloc(s->n_weights * sizeof(size_t) + 1);
  unit = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  if (!h || !unit) {
    st = no_memory();
    goto done;
  }
  for (i = 0; i < s->n_weights; ++i) h[i] = 0;
  TRY_GOTO(bmu_all(s, data, n, unit));
  for (i = 0; i < n; ++i) ++h[unit[i]];
  *out = h, h = NULL;
done:
  datamunge_free(h);
  datamunge_free(unit);
  return st;
}

/** @brief Heatmap options with the grid's index labels on both axes. */
static datamunge_plot_HeatmapOptions grid_options(const datamunge_text* row_labels, size_t rows,
                                                  const datamunge_text* col_labels, size_t cols) {
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  o.row_labels = row_labels, o.n_row_labels = rows;
  o.col_labels = col_labels, o.n_col_labels = cols;
  o.has_scale = true;
  return o;
}

/** @brief Sequential scale over viridis(256) into @p o (palette in @p palette). */
static datamunge_status viridis_scale(double low, double high, datamunge_plot_RGB** palette,
                                      datamunge_plot_HeatmapOptions* o) {
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(low, high, NULL, 0, &o->scale));
  *palette = (datamunge_plot_RGB*)datamunge_alloc(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE * sizeof(datamunge_plot_RGB));
  if (!*palette) return no_memory();
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, *palette));
  o->scale.palette = *palette, o->scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_plot_som_u_matrix(datamunge_plot_PlotBuilder* p,
                                                       const datamunge_algorithms_SOMCodebookView* s) {
  double *u = NULL, *all = NULL, *tmp, med;
  size_t n, i, width;
  char *rs = NULL, *cs = NULL;
  datamunge_text *rl = NULL, *cl = NULL;
  datamunge_cvec_f64* z = NULL;
  datamunge_plot_RGB* palette = NULL;
  datamunge_plot_HeatmapOptions o;
  char v1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v3[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_algorithms_som_u_matrix(s, &u));
  n = s->n_weights;
  all = n <= SIZE_MAX / sizeof(double) / 2 ? (double*)datamunge_alloc(2 * n * sizeof(double)) : NULL;
  z = (datamunge_cvec_f64*)datamunge_alloc(s->rows * sizeof(datamunge_cvec_f64));
  if (!all || !z) {
    st = no_memory();
    goto done;
  }
  tmp = all + n;
  memcpy(all, u, n * sizeof(double));
  /* Stable merge sort by <. */
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) tmp[k++] = all[r] < all[l] ? all[r++] : all[l++];
      while (l < mid) tmp[k++] = all[l++];
      while (r < end) tmp[k++] = all[r++];
    }
    memcpy(all, tmp, n * sizeof(double));
  }
  med = n % 2 ? all[n / 2] : 0.5 * (all[n / 2 - 1] + all[n / 2]);
  TRY_GOTO(indices(s->rows, &rs, &rl));
  TRY_GOTO(indices(s->cols, &cs, &cl));
  o = grid_options(rl, s->rows, cl, s->cols);
  TRY_GOTO(viridis_scale(all[0], all[n - 1], &palette, &o));
  o.color_bar_label = datamunge_text_of("distance");
  for (i = 0; i < s->rows; ++i) z[i] = datamunge_cvec_f64_of(u + i * s->cols, s->cols);
  TRY_GOTO(datamunge_plot_heatmap(p, z, s->rows, &o));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("U-matrix")));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "mean neighbour distance %s to %s; median %s", fv(all[0], 3, v1),
                     fv(all[n - 1], 3, v2), fv(med, 3, v3)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("map column")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("map row")));
done:
  datamunge_free(u);
  datamunge_free(all);
  datamunge_free(z);
  datamunge_free(rs);
  datamunge_free(cs);
  datamunge_free(rl);
  datamunge_free(cl);
  datamunge_free(palette);
  return st;
}

datamunge_status datamunge_algorithms_som_component_grid(const datamunge_algorithms_SOMCodebookView* s, size_t n_names,
                                                        size_t columns, size_t* layout_rows, size_t* layout_cols) {
  size_t cols;
  DATAMUNGE_TRY(check(s));
  if (n_names != 0 && n_names != s->dim)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_som_component_planes: one name per dimension");
  cols = columns == 0 ? s->dim : (columns < s->dim ? columns : s->dim);
  *layout_cols = cols;
  *layout_rows = cols ? (s->dim + cols - 1) / cols : 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_plot_som_component_plane(datamunge_plot_PlotBuilder* p,
                                                              const datamunge_algorithms_SOMCodebookView* s,
                                                              const datamunge_text* names, size_t n_names, size_t k) {
  size_t lr, lc, r, c;
  double lo = 1e300, hi = -1e300, *z = NULL;
  char *rs = NULL, *cs = NULL;
  datamunge_text *rl = NULL, *cl = NULL;
  datamunge_cvec_f64* rows = NULL;
  datamunge_plot_RGB* palette = NULL;
  datamunge_plot_HeatmapOptions o;
  char v1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_algorithms_som_component_grid(s, n_names, 0, &lr, &lc));
  if (k >= s->dim) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "plot_som_component_planes: dimension out of range");
  if (s->n_weights > SIZE_MAX / sizeof(double)) return no_memory();
  z = (double*)datamunge_alloc(s->n_weights * sizeof(double));
  rows = (datamunge_cvec_f64*)datamunge_alloc(s->rows * sizeof(datamunge_cvec_f64));
  if (!z || !rows) {
    st = no_memory();
    goto done;
  }
  for (r = 0; r < s->rows; ++r) {
    for (c = 0; c < s->cols; ++c) {
      const double v = datamunge_cvec_f64_get(s->weights[r * s->cols + c], k);
      z[r * s->cols + c] = v, lo = v < lo ? v : lo, hi = hi < v ? v : hi;
    }
    rows[r] = datamunge_cvec_f64_of(z + r * s->cols, s->cols);
  }
  TRY_GOTO(indices(s->rows, &rs, &rl));
  TRY_GOTO(indices(s->cols, &cs, &cl));
  o = grid_options(rl, s->rows, cl, s->cols);
  TRY_GOTO(viridis_scale(lo, hi == lo ? lo + 1 : hi, &palette, &o));
  TRY_GOTO(datamunge_plot_heatmap(p, rows, s->rows, &o));
  if (n_names) TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, names[k]));
  else TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_TITLE, "x%zu", k + 1));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%s to %s", fv(lo, 3, v1), fv(hi, 3, v2)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("map column")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("map row")));
done:
  datamunge_free(z);
  datamunge_free(rows);
  datamunge_free(rs);
  datamunge_free(cs);
  datamunge_free(rl);
  datamunge_free(cl);
  datamunge_free(palette);
  return st;
}

datamunge_status datamunge_algorithms_plot_som_hits(datamunge_plot_PlotBuilder* p,
                                                   const datamunge_algorithms_SOMCodebookView* s,
                                                   const datamunge_cvec_f64* data, size_t n, const int* labels,
                                                   size_t n_labels) {
  const int lab = n_labels != 0;
  size_t units, i, used = 0, most = 0, width, agree = 0;
  size_t *unit = NULL, *order = NULL, *tmp, *sizes = NULL;
  double* z = NULL;
  int* major = NULL;
  char *cells = NULL, *rs = NULL, *cs = NULL;
  datamunge_text *text = NULL, *rl = NULL, *cl = NULL;
  datamunge_cvec_f64* rows = NULL;
  datamunge_plot_RGB* palette = NULL;
  datamunge_plot_HeatmapOptions o;
  datamunge_text_buffer sub = {0};
  char v[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  DATAMUNGE_TRY(check(s));
  if (lab && n_labels != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_som_hits: one label per input");
  units = s->n_weights;
  if (units > SIZE_MAX / CELL_SIZE || n > SIZE_MAX / sizeof(size_t) / 2) return no_memory();
  z = (double*)datamunge_alloc(units * sizeof(double));
  major = (int*)datamunge_alloc(units * sizeof(int));
  cells = (char*)datamunge_alloc(units * CELL_SIZE);
  text = (datamunge_text*)datamunge_alloc(units * sizeof(datamunge_text));
  sizes = (size_t*)datamunge_alloc(s->rows * sizeof(size_t));
  rows = (datamunge_cvec_f64*)datamunge_alloc(s->rows * sizeof(datamunge_cvec_f64));
  unit = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  order = (size_t*)datamunge_alloc(2 * n * sizeof(size_t) + 1);
  if (!z || !major || !cells || !text || !sizes || !rows || !unit || !order) {
    st = no_memory();
    goto done;
  }
  tmp = order + n;
  for (i = 0; i < units; ++i) z[i] = 0.0, major[i] = 0;
  TRY_GOTO(bmu_all(s, data, n, unit));
  for (i = 0; i < n; ++i) z[unit[i]] += 1, order[i] = i;
  if (lab) {
    /* Inputs by (unit, label), stably; each unit's majority is its first most frequent label. */
    for (width = 1; width < n; width *= 2) {
      for (i = 0; i < n; i += 2 * width) {
        const size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
        size_t l = i, r = mid, k = i;
        while (l < mid && r < end) {
          const size_t a = order[r], b = order[l];
          const int less = unit[a] != unit[b] ? unit[a] < unit[b] : labels[a] < labels[b];
          tmp[k++] = less ? order[r++] : order[l++];
        }
        while (l < mid) tmp[k++] = order[l++];
        while (r < end) tmp[k++] = order[r++];
      }
      memcpy(order, tmp, n * sizeof(size_t));
    }
    for (i = 0; i < n;) {
      const size_t u = unit[order[i]];
      size_t best = 0;
      while (i < n && unit[order[i]] == u) {
        const int label = labels[order[i]];
        size_t count = 0;
        while (i < n && unit[order[i]] == u && labels[order[i]] == label) ++count, ++i;
        if (count > best) best = count, major[u] = label;
      }
    }
  }
  for (i = 0; i < units; ++i) {
    const size_t h = (size_t)z[i];
    char* cell = cells + i * CELL_SIZE;
    used += h > 0, most = most < h ? h : most;
    text[i] = datamunge_text_n(cell, 0);
    if (h == 0) continue;
    if (lab) text[i].size = (size_t)datamunge_text_snprintf(cell, CELL_SIZE, "%zu (c%d)", h, major[i]);
    else text[i].size = (size_t)datamunge_text_snprintf(cell, CELL_SIZE, "%zu", h);
  }
  for (i = 0; i < s->rows; ++i) sizes[i] = s->cols, rows[i] = datamunge_cvec_f64_of(z + i * s->cols, s->cols);
  TRY_GOTO(indices(s->rows, &rs, &rl));
  TRY_GOTO(indices(s->cols, &cs, &cl));
  o = grid_options(rl, s->rows, cl, s->cols);
  TRY_GOTO(viridis_scale(0.0, 1.0 < (double)most ? (double)most : 1.0, &palette, &o));
  o.cell_text = text, o.cell_text_row_sizes = sizes, o.cell_text_rows = s->rows;
  o.color_bar_label = datamunge_text_of("hits");
  TRY_GOTO(datamunge_plot_heatmap(p, rows, s->rows, &o));
  datamunge_text_appendf(&sub, "%zu inputs on %zu of %zu units (%zu empty); most hits %zu", n, used, units,
                         units - used, most);
  if (lab && n) {
    for (i = 0; i < n; ++i) agree += major[unit[i]] == labels[i];
    datamunge_text_appendf(&sub, "; purity %s%%", fv(100.0 * (double)agree / (double)n, 3, v));
  }
  if (sub.failed) {
    st = no_memory();
    goto done;
  }
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Hit counts")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(sub.data ? sub.data : "", sub.size)));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("map column")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("map row")));
done:
  datamunge_text_buffer_free(&sub);
  datamunge_free(z);
  datamunge_free(major);
  datamunge_free(cells);
  datamunge_free(text);
  datamunge_free(sizes);
  datamunge_free(rows);
  datamunge_free(unit);
  datamunge_free(order);
  datamunge_free(rs);
  datamunge_free(cs);
  datamunge_free(rl);
  datamunge_free(cl);
  datamunge_free(palette);
  return st;
}
