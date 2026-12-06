/** @file margin_plots.c
 *  @brief Native classifier margin, validation and weight figures.
 */
#include <datamunge/stats/margin_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <string.h>

/** @brief Outline and foreground ink. */
static const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;
/** @brief Neutral reference lines. */
static const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY;

/** @brief Reports incompatible plot data. */
static datamunge_status invalid(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }

/** @brief Reports unavailable figure workspace. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "margin plots: out of memory"); }

/** @brief Allocates a vector and guards the byte multiplication. */
static void* array(size_t n, size_t bytes) {
  if (n > SIZE_MAX / bytes) return NULL;
  return datamunge_alloc((n ? n : 1) * bytes);
}

/** @brief Checks a view borrowed by a plotting verb requiring packed coordinates. */
static int contiguous(datamunge_cvec_f64 x) { return !x.size || (x.data && (x.size == 1 || x.stride == 1)); }

/** @brief A C text view of a formatted value, using the shared heatmap formatter. */
static datamunge_text formatted(double value, int digits, char buffer[64]) {
  datamunge_plot_format_value(value, digits, buffer, 64);
  return datamunge_text_of(buffer);
}

/** @brief Assigns a title and axis labels. */
static datamunge_status captions(datamunge_plot_PlotBuilder* p, datamunge_text title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, y);
}

/** @brief Sets a subtitle from a completed text buffer. */
static datamunge_status subtitle(datamunge_plot_PlotBuilder* p, const datamunge_text_buffer* s) {
  if (s->failed) return no_memory();
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, (datamunge_text){s->data, s->size});
}

/** @brief Fixes the two axis ranges in the original validation order. */
static datamunge_status limits(datamunge_plot_PlotBuilder* p, double x0, double x1, double y0, double y1) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x0, x1));
  return datamunge_plot_PlotSettings_set_y_limits(settings, y0, y1);
}

/** @brief Reads the last coordinate of a nonempty packed axis. */
static double last(datamunge_cvec_f64 x) { return x.data[x.size - 1]; }

/** @brief Returns the first argument on ties or unordered comparisons, matching std::max. */
static double maximum(double a, double b) { return a < b ? b : a; }

/** @brief Draws runs of the same sign as a shaded grid under the contours. */
static datamunge_status shade_margin(datamunge_plot_PlotBuilder* p, const datamunge_stats_MarginPlot* in) {
  const datamunge_cvec_f64 x = in->grid_x, y = in->grid_y;
  const datamunge_plot_RGB negative = {219, 234, 254, 1.0}, positive = {254, 226, 226, 1.0};
  for (size_t j = 0; j < y.size; ++j) {
    const double y0 = j ? 0.5 * (y.data[j - 1] + y.data[j]) : y.data[0];
    const double y1 = j + 1 < y.size ? 0.5 * (y.data[j] + y.data[j + 1]) : last(y);
    const datamunge_cvec_f64 f = in->decision[j];
    size_t start = 0;
    for (size_t i = 1; i <= x.size; ++i) {
      const bool pos = datamunge_cvec_f64_get(f, start) >= 0.0;
      if (i < x.size && (datamunge_cvec_f64_get(f, i) >= 0.0) == pos) continue;
      const double x0 = start ? 0.5 * (x.data[start - 1] + x.data[start]) : x.data[0];
      const double x1 = i < x.size ? 0.5 * (x.data[i - 1] + x.data[i]) : last(x);
      const double px[] = {x0, x1, x1, x0}, py[] = {y0, y0, y1, y1};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, pos ? positive : negative, true));
      start = i;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Draws one margin contour. */
static datamunge_status contour(datamunge_plot_PlotBuilder* p, const datamunge_stats_MarginPlot* in,
                                double level, datamunge_plot_RGB color, double stroke) {
  return datamunge_plot_contour(p, in->grid_x.data, in->grid_x.size, in->grid_y.data, in->grid_y.size,
      in->decision, in->decision_rows, level, color, stroke);
}

/** @brief Collects one sign's points and emits their scatter layer. */
static datamunge_status signed_points(datamunge_plot_PlotBuilder* p, datamunge_cvec_f64 x, datamunge_cvec_f64 y,
    datamunge_cvec_i32 labels, int sign, datamunge_text name, double alpha, double size, bool skip_empty, double* xy) {
  size_t n = 0;
  double* py = xy + x.size;
  for (size_t i = 0; i < x.size; ++i) {
    if (datamunge_cvec_i32_get(labels, i) != sign) continue;
    xy[n] = datamunge_cvec_f64_get(x, i);
    py[n++] = datamunge_cvec_f64_get(y, i);
  }
  const datamunge_plot_RGB color = sign < 0 ? (datamunge_plot_RGB){37, 99, 235, alpha}
                                           : (datamunge_plot_RGB){220, 38, 38, alpha};
  if (!n && skip_empty) return DATAMUNGE_OK;
  return datamunge_plot_points(p, xy, n, py, n, name, color, size);
}

/** @brief Draws margin observations and their annotations, using one coordinate buffer. */
static datamunge_status margin_points(datamunge_plot_PlotBuilder* p, const datamunge_stats_MarginPlot* in, double* xy) {
  size_t support = 0, inside = 0;
  double* py = xy + in->x.size;
  for (size_t i = 0; i < in->x.size; ++i) {
    if (in->support.size && datamunge_cvec_u8_get(in->support, i)) {
      xy[support] = datamunge_cvec_f64_get(in->x, i);
      py[support++] = datamunge_cvec_f64_get(in->y, i);
    }
    if (in->point_f.size && datamunge_cvec_i32_get(in->sign, i) * datamunge_cvec_f64_get(in->point_f, i) < 1.0 - 1e-9)
      ++inside;
  }
  if (support)
    DATAMUNGE_TRY(datamunge_plot_points(p, xy, support, py, support, datamunge_text_of(""), ink, 8.5));
  DATAMUNGE_TRY(signed_points(p, in->x, in->y, in->sign, -1, in->negative_name, 0.9, 5.0, false, xy));
  DATAMUNGE_TRY(signed_points(p, in->x, in->y, in->sign, 1, in->positive_name, 0.9, 5.0, false, xy));
  char s[128];
  if (in->point_f.size)
    datamunge_text_snprintf(s, sizeof s, "%zu support vectors; %zu points inside the margin", support, inside);
  else
    datamunge_text_snprintf(s, sizeof s, "%zu support vectors", support);
  DATAMUNGE_TRY(captions(p, in->title, in->x_label, in->y_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s)));
  return limits(p, in->grid_x.data[0], last(in->grid_x), in->grid_y.data[0], last(in->grid_y));
}

datamunge_status datamunge_stats_plot_margin(datamunge_plot_PlotBuilder* plot, const datamunge_stats_MarginPlot* input) {
  if (!plot || !input || !contiguous(input->grid_x) || !contiguous(input->grid_y) ||
      input->grid_x.size < 2 || input->grid_y.size < 2 ||
      input->decision_rows != input->grid_y.size || !input->decision)
    return invalid("plot_margin: f must be indexed [y][x] over the grid");
  for (size_t i = 0; i < input->decision_rows; ++i)
    if (input->decision[i].size != input->grid_x.size || !input->decision[i].data)
      return invalid("plot_margin: f must be indexed [y][x] over the grid");
  const size_t n = input->x.size;
  if (input->y.size != n || input->sign.size != n || (n && (!input->x.data || !input->y.data || !input->sign.data)) ||
      (input->support.size && (input->support.size != n || !input->support.data)) ||
      (input->point_f.size && (input->point_f.size != n || !input->point_f.data)))
    return invalid("plot_margin: point vectors must have equal lengths");
  for (size_t i = 0; i < n; ++i) {
    const int sign = datamunge_cvec_i32_get(input->sign, i);
    if (sign != -1 && sign != 1) return invalid("plot_margin: signs must be -1 or +1");
  }
  if (input->extra_levels.size && !input->extra_levels.data) return invalid("plot_margin: missing extra contour levels");
  DATAMUNGE_TRY(shade_margin(plot, input));
  for (size_t i = 0; i < input->extra_levels.size; ++i)
    DATAMUNGE_TRY(contour(plot, input, datamunge_cvec_f64_get(input->extra_levels, i), (datamunge_plot_RGB){148, 163, 184, 0.6}, 0.8));
  DATAMUNGE_TRY(contour(plot, input, -1.0, grey, 1.4));
  DATAMUNGE_TRY(contour(plot, input, 1.0, grey, 1.4));
  DATAMUNGE_TRY(contour(plot, input, 0.0, ink, 2.2));
  double* xy = array(n, 2 * sizeof *xy);
  if (!xy) return no_memory();
  const datamunge_status status = margin_points(plot, input, xy);
  datamunge_free(xy);
  return status;
}

/** @brief Evaluates one candidate over all folds in fold order. */
static datamunge_status grid_cell(size_t n, size_t folds, const size_t* ids, const size_t* off, size_t* train,
    datamunge_stats_SVMGridFit fit, void* user, datamunge_stats_SVMGrid* grid, size_t g, size_t c) {
  double sum = 0.0, sum2 = 0.0, sv = 0.0;
  const double cost = datamunge_cvec_f64_get(grid->costs, c), gamma = datamunge_cvec_f64_get(grid->gammas, g);
  for (size_t f = 0; f < folds; ++f) {
    const size_t first = off[f], past = off[f + 1];
    size_t j = first, count = 0;
    for (size_t i = 0; i < n; ++i) {
      if (j < past && ids[j] == i) ++j;
      else train[count++] = i;
    }
    double error = 0.0;
    size_t support = 0;
    DATAMUNGE_TRY(fit(user, cost, gamma, f, datamunge_cvec_sz_of(train, count),
        datamunge_cvec_sz_of(ids + first, past - first), &error, &support));
    const double acc = 1.0 - error;
    sum += acc;
    sum2 += acc * acc;
    sv += (double)support;
  }
  const double k = (double)folds;
  const double mean = sum / k;
  *datamunge_mat_f64_at(grid->accuracy, g, c) = mean;
  *datamunge_mat_f64_at(grid->accuracy_se, g, c) = sqrt(maximum(0.0, (sum2 - k * mean * mean) / (k - 1.0)) / k);
  *datamunge_mat_f64_at(grid->support, g, c) = sv / k;
  return DATAMUNGE_OK;
}

/** @brief Resolves the selected cell with the legacy accuracy and complexity tolerances. */
static void grid_best(datamunge_stats_SVMGrid* grid) {
  const double tol = 1e-12;
  grid->best_gamma = grid->best_cost = 0;
  for (size_t g = 0; g < grid->gammas.size; ++g)
    for (size_t c = 0; c < grid->costs.size; ++c) {
      const size_t bg = grid->best_gamma, bc = grid->best_cost;
      const double a = *datamunge_mat_f64_at(grid->accuracy, g, c), b = *datamunge_mat_f64_at(grid->accuracy, bg, bc);
      if (a > b + tol || (fabs(a - b) <= tol && *datamunge_mat_f64_at(grid->support, g, c) <
          *datamunge_mat_f64_at(grid->support, bg, bc) - tol)) {
        grid->best_gamma = g;
        grid->best_cost = c;
      }
    }
}

/** @brief Tests one result matrix's shape. */
static int grid_output(datamunge_mat_f64 m, size_t rows, size_t cols) {
  return m.data && m.rows == rows && m.cols == cols;
}

datamunge_status datamunge_stats_svm_grid_search(size_t rows, size_t folds, uint64_t seed,
    datamunge_stats_SVMGridFit fit, void* user, datamunge_stats_SVMGrid* grid) {
  if (!grid || !grid->costs.size || !grid->gammas.size || !grid->costs.data || !grid->gammas.data)
    return invalid("svm_grid_search: need at least one cost and one gamma");
  const size_t nr = grid->gammas.size, nc = grid->costs.size;
  for (size_t i = 0; i < nc; ++i)
    if (!(datamunge_cvec_f64_get(grid->costs, i) > 0.0)) return invalid("svm_grid_search: costs must be positive");
  for (size_t i = 0; i < nr; ++i)
    if (!(datamunge_cvec_f64_get(grid->gammas, i) > 0.0)) return invalid("svm_grid_search: gammas must be positive");
  if (folds < 2 || folds > rows) return invalid("kfold_indices: need 2 <= k <= n");
  if (!fit || !grid_output(grid->accuracy, nr, nc) || !grid_output(grid->accuracy_se, nr, nc) ||
      !grid_output(grid->support, nr, nc)) return invalid("svm_grid_search: incompatible outputs");
  if (folds == SIZE_MAX) return no_memory();
  size_t* ids = array(rows, 2 * sizeof *ids);
  size_t* offsets = array(folds + 1, sizeof *offsets);
  datamunge_status status = DATAMUNGE_OK;
  if (!ids || !offsets) {
    status = no_memory();
    goto done;
  }
  status = datamunge_stats_kfold_indices(rows, folds, seed, ids, offsets);
  for (size_t g = 0; g < nr && status == DATAMUNGE_OK; ++g)
    for (size_t c = 0; c < nc && status == DATAMUNGE_OK; ++c)
      status = grid_cell(rows, folds, ids, offsets, ids + rows, fit, user, grid, g, c);
  if (status == DATAMUNGE_OK) grid_best(grid);
done:
  datamunge_free(ids);
  datamunge_free(offsets);
  return status;
}

datamunge_status datamunge_stats_knn_values_check(datamunge_cvec_f64 ks) {
  if (!ks.size || !ks.data) return invalid("knn_validation_curve: need at least one k");
  const double exclusive_limit = (double)(SIZE_MAX / 2 + 1) * 2.0;
  for (size_t i = 0; i < ks.size; ++i) {
    const double k = datamunge_cvec_f64_get(ks, i);
    if (!(k >= 1.0 && k < exclusive_limit) || k != floor(k))
      return invalid("knn_validation_curve: each k must be a positive integer");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_knn_validation_curve(size_t rows, datamunge_cvec_f64 ks, size_t folds,
    uint64_t seed, datamunge_stats_ParamFitScore fit, void* user, datamunge_stats_ValidationCurve* out) {
  DATAMUNGE_TRY(datamunge_stats_knn_values_check(ks));
  if (!contiguous(ks) || !fit || !out) return invalid("knn_validation_curve: incompatible inputs");
  const datamunge_stats_ValidationCurveOptions o = {folds, seed, true, true};
  return datamunge_stats_validation_curve(rows, ks.data, ks.size, fit, user, &o, out);
}

/** @brief Holds one formatted axis value. */
typedef char NumberLabel[64];

/** @brief Draws the selected cell outline and annotations on the support panel. */
static datamunge_status support_panel(datamunge_plot_PlotBuilder* p, const datamunge_stats_SVMGridView* grid,
                                      datamunge_text* rows, datamunge_text* cols) {
  datamunge_plot_HeatmapOptions o = datamunge_plot_HeatmapOptions_default();
  o.row_labels = rows;
  o.n_row_labels = grid->gammas.size;
  o.col_labels = cols;
  o.n_col_labels = grid->costs.size;
  o.show_values = true;
  o.digits = 1;
  o.color_bar_label = datamunge_text_of("support vectors");
  DATAMUNGE_TRY(datamunge_plot_heatmap(p, grid->support, grid->support_rows, &o));
  if (grid->best_cost >= grid->costs.size || grid->best_gamma >= grid->gammas.size)
    return invalid("plot_svm_grid: selected cell out of range");
  const double cx = (double)grid->best_cost, cy = (double)(grid->gammas.size - 1 - grid->best_gamma);
  const double x0[] = {cx - 0.5, cx + 0.5, cx + 0.5, cx - 0.5};
  const double y0[] = {cy - 0.5, cy - 0.5, cy + 0.5, cy + 0.5};
  const double x1[] = {cx + 0.5, cx + 0.5, cx - 0.5, cx - 0.5};
  const double y1[] = {cy - 0.5, cy + 0.5, cy + 0.5, cy - 0.5};
  DATAMUNGE_TRY(datamunge_plot_segments(p, x0, 4, y0, 4, x1, 4, y1, 4, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 3.0));
  DATAMUNGE_TRY(captions(p, datamunge_text_of("Mean support vectors"), datamunge_text_of("cost C"), datamunge_text_of("gamma")));
  const size_t g = grid->best_gamma, c = grid->best_cost;
  char acc[64], sv[64], s[330];
  formatted(datamunge_cvec_f64_get(grid->accuracy[g], c), 4, acc);
  formatted(datamunge_cvec_f64_get(grid->support[g], c), 3, sv);
  datamunge_text_snprintf(s, sizeof s, "chosen: C = %s, gamma = %s (accuracy %s, %s support vectors)",
      cols[c].data, rows[g].data, acc, sv);
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
}

datamunge_status datamunge_stats_plot_svm_grid(datamunge_plot_PlotBuilder* accuracy,
    datamunge_plot_PlotBuilder* support, const datamunge_stats_SVMGridView* grid) {
  if (!grid || !grid->accuracy_rows || !grid->accuracy || !grid->accuracy[0].size)
    return invalid("plot_svm_grid: empty search");
  if (!accuracy || !support || !contiguous(grid->costs) || !contiguous(grid->gammas) ||
      (grid->support_rows && !grid->support))
    return invalid("plot_svm_grid: incompatible search result");
  DATAMUNGE_TRY(datamunge_stats_plot_hyperparameter_grid(accuracy, grid->costs.data, grid->costs.size,
      grid->gammas.data, grid->gammas.size, grid->accuracy, grid->accuracy_rows,
      datamunge_text_of("cost C"), datamunge_text_of("gamma"), false));
  DATAMUNGE_TRY(datamunge_plot_set_text(accuracy, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Cross-validated accuracy")));
  if (grid->gammas.size > SIZE_MAX - grid->costs.size) return no_memory();
  const size_t count = grid->gammas.size + grid->costs.size;
  NumberLabel* text = array(count, sizeof *text);
  datamunge_text* views = array(count, sizeof *views);
  datamunge_status status = DATAMUNGE_OK;
  if (!text || !views) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < grid->gammas.size; ++i) views[i] = formatted(grid->gammas.data[i], 4, text[i]);
  for (size_t j = 0; j < grid->costs.size; ++j) {
    const size_t i = grid->gammas.size + j;
    views[i] = formatted(grid->costs.data[j], 4, text[i]);
  }
  status = support_panel(support, grid, views, views + grid->gammas.size);
done:
  datamunge_free(text);
  datamunge_free(views);
  return status;
}

/** @brief Orders label views lexicographically by unsigned bytes and length. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int order = n ? memcmp(a.data, b.data, n) : 0;
  return order ? order : (a.size > b.size) - (a.size < b.size);
}

/** @brief Assigns first-appearance group IDs to kernel labels and builds a stable grouped permutation. */
static size_t kernel_order(const datamunge_text* labels, size_t n, datamunge_text* groups, size_t* ids,
                           size_t* ends, size_t* permutation) {
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t j = 0;
    while (j < count && compare_text(labels[i], groups[j])) ++j;
    if (j == count) groups[count++] = labels[i];
    ids[i] = j;
    ++ends[j + 1];
  }
  for (size_t i = 1; i <= count; ++i) ends[i] += ends[i - 1];
  for (size_t i = 0; i < n; ++i) permutation[ends[ids[i]]++] = i;
  return count;
}

/** @brief Adds block boundaries and shared class ticks to a reordered kernel heatmap. */
static datamunge_status kernel_ticks(datamunge_plot_PlotBuilder* p, size_t n, const size_t* ends,
    const datamunge_text* groups, size_t count, double* xtick, double* ytick) {
  const double lo = -0.5, hi = (double)n - 0.5;
  size_t start = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t end = ends[i];
    xtick[i] = 0.5 * ((double)start + (double)end - 1.0);
    ytick[i] = (double)n - 1.0 - xtick[i];
    if (end < n) {
      const double b = (double)end - 0.5, yb = (double)n - 0.5 - (double)end;
      const double x0[] = {b, lo}, y0[] = {lo, yb}, x1[] = {b, hi}, y1[] = {hi, yb};
      DATAMUNGE_TRY(datamunge_plot_segments(p, x0, 2, y0, 2, x1, 2, y1, 2, ink, 1.5));
    }
    start = end;
  }
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, xtick, count, groups, count));
  return datamunge_plot_y_ticks(p, ytick, count, groups, count);
}

datamunge_status datamunge_stats_plot_kernel_matrix(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 kernel, const datamunge_text* labels, size_t label_count, datamunge_text title) {
  const size_t n = kernel.rows;
  if (!plot || !n || kernel.cols != n || !kernel.data || label_count != n || !labels)
    return invalid("plot_kernel_matrix: K must be square with one label per row");
  if (n > SIZE_MAX / sizeof(double) / n || n > SIZE_MAX / (3 * sizeof(size_t)) - 1) return no_memory();
  datamunge_text* groups = array(n, sizeof *groups);
  size_t* ids = array(3 * n + 1, sizeof *ids);
  double* data = array(n * n, sizeof *data);
  double* ticks = array(n, 2 * sizeof *ticks);
  datamunge_cvec_f64* rows = array(n, sizeof *rows);
  datamunge_status status = DATAMUNGE_OK;
  if (!groups || !ids || !data || !ticks || !rows) {
    status = no_memory();
    goto done;
  }
  size_t* permutation = ids + n, *ends = permutation + n;
  memset(ends, 0, (n + 1) * sizeof *ends);
  const size_t count = kernel_order(labels, n, groups, ids, ends, permutation);
  double within = 0.0, between = 0.0;
  size_t nw = 0, nb = 0;
  for (size_t i = 0; i < n; ++i) {
    double* row = data + i * n;
    rows[i] = datamunge_cvec_f64_of(row, n);
    for (size_t j = 0; j < n; ++j) {
      row[j] = datamunge_cmat_f64_get(kernel, permutation[i], permutation[j]);
      if (i == j) continue;
      if (ids[permutation[i]] == ids[permutation[j]]) {
        within += row[j];
        ++nw;
      } else {
        between += row[j];
        ++nb;
      }
    }
  }
  datamunge_plot_HeatmapOptions heatmap = datamunge_plot_HeatmapOptions_default();
  heatmap.color_bar_label = datamunge_text_of("K");
  heatmap.cell_border = (datamunge_plot_RGB){255, 255, 255, 0.0};
  status = datamunge_plot_heatmap(plot, rows, n, &heatmap);
  if (status == DATAMUNGE_OK) status = kernel_ticks(plot, n, ends, groups, count, ticks, ticks + n);
  if (status == DATAMUNGE_OK) {
    char w[64], b[64], s[180];
    formatted(nw ? within / (double)nw : 0.0, 3, w);
    if (nb) {
      formatted(between / (double)nb, 3, b);
      datamunge_text_snprintf(s, sizeof s, "mean within class %s, between classes %s", w, b);
    } else {
      datamunge_text_snprintf(s, sizeof s, "mean within class %s", w);
    }
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title);
    if (status == DATAMUNGE_OK) status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
  }
done:
  datamunge_free(rows);
  datamunge_free(ticks);
  datamunge_free(data);
  datamunge_free(ids);
  datamunge_free(groups);
  return status;
}

/** @brief Finds a class ID by binary search in the sorted label index. */
static size_t neighbor_class(const datamunge_text* labels, const size_t* order, size_t n, datamunge_text value) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (compare_text(labels[order[mid]], value) < 0) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/** @brief Draws the class layers, either the visible training rows or the highlighted neighbors. */
static datamunge_status neighbor_points(datamunge_plot_PlotBuilder* plot, const datamunge_stats_NeighborPlot* in,
    const size_t* order, size_t classes, double radius, bool highlighted, double* x, double* y) {
  const size_t rows = highlighted ? in->neighbors.size : in->x.size;
  const bool zoomed = !highlighted && in->zoom > 0.0 && radius > 0.0;
  const double dx = zoomed ? in->zoom * radius * in->x_scale : 0.0;
  const double dy = zoomed ? in->zoom * radius * in->y_scale : 0.0;
  for (size_t c = 0; c < classes; ++c) {
    const datamunge_text class_name = in->labels[order[c]];
    size_t n = 0;
    for (size_t i = 0; i < rows; ++i) {
      const size_t j = highlighted ? datamunge_cvec_sz_get(in->neighbors, i) : i;
      const datamunge_text label = in->labels[j];
      if (label.size != class_name.size || (label.size && memcmp(label.data, class_name.data, label.size))) continue;
      const double px = datamunge_cvec_f64_get(in->x, j), py = datamunge_cvec_f64_get(in->y, j);
      if (zoomed && !(fabs(px - in->query_x) <= dx && fabs(py - in->query_y) <= dy)) continue;
      x[n] = px;
      y[n++] = py;
    }
    if (!n) continue;
    datamunge_plot_RGB color = datamunge_plot_class_color(c);
    if (!highlighted) color.alpha = 0.45;
    DATAMUNGE_TRY(datamunge_plot_points(plot, x, n, y, n, highlighted ? datamunge_text_of("") : class_name,
        color, highlighted ? 6.0 : 3.5));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws the metric ellipse, neighbor spokes, and class-weight counts. */
static datamunge_status neighbor_lines(datamunge_plot_PlotBuilder* p, const datamunge_stats_NeighborPlot* in,
    const size_t* order, size_t classes, double r, double* counts, double* xy, size_t capacity) {
  double ex[97], ey[97];
  for (size_t i = 0; i < 97; ++i) {
    const double a = (2 * 3.14159265358979323846) * (double)i / 96.0;
    ex[i] = in->query_x + r * in->x_scale * cos(a);
    ey[i] = in->query_y + r * in->y_scale * sin(a);
  }
  DATAMUNGE_TRY(datamunge_plot_line(p, ex, 97, ey, 97, datamunge_text_of(""), grey, 1.4));
  const size_t n = in->neighbors.size;
  double* x0 = xy, *y0 = x0 + capacity, *x1 = y0 + capacity, *y1 = x1 + capacity;
  bool exact = false;
  if (in->weighted)
    for (size_t i = 0; i < n; ++i) exact |= datamunge_cvec_f64_get(in->distances, i) == 0.0;
  for (size_t i = 0; i < n; ++i) {
    const size_t j = datamunge_cvec_sz_get(in->neighbors, i);
    x0[i] = in->query_x;
    y0[i] = in->query_y;
    x1[i] = datamunge_cvec_f64_get(in->x, j);
    y1[i] = datamunge_cvec_f64_get(in->y, j);
    const double d = datamunge_cvec_f64_get(in->distances, i);
    const double w = !in->weighted ? 1.0 : exact ? (d == 0.0 ? 1.0 : 0.0) : 1.0 / d;
    counts[neighbor_class(in->labels, order, classes, in->labels[j])] += w;
  }
  return datamunge_plot_segments(p, x0, n, y0, n, x1, n, y1, n, (datamunge_plot_RGB){55, 65, 81, 0.7}, 1.1);
}

/** @brief Labels the observation panel and draws the query cross. */
static datamunge_status neighbor_query(datamunge_plot_PlotBuilder* p, const datamunge_stats_NeighborPlot* in, double r) {
  const double x = in->query_x, y = in->query_y;
  const double hx = 0.12 * r * in->x_scale, hy = 0.12 * r * in->y_scale;
  const double x0[] = {x - hx, x - hx}, y0[] = {y - hy, y + hy}, x1[] = {x + hx, x + hx}, y1[] = {y + hy, y - hy};
  DATAMUNGE_TRY(datamunge_plot_segments(p, x0, 2, y0, 2, x1, 2, y1, 2, ink, 2.5));
  char title[96], printed[64], s[120];
  datamunge_text t = in->title;
  if (!t.size) {
    datamunge_text_snprintf(title, sizeof title, "k = %zu neighbours of the query", in->neighbors.size);
    t = datamunge_text_of(title);
  }
  formatted(r, 3, printed);
  datamunge_text_snprintf(s, sizeof s, "neighbourhood radius %s (distance units)", printed);
  DATAMUNGE_TRY(captions(p, t, in->x_label, in->y_label));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s)));
  if (in->zoom > 0 && r > 0) {
    const double dx = in->zoom * r * in->x_scale, dy = in->zoom * r * in->y_scale;
    return limits(p, x - dx, x + dx, y - dy, y + dy);
  }
  return DATAMUNGE_OK;
}

/** @brief Draws normalized vote bars and reports the winning class. */
static datamunge_status neighbor_votes(datamunge_plot_PlotBuilder* p, const datamunge_stats_NeighborPlot* in,
    const double* counts, const datamunge_text* classes, size_t n, double* positions) {
  size_t winner = 0;
  double total = 0.0;
  for (size_t c = 0; c < n; ++c) total += counts[c];
  for (size_t c = 0; c < n; ++c) {
    if (c && counts[c] > counts[winner] + 1e-12 * total) winner = c;
    positions[c] = (double)c;
    const double px[] = {c - 0.35, c + 0.35, c + 0.35, c - 0.35};
    const double py[] = {0.0, 0.0, counts[c] / total, counts[c] / total};
    DATAMUNGE_TRY(datamunge_plot_polygon(p, px, 4, py, 4, datamunge_plot_class_color(c), true));
  }
  DATAMUNGE_TRY(datamunge_plot_x_ticks(p, positions, n, classes, n));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, 1));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -0.6, (double)n - 0.4));
  DATAMUNGE_TRY(captions(p, datamunge_text_of(in->weighted ? "Vote share (1/d weights)" : "Vote share"),
      datamunge_text_of(""), datamunge_text_of("share")));
  datamunge_text_buffer s = {0};
  datamunge_text_append(&s, datamunge_text_of("predicted "));
  datamunge_text_append(&s, classes[winner]);
  if (in->weighted) {
    char printed[64];
    formatted(counts[winner] / total, 3, printed);
    datamunge_text_appendf(&s, " (share %s)", printed);
  } else {
    datamunge_text_appendf(&s, " (%zu of %zu votes)", (size_t)counts[winner], in->neighbors.size);
  }
  const datamunge_status status = subtitle(p, &s);
  datamunge_text_buffer_free(&s);
  return status;
}

datamunge_status datamunge_stats_plot_neighbors(datamunge_plot_PlotBuilder* points,
    datamunge_plot_PlotBuilder* votes, const datamunge_stats_NeighborPlot* input) {
  if (!input || !points || !votes || input->x.size != input->y.size || input->x.size != input->label_count ||
      (input->x.size && (!input->x.data || !input->y.data || !input->labels)))
    return invalid("plot_neighbors: x, y and labels must have equal lengths");
  const size_t n = input->x.size, k = input->neighbors.size;
  if (!k || input->distances.size != k || !input->neighbors.data || !input->distances.data)
    return invalid("plot_neighbors: need one distance per neighbour");
  double radius = datamunge_cvec_f64_get(input->distances, 0);
  for (size_t i = 0; i < k; ++i) {
    const double d = datamunge_cvec_f64_get(input->distances, i);
    if (datamunge_cvec_sz_get(input->neighbors, i) >= n || !(d >= 0.0))
      return invalid("plot_neighbors: neighbour row out of range or negative distance");
    radius = maximum(radius, d);
  }
  if (input->zoom != 0.0 && !(input->zoom >= 1.0)) return invalid("plot_neighbors: zoom must be 0 or at least 1");
  const size_t capacity = n > k ? n : k;
  size_t* order = array(n, sizeof *order);
  datamunge_text* classes = array(n, sizeof *classes);
  double* xy = array(capacity, 4 * sizeof *xy);
  double* counts = datamunge_calloc(n, sizeof *counts);
  datamunge_status status = DATAMUNGE_OK;
  if (!order || !classes || !xy || !counts) {
    status = no_memory();
    goto done;
  }
  size_t count = 0;
  status = datamunge_stats_detail_sorted_levels(input->labels, n, order, &count);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t c = 0; c < count; ++c) classes[c] = input->labels[order[c]];
  status = neighbor_points(points, input, order, count, radius, false, xy, xy + capacity);
  if (status == DATAMUNGE_OK) status = neighbor_lines(points, input, order, count, radius, counts, xy, capacity);
  if (status == DATAMUNGE_OK) status = neighbor_points(points, input, order, count, radius, true, xy, xy + capacity);
  if (status == DATAMUNGE_OK) status = neighbor_query(points, input, radius);
  if (status == DATAMUNGE_OK) status = neighbor_votes(votes, input, counts, classes, count, xy);
done:
  datamunge_free(order);
  datamunge_free(classes);
  datamunge_free(xy);
  datamunge_free(counts);
  return status;
}

/** @brief Bounding box and centroid of labeled two-dimensional data. */
typedef struct BoundaryBox {
  double x0; /**< Padded horizontal minimum. */
  double x1; /**< Padded horizontal maximum. */
  double y0; /**< Padded vertical minimum. */
  double y1; /**< Padded vertical maximum. */
  double cx; /**< Horizontal training centroid. */
  double cy; /**< Vertical training centroid. */
} BoundaryBox;

/** @brief Finds the data range in pair order, retaining the first minimum and last maximum. */
static void coordinate_range(datamunge_cvec_f64 v, double* lo, double* hi) {
  *lo = *hi = datamunge_cvec_f64_get(v, 0);
  size_t i = 1;
  if (v.size > 1) {
    const double value = datamunge_cvec_f64_get(v, i++);
    if (value < *lo) *lo = value;
    else *hi = value;
  }
  for (; i + 1 < v.size; i += 2) {
    double lower = datamunge_cvec_f64_get(v, i), upper = datamunge_cvec_f64_get(v, i + 1);
    if (upper < lower) {
      const double save = upper;
      upper = lower;
      lower = save;
    }
    if (lower < *lo) *lo = lower;
    if (!(upper < *hi)) *hi = upper;
  }
  if (i < v.size) {
    const double value = datamunge_cvec_f64_get(v, i);
    if (value < *lo) *lo = value;
    else if (!(value < *hi)) *hi = value;
  }
}

/** @brief Computes the original padded ranges and row-order centroid. */
static BoundaryBox boundary_box(datamunge_cvec_f64 x, datamunge_cvec_f64 y) {
  BoundaryBox b = {0};
  coordinate_range(x, &b.x0, &b.x1);
  coordinate_range(y, &b.y0, &b.y1);
  const double dx = 0.12 * maximum(1e-9, b.x1 - b.x0), dy = 0.12 * maximum(1e-9, b.y1 - b.y0);
  b.x0 -= dx;
  b.x1 += dx;
  b.y0 -= dy;
  b.y1 += dy;
  for (size_t i = 0; i < x.size; ++i) {
    b.cx += datamunge_cvec_f64_get(x, i) / (double)x.size;
    b.cy += datamunge_cvec_f64_get(y, i) / (double)x.size;
  }
  return b;
}

/** @brief One boundary intersection with the plot box. */
typedef struct Intersection {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} Intersection;

/** @brief Appends a point on the box, retaining corner intersections. */
static void clip_hit(const BoundaryBox* box, Intersection hits[4], size_t* n, double x, double y) {
  if (x >= box->x0 - 1e-12 && x <= box->x1 + 1e-12 && y >= box->y0 - 1e-12 && y <= box->y1 + 1e-12)
    hits[(*n)++] = (Intersection){x, y};
}

/** @brief Orders finite box intersections by x, then y. */
static int before(Intersection a, Intersection b) {
  return a.x < b.x || (!(b.x < a.x) && a.y < b.y);
}

/** @brief Draws a clipped boundary and its normal at the projection of the centroid. */
static datamunge_status draw_boundary(datamunge_plot_PlotBuilder* p, const BoundaryBox* box,
    const datamunge_stats_LinearBoundary* b, datamunge_plot_RGB color) {
  Intersection hits[4];
  size_t n = 0;
  if (b->w2 != 0.0) {
    clip_hit(box, hits, &n, box->x0, -(b->w1 * box->x0 + b->bias) / b->w2);
    clip_hit(box, hits, &n, box->x1, -(b->w1 * box->x1 + b->bias) / b->w2);
  }
  if (b->w1 != 0.0) {
    clip_hit(box, hits, &n, -(b->w2 * box->y0 + b->bias) / b->w1, box->y0);
    clip_hit(box, hits, &n, -(b->w2 * box->y1 + b->bias) / b->w1, box->y1);
  }
  if (n >= 2) {
    Intersection lo = hits[0], hi = hits[0];
    for (size_t i = 1; i < n; ++i) {
      if (before(hits[i], lo)) lo = hits[i];
      if (!before(hits[i], hi)) hi = hits[i];
    }
    const double tx[] = {lo.x, hi.x}, ty[] = {lo.y, hi.y};
    DATAMUNGE_TRY(datamunge_plot_line(p, tx, 2, ty, 2, b->name, color, 2.2));
  }
  const double norm = hypot(b->w1, b->w2), ux = b->w1 / norm, uy = b->w2 / norm;
  const double t = (b->w1 * box->cx + b->w2 * box->cy + b->bias) / norm;
  const double fx = box->cx - t * ux, fy = box->cy - t * uy;
  if (fx >= box->x0 && fx <= box->x1 && fy >= box->y0 && fy <= box->y1) {
    const double width = box->x1 - box->x0, height = box->y1 - box->y0;
    const double arrow = 0.18 * (height < width ? height : width);
    const double dx = arrow * ux, dy = arrow * uy;
    return datamunge_plot_arrows(p, &fx, 1, &fy, 1, &dx, 1, &dy, 1, 0.25, color, 2.2);
  }
  return DATAMUNGE_OK;
}

/** @brief Counts mistakes with the strict positive-margin decision rule. */
static size_t boundary_errors(datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_i32 labels,
                              const datamunge_stats_LinearBoundary* b) {
  size_t errors = 0;
  for (size_t i = 0; i < x.size; ++i) {
    const double decision = b->w1 * datamunge_cvec_f64_get(x, i) + b->w2 * datamunge_cvec_f64_get(y, i) + b->bias;
    errors += (decision > 0.0 ? 1 : -1) != datamunge_cvec_i32_get(labels, i);
  }
  return errors;
}

datamunge_status datamunge_stats_plot_linear_boundary(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_i32 labels, const datamunge_stats_LinearBoundary* rules,
    size_t count, const datamunge_text names[4]) {
  if (!plot || !names || !x.size || y.size != x.size || labels.size != x.size || !x.data || !y.data || !labels.data)
    return invalid("plot_linear_boundary: x, y and label must be non-empty and equal in length");
  if (!count || !rules) return invalid("plot_linear_boundary: no boundaries");
  for (size_t i = 0; i < labels.size; ++i) {
    const int sign = datamunge_cvec_i32_get(labels, i);
    if (sign != -1 && sign != 1) return invalid("plot_linear_boundary: labels must be -1 or +1");
  }
  for (size_t i = 0; i < count; ++i)
    if (rules[i].w1 == 0.0 && rules[i].w2 == 0.0) return invalid("plot_linear_boundary: zero weight vector");
  const BoundaryBox box = boundary_box(x, y);
  double* xy = array(x.size, 2 * sizeof *xy);
  if (!xy) return no_memory();
  datamunge_status status = signed_points(plot, x, y, labels, -1, names[2], 0.8, 4.5, true, xy);
  if (status == DATAMUNGE_OK) status = signed_points(plot, x, y, labels, 1, names[3], 0.8, 4.5, true, xy);
  datamunge_free(xy);
  DATAMUNGE_TRY(status);
  /** @brief Legacy colours identifying separate linear boundaries. */
  static const datamunge_plot_RGB colors[] = {
      DATAMUNGE_STATS_PLOT_INK, {217, 119, 6, 1}, {124, 58, 237, 1}, {5, 150, 105, 1}, {219, 39, 119, 1}, {75, 85, 99, 1}};
  datamunge_text_buffer s = {0};
  datamunge_text_append(&s, datamunge_text_of("training errors:"));
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i) {
    status = draw_boundary(plot, &box, rules + i, colors[i % (sizeof colors / sizeof *colors)]);
    if (status != DATAMUNGE_OK) break;
    datamunge_text_append(&s, datamunge_text_of(i ? ", " : " "));
    datamunge_text_append(&s, rules[i].name);
    datamunge_text_appendf(&s, " %zu", boundary_errors(x, y, labels, rules + i));
  }
  if (status == DATAMUNGE_OK) status = limits(plot, box.x0, box.x1, box.y0, box.y1);
  if (status == DATAMUNGE_OK) status = datamunge_plot_PlotSettings_set_aspect(datamunge_plot_settings(plot), 1.0);
  if (status == DATAMUNGE_OK) status = subtitle(plot, &s);
  if (status == DATAMUNGE_OK) status = captions(plot, datamunge_text_of("Linear boundaries and normal vectors"), names[0], names[1]);
  datamunge_text_buffer_free(&s);
  return status;
}

/** @brief Euclidean norm with the original left-to-right reduction. */
static double vector_norm(datamunge_cvec_f64 v) {
  double sum = 0.0;
  for (size_t i = 0; i < v.size; ++i) {
    const double x = datamunge_cvec_f64_get(v, i);
    sum += x * x;
  }
  return sqrt(sum);
}

/** @brief Draws all coefficient bars and their axes and legend. */
static datamunge_status weight_bars(datamunge_plot_PlotBuilder* p, const datamunge_text* names, size_t predictors,
    const datamunge_stats_LinearWeights* models, size_t count, const double* values, double* ticks) {
  const double band = 0.8 / (double)count;
  datamunge_text legend_names[6];
  datamunge_plot_RGB colors[6];
  for (size_t m = 0; m < count; ++m) {
    legend_names[m] = models[m].name;
    colors[m] = datamunge_plot_class_color(m);
    for (size_t j = 0; j < predictors; ++j) {
      const double yc = (double)(predictors - 1 - j) + 0.4 - band * ((double)m + 0.5);
      const double value = values[m * predictors + j];
      const double x[] = {0, value, value, 0}, y[] = {yc - 0.42 * band, yc - 0.42 * band, yc + 0.42 * band, yc + 0.42 * band};
      DATAMUNGE_TRY(datamunge_plot_polygon(p, x, 4, y, 4, colors[m], true));
    }
  }
  DATAMUNGE_TRY(datamunge_plot_legend(p, legend_names, count, colors, count));
  DATAMUNGE_TRY(datamunge_plot_abline_v(p, 0.0, ink, 1.0));
  for (size_t j = 0; j < predictors; ++j) ticks[j] = (double)(predictors - 1 - j);
  DATAMUNGE_TRY(datamunge_plot_y_ticks(p, ticks, predictors, names, predictors));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -0.6,
      (double)predictors - 0.4 + 0.25 * (double)count);
}

/** @brief Formats the coefficient subtitle and normalized pair similarities. */
static datamunge_status weight_caption(datamunge_plot_PlotBuilder* p, size_t predictors, const datamunge_stats_LinearWeights* models,
                                        size_t count, bool normalize, const double* values) {
  datamunge_text_buffer s = {0};
  datamunge_text_append(&s, datamunge_text_of(normalize ? "unit-length weights" : "weights"));
  if (normalize && count > 1) {
    datamunge_text_append(&s, datamunge_text_of("; cosine with "));
    datamunge_text_append(&s, models[0].name);
    datamunge_text_append(&s, datamunge_text_of(":"));
    for (size_t m = 1; m < count; ++m) {
      double dot = 0.0;
      for (size_t j = 0; j < predictors; ++j) dot += values[j] * values[m * predictors + j];
      char printed[64];
      formatted(dot, 3, printed);
      datamunge_text_append(&s, datamunge_text_of(m > 1 ? ", " : " "));
      datamunge_text_append(&s, models[m].name);
      datamunge_text_appendf(&s, " %s", printed);
    }
  }
  datamunge_status status = subtitle(p, &s);
  datamunge_text_buffer_free(&s);
  if (status == DATAMUNGE_OK)
    status = captions(p, datamunge_text_of("Weight vectors"), datamunge_text_of(normalize ? "weight / |w|" : "weight"),
                      datamunge_text_of(""));
  return status;
}

datamunge_status datamunge_stats_plot_linear_weights(datamunge_plot_PlotBuilder* plot,
    const datamunge_text* names, size_t predictors, const datamunge_stats_LinearWeights* models, size_t count, bool normalize) {
  if (!plot || !models || !count || count > 6) return invalid("plot_linear_weights: give 1 to 6 models");
  if (predictors && !names) return invalid("plot_linear_weights: missing predictor names");
  double* values = array(predictors, (count + 1) * sizeof *values);
  if (!values) return no_memory();
  datamunge_status status = DATAMUNGE_OK;
  for (size_t m = 0; m < count; ++m) {
    const datamunge_cvec_f64 v = models[m].values;
    if (v.size != predictors || (predictors && !v.data)) {
      status = invalid("plot_linear_weights: one weight per predictor");
      goto done;
    }
    const double norm = vector_norm(v);
    if (normalize && norm == 0.0) {
      status = invalid("plot_linear_weights: zero weight vector");
      goto done;
    }
    for (size_t j = 0; j < predictors; ++j) {
      const double value = datamunge_cvec_f64_get(v, j);
      values[m * predictors + j] = normalize ? value / norm : value;
    }
  }
  status = weight_bars(plot, names, predictors, models, count, values, values + count * predictors);
  if (status == DATAMUNGE_OK) status = weight_caption(plot, predictors, models, count, normalize, values);
  if (status == DATAMUNGE_OK) status = datamunge_stats_detail_fit_row_labels(plot, names, predictors, true);
done:
  datamunge_free(values);
  return status;
}

/** @brief Cosine against the final learned direction, zero when a norm cannot be used. */
static double direction_cosine(datamunge_cvec_f64 current, datamunge_cvec_f64 final, double final_norm) {
  double dot = 0.0, ss = 0.0;
  for (size_t j = 0; j < current.size; ++j) {
    const double value = datamunge_cvec_f64_get(current, j);
    dot += value * datamunge_cvec_f64_get(final, j);
    ss += value * value;
  }
  return ss > 0.0 && final_norm > 0.0 ? dot / (sqrt(ss) * final_norm) : 0.0;
}

/** @brief Draws cumulative updates and the count, last example and optional epoch. */
static datamunge_status mistake_panel(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
                                       size_t total, size_t last_mistake, size_t epoch) {
  DATAMUNGE_TRY(datamunge_plot_steps(p, x, n, y, n, datamunge_text_of(""), ink, 2.0));
  DATAMUNGE_TRY(captions(p, datamunge_text_of("Cumulative mistakes"), datamunge_text_of("examples seen"), datamunge_text_of("mistakes")));
  char s[160];
  if (epoch)
    datamunge_text_snprintf(s, sizeof s, "%zu mistakes; last at example %zu (epoch %zu)", total, last_mistake,
        last_mistake ? (last_mistake - 1) / epoch + 1 : 0);
  else
    datamunge_text_snprintf(s, sizeof s, "%zu mistakes; last at example %zu", total, last_mistake);
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
}

/** @brief Draws the thinned coefficient histories, generating missing names. */
static datamunge_status online_weights(datamunge_plot_PlotBuilder* p, const datamunge_stats_OnlineLearningPlot* in,
    const double* x, const double* weights, size_t n, size_t predictors, double norm) {
  for (size_t j = 0; j < predictors; ++j) {
    char generated[48];
    datamunge_text name;
    if (in->name_count) name = in->names[j];
    else {
      datamunge_text_snprintf(generated, sizeof generated, "w%zu", j + 1);
      name = datamunge_text_of(generated);
    }
    DATAMUNGE_TRY(datamunge_plot_line(p, x, n, weights + j * n, n, name, datamunge_plot_class_color(j), 1.8));
  }
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0.0, 0.0, grey, 1.0));
  DATAMUNGE_TRY(captions(p, datamunge_text_of("Weights"), datamunge_text_of("examples seen"), datamunge_text_of("weight")));
  char printed[64], s[100];
  formatted(norm, 4, printed);
  datamunge_text_snprintf(s, sizeof s, "final norm %s", printed);
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
}

/** @brief Draws direction history with the final stretch above 0.99 indicated. */
static datamunge_status direction_panel(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
    const datamunge_stats_OnlineLearningPlot* in, datamunge_cvec_f64 final, double final_norm) {
  DATAMUNGE_TRY(datamunge_plot_line(p, x, n, y, n, datamunge_text_of(""), (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 2.0));
  DATAMUNGE_TRY(datamunge_plot_abline(p, 0.99, 0.0, grey, 1.0));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -1.05, 1.05));
  DATAMUNGE_TRY(captions(p, datamunge_text_of("Direction against the final weights"),
      datamunge_text_of("examples seen"), datamunge_text_of("cosine")));
  size_t settle = in->weight_rows;
  for (size_t t = in->weight_rows; t-- > 0;) {
    if (!(direction_cosine(in->weights[t], final, final_norm) >= 0.99)) break;
    settle = t + 1;
  }
  char s[128];
  datamunge_text_snprintf(s, sizeof s, "cosine ≥ 0.99 from example %zu on", settle);
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(s));
}

datamunge_status datamunge_stats_plot_online_learning(datamunge_plot_PlotBuilder* mistake,
    datamunge_plot_PlotBuilder* weights, datamunge_plot_PlotBuilder* direction, const datamunge_stats_OnlineLearningPlot* input) {
  if (!input || !mistake || !weights || !direction || !input->mistakes.size || !input->mistakes.data ||
      input->mistakes.size != input->weight_rows || !input->weights)
    return invalid("plot_online_learning: one weight vector per example");
  const size_t n = input->weight_rows, p = input->weights[0].size;
  if (!p) return invalid("plot_online_learning: empty weight vectors");
  for (size_t i = 0; i < n; ++i)
    if (input->weights[i].size != p || !input->weights[i].data) return invalid("plot_online_learning: ragged weight vectors");
  if (input->name_count && (input->name_count != p || !input->names))
    return invalid("plot_online_learning: one name per weight");
  const size_t cap = input->max_points;
  const size_t stride = cap && n > cap ? (n - 1) / cap + 1 : 1;
  const size_t samples = 1 + (n - 1) / stride + ((n - 1) % stride != 0);
  if (p > SIZE_MAX / sizeof(double) - 3) return no_memory();
  double* work = array(samples, (p + 3) * sizeof *work);
  if (!work) return no_memory();
  double* ms = work + samples, *cs = ms + samples, *ws = cs + samples;
  const datamunge_cvec_f64 final = input->weights[n - 1];
  const double norm = vector_norm(final);
  size_t total = 0, last_mistake = 0, slot = 0;
  for (size_t i = 0; i < n; ++i) {
    if (datamunge_cvec_u8_get(input->mistakes, i)) {
      ++total;
      last_mistake = i + 1;
    }
    if (i % stride && i != n - 1) continue;
    work[slot] = (double)(i + 1);
    ms[slot] = (double)total;
    cs[slot] = direction_cosine(input->weights[i], final, norm);
    for (size_t j = 0; j < p; ++j) ws[j * samples + slot] = datamunge_cvec_f64_get(input->weights[i], j);
    ++slot;
  }
  datamunge_status status = mistake_panel(mistake, work, ms, samples, total, last_mistake, input->examples_per_epoch);
  if (status == DATAMUNGE_OK) status = online_weights(weights, input, work, ws, samples, p, norm);
  if (status == DATAMUNGE_OK) status = direction_panel(direction, work, cs, samples, input, final, norm);
  datamunge_free(work);
  return status;
}
