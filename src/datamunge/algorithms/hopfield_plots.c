/** @file hopfield_plots.c
 *  @brief Weight-matrix heatmaps and per-decision recall energy (C port of hopfield_plots.cpp).
 */
#include <datamunge/algorithms/hopfield_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "hopfield plots: out of memory"); }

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

datamunge_status datamunge_algorithms_plot_weight_matrix(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* W,
                                                        size_t n, datamunge_text title) {
  static const datamunge_plot_RGB clear = {255, 255, 255, 0.0};
  double lo = 1e300, hi = -1e300, big = 0, off, m;
  size_t pos = 0, i, j;
  int sym = 1, diag = 1;
  const char* shape;
  datamunge_plot_HeatmapOptions o;
  datamunge_plot_RGB* palette = NULL;
  char v1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v3[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weight_matrix: empty matrix");
  for (i = 0; i < n; ++i)
    if (W[i].size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_weight_matrix: matrix must be square");
  for (i = 0; i < n; ++i)
    for (j = 0; j < n; ++j) {
      const double w = datamunge_cvec_f64_get(W[i], j), a = fabs(w);
      lo = w < lo ? w : lo, hi = hi < w ? w : hi, big = big < a ? a : big;
      if (i != j) pos += w > 0;
      if (fabs(w - datamunge_cvec_f64_get(W[j], i)) > 1e-12) sym = 0;
      if (i == j && a > 1e-12) diag = 0;
    }
  off = n > 1 ? (double)(n * (n - 1)) : 1.0;
  m = big > 0 ? big : 1;
  o = datamunge_plot_HeatmapOptions_default();
  DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(-m, m, 0.0, NULL, 0, &o.scale));
  palette = (datamunge_plot_RGB*)datamunge_alloc(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE * sizeof(datamunge_plot_RGB));
  if (!palette) return no_memory();
  TRY_GOTO(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, palette));
  o.scale.palette = palette, o.scale.n_palette = DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE;
  o.has_scale = true;
  o.color_bar_label = datamunge_text_of("weight");
  o.cell_border = clear;
  TRY_GOTO(datamunge_plot_heatmap(p, W, n, &o));
  shape = sym ? (diag ? "symmetric, zero diagonal" : "symmetric, nonzero diagonal")
              : (diag ? "not symmetric" : "not symmetric, nonzero diagonal");
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%zu units; %s to %s; %s%% positive off the diagonal; %s", n,
                     fv(lo, 3, v1), fv(hi, 3, v2), fv(100.0 * (double)pos / off, 3, v3), shape));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("unit j")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("unit i")));
done:
  datamunge_free(palette);
  return st;
}

void datamunge_algorithms_EnergyPath_free(datamunge_algorithms_EnergyPath* path) {
  if (!path) return;
  datamunge_free(path->energy);
  datamunge_free(path->flips);
  path->energy = NULL, path->flips = NULL, path->energy_size = 0, path->flips_size = 0, path->sweep_length = 0;
}

datamunge_status datamunge_algorithms_hopfield_update_energies(size_t sweep_length, double initial_energy,
                                                              const datamunge_algorithms_HopfieldUpdate* updates,
                                                              size_t n_updates, datamunge_algorithms_EnergyPath* out) {
  size_t k, nf = 0;
  out->energy = NULL, out->flips = NULL, out->energy_size = 0, out->flips_size = 0, out->sweep_length = 0;
  if (n_updates > SIZE_MAX / sizeof(double) - 1) return no_memory();
  out->energy = (double*)datamunge_alloc((n_updates + 1) * sizeof(double));
  out->flips = (size_t*)datamunge_alloc((n_updates + 1) * sizeof(size_t));
  if (!out->energy || !out->flips) {
    datamunge_algorithms_EnergyPath_free(out);
    return no_memory();
  }
  out->sweep_length = sweep_length;
  out->energy[0] = initial_energy;
  for (k = 0; k < n_updates; ++k) {
    const datamunge_algorithms_HopfieldUpdate u = updates[k];
    out->energy[k + 1] = out->energy[k] - (double)(u.after - u.before) * u.field;
    if (u.after != u.before) out->flips[nf++] = k + 1;
  }
  out->energy_size = n_updates + 1;
  out->flips_size = nf;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_plot_recall_energy(datamunge_plot_PlotBuilder* p, const double* e, size_t n,
                                                        const size_t* flips, size_t n_flips, size_t sweep_length,
                                                        datamunge_text title) {
  static const datamunge_plot_RGB sweep_grey = {203, 213, 225, 1.0}, blue = {37, 99, 235, 1.0},
                                  red = {220, 38, 38, 1.0};
  double *x = NULL, *fx, *fy, lo, hi, pad;
  size_t k, b, rises = 0;
  char v1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], v2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_status st = DATAMUNGE_OK;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_recall_energy: empty energy path");
  for (k = 0; k < n_flips; ++k)
    if (flips[k] == 0 || flips[k] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_recall_energy: flip index out of range");
  if (n > SIZE_MAX / sizeof(double) || n_flips > SIZE_MAX / sizeof(double) / 2 - n) return no_memory();
  x = (double*)datamunge_alloc((n + 2 * n_flips) * sizeof(double));
  if (!x) return no_memory();
  fx = x + n, fy = fx + n_flips;
  for (k = 0; k < n; ++k) x[k] = (double)k;
  /* std::ranges::minmax: the first smallest and the last largest. */
  lo = hi = e[0];
  for (k = 1; k < n; ++k) {
    if (e[k] < lo) lo = e[k];
    if (!(e[k] < hi)) hi = e[k];
  }
  pad = 0.08 * (hi - lo > 0 ? hi - lo : 1.0);
  if (sweep_length > 0)
    for (b = sweep_length; b < n; b += sweep_length) {
      const double bx[2] = {(double)b, (double)b}, by[2] = {lo - pad, hi + pad};
      TRY_GOTO(datamunge_plot_line(p, bx, 2, by, 2, datamunge_text_of(""), sweep_grey, 1.0));
    }
  TRY_GOTO(datamunge_plot_line(p, x, n, e, n, datamunge_text_of("energy"), blue, 2.0));
  for (k = 0; k < n_flips; ++k) fx[k] = x[flips[k]], fy[k] = e[flips[k]];
  if (n_flips) TRY_GOTO(datamunge_plot_points(p, fx, n_flips, fy, n_flips, datamunge_text_of("unit flipped"), red, 5.0));
  for (k = 1; k < n; ++k) {
    const double a = fabs(e[k - 1]);
    rises += e[k] - e[k - 1] > 1e-9 * (1.0 < a ? a : 1.0);
  }
  TRY_GOTO(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - pad, hi + 3 * pad));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  if (rises == 0)
    TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "energy %s to %s over %zu decisions; %zu flips; never increases",
                       fv(e[0], 4, v1), fv(e[n - 1], 4, v2), n - 1, n_flips));
  else
    TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_SUBTITLE, "energy %s to %s over %zu decisions; %zu flips; increases at %zu decisions",
                       fv(e[0], 4, v1), fv(e[n - 1], 4, v2), n - 1, n_flips, rises));
  if (sweep_length > 0)
    TRY_GOTO(set_textf(p, DATAMUNGE_PLOT_X_LABEL, "decision (grey lines: sweeps of %zu)", sweep_length));
  else
    TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("decision")));
  TRY_GOTO(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("energy")));
done:
  datamunge_free(x);
  return st;
}
