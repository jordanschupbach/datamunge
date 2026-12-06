/** @file inference_plots.c
 *  @brief Numerical preparation and drawing of Bayesian inference diagnostics.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/inference_plots.h>
#include <datamunge/bayes/psis_loo.h>
#include <datamunge/plot/density_layers.h>
#include <datamunge/plot/heatmap.h>

#include "../stats/detail/model_plot_helpers.h"

#include <fenv.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Reports malformed diagnostic inputs. */
static datamunge_status invalid(const char* message) { return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", message); }

/** @brief Reports a workspace too large to address. */
static datamunge_status too_large(void) { return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Inference plot: too many values"); }

/** @brief Reports allocation failure. */
static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Inference plot: out of memory"); }

/** @brief Maximum, retaining the first operand on ties or unordered comparisons. */
static double maximum(double a, double b) { return a < b ? b : a; }

/** @brief Minimum, retaining the first operand on ties or unordered comparisons. */
static double minimum(double a, double b) { return b < a ? b : a; }

/** @brief Tests whether nonempty views have data. */
static bool has_values(datamunge_cvec_f64 row) { return !row.size || row.data; }

/** @brief Tests whether nonempty labels have data. */
static bool has_text(datamunge_text label) { return !label.size || label.data; }

/** @brief Makes a strided slice of a nonempty view. */
static datamunge_cvec_f64 slice(datamunge_cvec_f64 v, size_t first, size_t count) {
  return (datamunge_cvec_f64){v.data + (ptrdiff_t)first * v.stride, count, v.stride};
}

/** @brief Copies a potentially strided view. */
static void copy(double* out, datamunge_cvec_f64 row) {
  for (size_t i = 0; i < row.size; ++i) out[i] = datamunge_cvec_f64_get(row, i);
}

/** @brief Formats annotations using the previous nearest-rounding, locale-neutral convention. */
static void appendf(datamunge_text_buffer* out, const char* format, ...) {
  va_list args;
  va_start(args, format);
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  datamunge_text_vappendf(out, format, args);
  if (restore) (void)fesetround(rounding);
  va_end(args);
}

/** @brief Ordered maximum of an array known to be nonempty. */
static double max_of(const double* x, size_t n) {
  double value = x[0];
  for (size_t i = 1; i < n; ++i) value = maximum(value, x[i]);
  return value;
}

/** @brief Ordered minimum of an array known to be nonempty. */
static double min_of(const double* x, size_t n) {
  double value = x[0];
  for (size_t i = 1; i < n; ++i) value = minimum(value, x[i]);
  return value;
}

/** @brief Accumulates in input order. */
static double sum_of(const double* x, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += x[i];
  return sum;
}

/** @brief Unbiased sample standard deviation with the previous two-pass order. */
static double sd_of(const double* x, size_t n) {
  const double mean = sum_of(x, n) / (double)n;
  double q = 0;
  for (size_t i = 0; i < n; ++i) q += (x[i] - mean) * (x[i] - mean);
  return sqrt(q / (double)(n - 1));
}

/** @brief Orders finite values ascending and NaNs last. */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  if (x < y) return -1;
  if (y < x) return 1;
  return (isnan(x) != 0) - (isnan(y) != 0);
}

/** @brief Orders densities descending. */
static int descending(const void* a, const void* b) { return ascending(b, a); }

/** @brief Interpolates the original Type 7 quantile in a nonempty sorted sample. */
static double sorted_quantile(const double* values, size_t n, double p) {
  const double pos = p * (double)(n - 1);
  const size_t i = (size_t)pos;
  return i + 1 < n ? values[i] + (pos - (double)i) * (values[i + 1] - values[i]) : values[i];
}

/** @brief Replaces opacity without changing RGB components. */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double alpha) {
  color.alpha = alpha;
  return color;
}

/** @brief Publishes text labels, releasing the supplied subtitle on success or failure. */
static datamunge_status captions(datamunge_plot_PlotBuilder* p, datamunge_text title,
    datamunge_text_buffer* subtitle, datamunge_text x, const char* y) {
  datamunge_status status = subtitle->failed ? no_memory() : datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title);
  if (status == DATAMUNGE_OK) status = datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE,
      datamunge_text_n(subtitle->data, subtitle->size));
  datamunge_text_buffer_free(subtitle);
  if (status != DATAMUNGE_OK) return status;
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Publishes captions whose title and x axis are fixed strings. */
static datamunge_status named(datamunge_plot_PlotBuilder* p, const char* title,
    datamunge_text_buffer* subtitle, const char* x, const char* y) {
  return captions(p, datamunge_text_of(title), subtitle, datamunge_text_of(x), y);
}

/** @brief Draws a filled bar over the chosen horizontal cell. */
static datamunge_status bar(datamunge_plot_PlotBuilder* p, double left, double right, double height, datamunge_plot_RGB color) {
  const double x[] = {left, right, right, left}, y[] = {0, 0, height, height};
  return datamunge_plot_polygon(p, x, 4, y, 4, color, true);
}

/** @brief Adds a blue line and points over the same coordinates. */
static datamunge_status line_points(datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n,
    const char* label, double line_width, double radius) {
  const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE;
  DATAMUNGE_TRY(datamunge_plot_line(p, x, n, y, n, datamunge_text_of(label), blue, line_width));
  return datamunge_plot_points(p, x, n, y, n, datamunge_text_of(""), blue, radius);
}

datamunge_status datamunge_bayes_plot_variational_elbo(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 history, size_t iterations, bool converged, double elbo, size_t eval_every) {
  if (!plot || !has_values(history)) return invalid("plot_variational: missing plot builder or history");
  const size_t n = history.size;
  if (n) {
    if (n > SIZE_MAX / (2 * sizeof(double))) return too_large();
    double* x = datamunge_alloc(n * 2 * sizeof *x);
    if (!x) return no_memory();
    double* y = x + n;
    for (size_t i = 0; i < n; ++i) x[i] = (double)((i + 1) * eval_every);
    copy(y, history);
    const double lo = min_of(y, n), hi = max_of(y, n);
    const double pad = maximum(1e-9, 0.15 * (hi - lo));
    const datamunge_status status = line_points(plot, x, y, n, "", 1.6, 3.5);
    datamunge_free(x);
    if (status != DATAMUNGE_OK) return status;
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), lo - pad, hi + pad));
  }
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "%zu iterations; %s; final ELBO %.4g", iterations,
      converged ? "converged" : "tolerance not met", elbo);
  return named(plot, "ELBO trace", &subtitle, "Iteration", "ELBO estimate");
}

/** @brief Draws reference and variational KDE curves on a common scale. */
static datamunge_status density_panel(datamunge_plot_PlotBuilder* p, datamunge_cvec_f64 v, datamunge_cvec_f64 r,
                                     double lo, double hi, datamunge_text name) {
  const double pad = 0.05 * (hi - lo);
  double grid[200], y[200];
  datamunge_stats_detail_linspace(lo - pad, hi + pad, 200, grid);
  const datamunge_cvec_f64 g = datamunge_cvec_f64_of(grid, 200);
  double top = 0;
  if (r.size) {
    DATAMUNGE_TRY(datamunge_plot_kernel_density(r, g, 0, y));
    top = maximum(top, max_of(y, 200));
    DATAMUNGE_TRY(datamunge_plot_line(p, grid, 200, y, 200, datamunge_text_of("reference"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 2));
  }
  DATAMUNGE_TRY(datamunge_plot_kernel_density(v, g, 0, y));
  top = maximum(top, max_of(y, 200));
  DATAMUNGE_TRY(datamunge_plot_line(p, grid, 200, y, 200, datamunge_text_of("variational"),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 2));
  datamunge_text_buffer subtitle = {0};
  if (r.size) appendf(&subtitle, "SD ratio (variational / reference) %.2f", sd_of(v.data, v.size) / sd_of(r.data, r.size));
  else appendf(&subtitle, "variational mean %.3g, SD %.3g", sum_of(v.data, v.size) / (double)v.size, sd_of(v.data, v.size));
  DATAMUNGE_TRY(captions(p, name, &subtitle, name, "Density"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, top * 1.3);
}

datamunge_status datamunge_bayes_plot_variational_marginal(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64* draws, size_t draw_count, const datamunge_cvec_f64* reference,
    size_t reference_count, size_t parameter, datamunge_text name) {
  if (draw_count < 2) return invalid("plot_variational: need at least 2 draws");
  if (!plot || !draws || (reference_count && !reference) || !has_text(name))
    return invalid("plot_variational: missing data, name or plot builder");
  if (draw_count > SIZE_MAX - reference_count || draw_count + reference_count > SIZE_MAX / (2 * sizeof(double)))
    return too_large();
  const size_t n = draw_count + reference_count;
  double* work = datamunge_alloc(2 * n * sizeof *work);
  if (!work) return no_memory();
  double* sorted = work + n;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_cvec_f64 row = i < draw_count ? draws[i] : reference[i - draw_count];
    if (!row.data || parameter >= row.size) {
      status = invalid(i < draw_count ? "plot_variational: draw rows must have one value per parameter"
                                      : "plot_variational: reference rows must have one value per parameter");
      goto done;
    }
    work[i] = sorted[i] = datamunge_cvec_f64_get(row, parameter);
  }
  qsort(sorted, n, sizeof *sorted, ascending);
  status = density_panel(plot, datamunge_cvec_f64_of(work, draw_count),
      datamunge_cvec_f64_of(work + draw_count, reference_count), sorted_quantile(sorted, n, .001),
      sorted_quantile(sorted, n, .999), name);
done:
  datamunge_free(work);
  return status;
}

/** @brief Holds one SMC schedule's plotted coordinates and resampling annotations. */
typedef struct Schedule {
  double* stages;   /**< Stage indices. */
  double* temp;     /**< Log inverse temperatures. */
  double* ess;      /**< Effective sample fractions. */
  double* accept;   /**< Mean move acceptance rates. */
  double* scale;    /**< Proposal scales. */
  double* resample; /**< Stage indices for resampling. */
  double* fractions; /**< ESS fractions at the resampling stages. */
} Schedule;

/** @brief Draws the three SMC schedule and move panels. */
static datamunge_status smc_schedule(datamunge_plot_PlotBuilder* panels, const datamunge_bayes_SmcPlotStage* stages,
    size_t n, size_t particles, double evidence, double threshold, double* work) {
  Schedule s = {work, work + n, work + 2*n, work + 3*n, work + 4*n, work + 5*n, work + 6*n};
  size_t flags = 0;
  for (size_t k = 0; k < n; ++k) {
    s.stages[k] = (double)(k + 1);
    s.temp[k] = log10(maximum(stages[k].temperature, 1e-300));
    s.ess[k] = stages[k].ess / (double)particles;
    s.accept[k] = stages[k].acceptance_rate;
    s.scale[k] = stages[k].scale;
    if (stages[k].resampled) {
      s.resample[flags] = s.stages[k];
      s.fractions[flags++] = s.ess[k];
    }
  }
  const double xmax = (double)n + .5;
  DATAMUNGE_TRY(line_points(panels, s.stages, s.temp, n, "", 1.6, 4));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "%zu stages; log evidence %.3f", n, evidence);
  DATAMUNGE_TRY(named(panels, "Tempering schedule", &subtitle, "Stage", "log10 inverse temperature"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(panels), .5, xmax));
  ++panels;
  DATAMUNGE_TRY(datamunge_plot_abline(panels, threshold, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 1));
  DATAMUNGE_TRY(line_points(panels, s.stages, s.ess, n, "", 1.6, 3.5));
  if (flags) DATAMUNGE_TRY(datamunge_plot_points(panels, s.resample, flags, s.fractions, flags, datamunge_text_of("resampled"),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 5.5));
  appendf(&subtitle, "ESS / N after reweighting; resampled at %zu of %zu stages", flags, n);
  DATAMUNGE_TRY(named(panels, "Effective sample size", &subtitle, "Stage", "ESS / N"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(panels), .5, xmax));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(panels), 0, 1.2));
  ++panels;
  const double smax = maximum(1, max_of(s.scale, n));
  for (size_t i = 0; i < n; ++i) s.scale[i] /= smax;
  DATAMUNGE_TRY(line_points(panels, s.stages, s.accept, n, "acceptance rate", 1.6, 3.5));
  appendf(&subtitle, "proposal scale / %.2g", smax);
  const datamunge_status status = subtitle.failed ? no_memory()
      : datamunge_plot_line(panels, s.stages, n, s.scale, n, datamunge_text_n(subtitle.data, subtitle.size),
          (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, 1.4);
  datamunge_text_buffer_free(&subtitle);
  if (status != DATAMUNGE_OK) return status;
  appendf(&subtitle, "mean acceptance %.2f", sum_of(s.accept, n) / (double)n);
  DATAMUNGE_TRY(named(panels, "Move step", &subtitle, "Stage", "Rate"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(panels), .5, xmax));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(panels), 0, 1.3);
}

/** @brief Selects a recorded parent when the ancestry view matches the population. */
static size_t parent_of(const datamunge_bayes_SmcPlotStage* stage, size_t n, size_t particle) {
  return stage->ancestors.size == n ? datamunge_cvec_sz_get(stage->ancestors, particle) : particle;
}

/** @brief Selects how an ancestry edge is drawn (0 omitted, 1 gray, 2 blue). */
static size_t edge_group(bool survives, size_t survivors, size_t particle, size_t step) {
  const bool thin_ok = particle % step == 0;
  return survives && (survivors <= 150 || thin_ok) ? 2 : (thin_ok ? 1 : 0);
}

/** @brief Writes the four coordinates of one ancestry edge into its group. */
static void write_edge(double* values, size_t count, size_t i, size_t stage, size_t parent, size_t child) {
  values[i] = (double)stage;
  values[count + i] = (double)parent;
  values[2 * count + i] = (double)(stage + 1);
  values[3 * count + i] = (double)child;
}

/** @brief Builds selected ancestry edges in original stage and particle order. */
static datamunge_status genealogy_edges(datamunge_plot_PlotBuilder* p, const datamunge_bayes_SmcPlotStage* stages,
    size_t s, size_t n, const unsigned char* alive) {
  const size_t step = n / 120 > 0 ? n / 120 : 1;
  size_t counts[3] = {0, 0, 0};
  double* work = NULL;
  for (size_t pass = 0; pass < 2; ++pass) {
    size_t cursor[3] = {0, 0, 0};
    for (size_t k = 0; k < s; ++k) {
      const unsigned char* row = alive + (k + 1) * n;
      size_t live = 0;
      for (size_t i = 0; i < n; ++i) live += row[i];
      for (size_t i = 0; i < n; ++i) {
        const size_t group = edge_group(row[i] != 0, live, i, step);
        if (!group) continue;
        if (!pass) ++counts[group];
        else write_edge(work + (group == 2 ? 4 * counts[1] : 0), counts[group], cursor[group]++,
            k, parent_of(stages + k, n, i), i);
      }
    }
    if (!pass) {
      if (counts[1] + counts[2] > SIZE_MAX / (4 * sizeof(double))) return too_large();
      work = datamunge_alloc(4 * (counts[1] + counts[2]) * sizeof *work);
      if (!work) return no_memory();
    }
  }
  datamunge_status status = DATAMUNGE_OK;
  for (size_t group = 1; group <= 2 && status == DATAMUNGE_OK; ++group) {
    const size_t m = counts[group];
    if (!m) continue;
    double* e = work + (group == 2 ? 4 * counts[1] : 0);
    const datamunge_plot_RGB color = group == 1 ? opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_GREY, .35)
                                                 : opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, .8);
    status = datamunge_plot_segments(p, e, m, e + m, m, e + 2*m, m, e + 3*m, m, color, group == 1 ? .6 : .9);
  }
  datamunge_free(work);
  return status;
}

/** @brief Traces the final particles back through their ancestors, then draws the genealogy. */
static datamunge_status genealogy(datamunge_plot_PlotBuilder* p, const datamunge_bayes_SmcPlotStage* stages,
    size_t s, size_t n) {
  unsigned char* alive = datamunge_calloc(s + 1, n);
  if (!alive) return no_memory();
  memset(alive + s * n, 1, n);
  for (size_t k = s; k-- > 0;) {
    for (size_t i = 0; i < n; ++i) {
      const size_t parent = parent_of(stages + k, n, i);
      if (parent >= n) {
        datamunge_free(alive);
        return invalid("plot_smc: ancestor index out of range");
      }
      if (alive[(k + 1) * n + i]) alive[k*n + parent] = 1;
    }
  }
  size_t roots = 0;
  for (size_t i = 0; i < n; ++i) roots += alive[i];
  const datamunge_status status = genealogy_edges(p, stages, s, n, alive);
  datamunge_free(alive);
  if (status != DATAMUNGE_OK) return status;
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "final particles descend from %zu of %zu initial particles", roots, n);
  DATAMUNGE_TRY(named(p, "Particle genealogy", &subtitle, "Stage (0: prior draws)", "Particle index"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), -.3, (double)s + .3));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -.02 * (double)n, 1.02 * (double)n);
}

datamunge_status datamunge_bayes_plot_smc(datamunge_plot_PlotBuilder panels[4],
    const datamunge_bayes_SmcPlotStage* stages, size_t stage_count, size_t particle_count,
    double log_evidence, double resample_threshold) {
  if (!stages || !stage_count) return invalid("plot_smc: no stages");
  if (!particle_count) return invalid("plot_smc: no particles");
  if (!panels) return invalid("plot_smc: missing plot builders");
  if (stage_count > SIZE_MAX / (7 * sizeof(double)) || stage_count + 1 > SIZE_MAX / particle_count) return too_large();
  for (size_t k = 0; k < stage_count; ++k)
    if (stages[k].ancestors.size == particle_count && !stages[k].ancestors.data) return invalid("plot_smc: missing ancestor indices");
  double* work = datamunge_alloc(7 * stage_count * sizeof *work);
  if (!work) return no_memory();
  const datamunge_status status = smc_schedule(panels, stages, stage_count, particle_count, log_evidence, resample_threshold, work);
  datamunge_free(work);
  if (status != DATAMUNGE_OK) return status;
  return genealogy(panels + 3, stages, stage_count, particle_count);
}

/** @brief Draws the upper-tail empirical and fitted quantiles. */
static datamunge_status tail_fit(datamunge_plot_PlotBuilder* right, double* rel, size_t s,
                                const datamunge_bayes_ParetoSmoothedWeights* fit, double* work) {
  const size_t m = fit->tail_length;
  if (m > 0 && isfinite(fit->pareto_sigma)) {
    qsort(rel, s, sizeof *rel, ascending);
    double* rank = work, *emp = rank + m, *fitted = emp + m;
    for (size_t j = 0; j < m; ++j) {
      const double p = ((double)j + .5) / (double)m;
      const double q = fit->pareto_sigma * expm1(-fit->pareto_k * log1p(-p)) / fit->pareto_k;
      rank[j] = (double)(j + 1);
      emp[j] = log10(rel[s - m + j]);
      fitted[j] = log10(fit->tail_cutoff + q);
    }
    DATAMUNGE_TRY(datamunge_plot_points(right, rank, m, emp, m, datamunge_text_of("largest raw weights"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 4));
    DATAMUNGE_TRY(datamunge_plot_line(right, rank, m, fitted, m, datamunge_text_of("fitted Pareto quantiles"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 2));
    const double lo = minimum(min_of(emp, m), min_of(fitted, m)), hi = maximum(max_of(emp, m), max_of(fitted, m));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(right),
        lo - .05 * (hi - lo + .1), hi + .3 * (hi - lo + .1)));
  }
  double threshold = 0;
  DATAMUNGE_TRY(datamunge_bayes_pareto_k_threshold(s, &threshold));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "largest %zu weights; k = %.2f (reliable below %.2f)", m, fit->pareto_k, threshold);
  return named(right, "Pareto tail fit", &subtitle, "Rank within the tail", "log10 weight / largest weight");
}

/** @brief Draws normalized importance weights, then reuses scratch for the tail fit. */
static datamunge_status weight_panels(datamunge_plot_PlotBuilder* left, datamunge_plot_PlotBuilder* right,
    const datamunge_bayes_ParetoSmoothedWeights* fit, const double* ratios, size_t n, double efficiency, double* work) {
  double* rel = work, *idx = rel + n, *w = idx + n;
  const double top = max_of(ratios, n);
  double sum = 0, ss = 0;
  for (size_t i = 0; i < n; ++i) {
    rel[i] = exp(ratios[i] - top);
    sum += rel[i];
  }
  for (size_t i = 0; i < n; ++i) {
    w[i] = rel[i] / sum;
    ss += w[i] * w[i];
    idx[i] = (double)(i + 1);
  }
  DATAMUNGE_TRY(datamunge_plot_abline(left, 1.0 / (double)n, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 1));
  DATAMUNGE_TRY(datamunge_plot_points(left, idx, n, w, n, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_POINT, 3));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "ESS %.0f raw, %.0f after Pareto smoothing, of %zu draws; black: 1 / S",
      efficiency / ss, fit->effective_sample_size, n);
  DATAMUNGE_TRY(named(left, "Normalised importance weights", &subtitle, "Draw", "Weight"));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(left), 0, max_of(w, n) * 1.15));
  return tail_fit(right, rel, n, fit, idx);
}

datamunge_status datamunge_bayes_plot_importance_weights(datamunge_plot_PlotBuilder* weights,
    datamunge_plot_PlotBuilder* tail, datamunge_cvec_f64 log_ratios, double relative_efficiency) {
  const size_t n = log_ratios.size;
  if (n < 25) return invalid("plot_importance_weights: need at least 25 ratios");
  if (!weights || !tail || !log_ratios.data) return invalid("plot_importance_weights: missing ratios or builder");
  if (n > SIZE_MAX / (4 * sizeof(double))) return too_large();
  double* owned = log_ratios.stride == 1 ? NULL : datamunge_alloc(n * sizeof *owned);
  if (log_ratios.stride != 1 && !owned) return no_memory();
  if (owned) copy(owned, log_ratios);
  const double* ratios = owned ? owned : log_ratios.data;
  datamunge_bayes_ParetoSmoothedWeights fit = {0};
  datamunge_status status = datamunge_bayes_pareto_smoothed_importance_sampling(ratios, n, relative_efficiency, &fit);
  if (status == DATAMUNGE_OK) {
    const size_t tail_size = 3 * fit.tail_length;
    const size_t work_size = n + (tail_size > 2 * n ? tail_size : 2 * n);
    double* work = datamunge_alloc(work_size * sizeof *work);
    status = work ? weight_panels(weights, tail, &fit, ratios, n, relative_efficiency, work) : no_memory();
    datamunge_free(work);
  }
  datamunge_bayes_ParetoSmoothedWeights_free(&fit);
  datamunge_free(owned);
  return status;
}

/** @brief Threshold of the smallest highest-density region of the requested mass. */
static double hdr_threshold(const double* sorted, size_t n, double cell, double mass) {
  double total = 0, acc = 0;
  for (size_t i = 0; i < n; ++i) total += sorted[i] * cell;
  for (size_t i = 0; i < n; ++i) {
    acc += sorted[i] * cell;
    if (acc >= mass * total) return sorted[i];
  }
  return sorted[n - 1];
}

/** @brief Inclusive bounds of a displayed grid slice. */
typedef struct Cells {
  size_t first; /**< First cell. */
  size_t last;  /**< Last cell. */
} Cells;

/** @brief Finds the central 99.9% window and pads it by a quarter of its width. */
static Cells central_cells(datamunge_cvec_f64 f) {
  const double mass = .999;
  double total = 0, acc = 0;
  for (size_t i = 0; i < f.size; ++i) total += datamunge_cvec_f64_get(f, i);
  size_t first = 0, last = f.size - 1;
  bool found = false;
  for (size_t i = 0; i < f.size; ++i) {
    acc += datamunge_cvec_f64_get(f, i);
    if (!found && acc > (1 - mass) / 2 * total) {
      first = i;
      found = true;
    }
    if (acc >= (1 + mass) / 2 * total) {
      last = i;
      break;
    }
  }
  const size_t width = (last - first) / 4;
  const size_t pad = width > 2 ? width : 2;
  return (Cells){first > pad ? first - pad : 0, pad >= f.size - last ? f.size - 1 : last + pad};
}

/** @brief Validates the shape of one grid marginal. */
static bool valid_marginal(datamunge_cvec_f64 grid, datamunge_cvec_f64 density) {
  return grid.size >= 2 && grid.size == density.size && grid.data && density.data;
}

/** @brief Renders an HDR marginal using sorted and display scratch. */
static datamunge_status grid_marginal(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 grid,
    datamunge_cvec_f64 density, datamunge_text name, double mean, double sd, double mass, double* work) {
  const size_t n = grid.size;
  const double h = datamunge_cvec_f64_get(grid, 1) - datamunge_cvec_f64_get(grid, 0);
  copy(work, density);
  const double peak = max_of(work, n);
  qsort(work, n, sizeof *work, descending);
  const double cut = hdr_threshold(work, n, h, mass);
  size_t pieces = 0;
  bool open = false;
  for (size_t i = 0; i < n; ++i) {
    const double x = datamunge_cvec_f64_get(grid, i), y = datamunge_cvec_f64_get(density, i);
    if (y >= cut) {
      DATAMUNGE_TRY(bar(plot, x - h/2, x + h/2, y, ((datamunge_plot_RGB){191, 219, 254, 1})));
      if (!open) ++pieces;
      open = true;
    } else open = false;
  }
  const Cells c = central_cells(density);
  const size_t shown = c.last - c.first + 1;
  double* x = work, *y = x + shown;
  copy(x, slice(grid, c.first, shown));
  copy(y, slice(density, c.first, shown));
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, shown, y, shown, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 2));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), x[0] - h/2, x[shown - 1] + h/2));
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "mean %.3g, SD %.3g; %g%% HDR (shaded) in %zu piece%s", mean, sd, 100 * mass, pieces,
      pieces == 1 ? "" : "s");
  DATAMUNGE_TRY(captions(plot, name, &subtitle, name, "Marginal density"));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, peak * 1.15);
}

datamunge_status datamunge_bayes_plot_grid_marginal(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 grid, datamunge_cvec_f64 density, datamunge_text name, double mean, double sd, double mass) {
  if (!(mass > 0 && mass < 1)) return invalid("plot_grid_posterior: mass must be in (0, 1)");
  if (!valid_marginal(grid, density)) return invalid("plot_grid_posterior: malformed marginal");
  if (!plot || !has_text(name)) return invalid("plot_grid_posterior: missing builder or name");
  if (grid.size > SIZE_MAX / (2 * sizeof(double))) return too_large();
  double* work = datamunge_alloc(grid.size * 2 * sizeof *work);
  if (!work) return no_memory();
  const datamunge_status status = grid_marginal(plot, grid, density, name, mean, sd, mass, work);
  datamunge_free(work);
  return status;
}

/** @brief Draws contours on the cropped native grid. */
static datamunge_status joint_contours(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64 grid[2],
    const datamunge_cvec_f64 marginals[2], const datamunge_cvec_f64* density, double* flat, size_t total) {
  const double peak = max_of(flat, total);
  qsort(flat, total, sizeof *flat, descending);
  const double cell = (datamunge_cvec_f64_get(grid[0], 1) - datamunge_cvec_f64_get(grid[0], 0)) *
                      (datamunge_cvec_f64_get(grid[1], 1) - datamunge_cvec_f64_get(grid[1], 0));
  const double mass[] = {.95, .8, .5};
  double levels[5] = {0};
  size_t length = 1;
  for (size_t i = 0; i < 3; ++i) {
    const double z = hdr_threshold(flat, total, cell, mass[i]);
    if (z > levels[length - 1]) levels[length++] = z;
  }
  if (peak * 1.0001 > levels[length - 1]) levels[length++] = peak * 1.0001;
  const Cells a = central_cells(marginals[0]), b = central_cells(marginals[1]);
  const size_t nx = a.last - a.first + 1, ny = b.last - b.first + 1;
  if (nx > SIZE_MAX / sizeof(datamunge_cvec_f64) || nx + ny > total) return too_large();
  datamunge_cvec_f64* rows = datamunge_alloc(nx * sizeof *rows);
  if (!rows) return no_memory();
  for (size_t i = 0; i < nx; ++i) rows[i] = slice(density[a.first + i], b.first, ny);
  double* x = flat, *y = x + nx;
  copy(x, slice(grid[0], a.first, nx));
  copy(y, slice(grid[1], b.first, ny));
  const datamunge_plot_RGB palette[] = {{255, 255, 255, 1}, {191, 219, 254, 1}, {96, 165, 250, 1}, {29, 78, 216, 1}};
  datamunge_plot_FilledContourOptions options = datamunge_plot_FilledContourOptions_default();
  options.levels = levels;
  options.n_levels = length;
  options.has_scale = true;
  options.draw_lines = true;
  datamunge_status status = datamunge_plot_ColorScale_sequential(0, peak, palette, 4, &options.scale);
  if (status == DATAMUNGE_OK) status = datamunge_plot_add_filled_contours(plot, x, nx, y, ny, rows, nx, &options);
  datamunge_free(rows);
  return status;
}

datamunge_status datamunge_bayes_plot_grid_joint(datamunge_plot_PlotBuilder* plot,
    const datamunge_cvec_f64 grid[2], const datamunge_cvec_f64 marginals[2], const datamunge_cvec_f64* density, size_t density_rows,
    const datamunge_text names[2], datamunge_cvec_f64 mean, double edge_mass) {
  if (!plot || !density || !grid || !marginals || !names || !has_values(mean) || !has_text(names[0]) || !has_text(names[1]))
    return invalid("plot_grid_posterior: missing joint density or labels");
  if (!valid_marginal(grid[0], marginals[0]) || !valid_marginal(grid[1], marginals[1]))
    return invalid("plot_grid_posterior: malformed marginal");
  const size_t nx = grid[0].size, ny = grid[1].size;
  if (density_rows != nx) return invalid("plot_grid_posterior: malformed joint density");
  if (nx > SIZE_MAX / sizeof(double) / ny) return too_large();
  const size_t total = nx * ny;
  double* flat = datamunge_alloc(total * sizeof *flat);
  if (!flat) return no_memory();
  for (size_t i = 0; i < nx; ++i) {
    if (density[i].size != ny || !density[i].data) {
      datamunge_free(flat);
      return invalid("plot_grid_posterior: malformed joint density");
    }
    copy(flat + i * ny, density[i]);
  }
  const datamunge_status status = joint_contours(plot, grid, marginals, density, flat, total);
  datamunge_free(flat);
  if (status != DATAMUNGE_OK) return status;
  if (mean.size >= 2) {
    const double x = datamunge_cvec_f64_get(mean, 0), y = datamunge_cvec_f64_get(mean, 1);
    DATAMUNGE_TRY(datamunge_plot_points(plot, &x, 1, &y, 1, datamunge_text_of("posterior mean"),
        (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_RED, 6));
  }
  datamunge_text_buffer title = {0}, subtitle = {0};
  datamunge_text_append(&title, names[0]);
  datamunge_text_append(&title, datamunge_text_of(" and "));
  datamunge_text_append(&title, names[1]);
  appendf(&subtitle, "50%%, 80%% and 95%% HDRs; mass in outer cells %.2g", edge_mass);
  if (title.failed) subtitle.failed = 1;
  const datamunge_status result = captions(plot, datamunge_text_n(title.data, title.size), &subtitle, names[0], "");
  datamunge_text_buffer_free(&title);
  if (result != DATAMUNGE_OK) return result;
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, names[1]);
}

/** @brief Checks the retained INLA grid shape before indexing it. */
static bool has_integration_points(const datamunge_bayes_INLAResultView* fit) {
  return fit && fit->theta_dim && fit->theta_grid_weights.size &&
      fit->theta_grid_weights.size <= SIZE_MAX / fit->theta_dim &&
      fit->theta_grid.size == fit->theta_dim * fit->theta_grid_weights.size &&
      fit->theta_grid.data && fit->theta_grid_weights.data;
}

/** @brief Reads a coordinate on the row-major integration grid. */
static double theta_at(const datamunge_bayes_INLAResultView* fit, size_t point, size_t axis) {
  return datamunge_cvec_f64_get(fit->theta_grid, point * fit->theta_dim + axis);
}

/** @brief Integration key and original index for a stable coordinate order. */
typedef struct ThetaOrder {
  double coordinate; /**< Coordinate sort key. */
  size_t index;      /**< Index before sorting. */
} ThetaOrder;

/** @brief Sorts coordinates, with tied points in input order. */
static int compare_theta(const void* a, const void* b) {
  const ThetaOrder* x = a;
  const ThetaOrder* y = b;
  const int order = ascending(&x->coordinate, &y->coordinate);
  return order ? order : (x->index > y->index) - (x->index < y->index);
}

/** @brief Draws the one-dimensional normalized point densities. */
static datamunge_status inla_density(datamunge_plot_PlotBuilder* p, const datamunge_bayes_INLAResultView* fit,
                                     double volume, double* peak) {
  const size_t n = fit->theta_grid_weights.size;
  if (n > SIZE_MAX / sizeof(ThetaOrder) || n > SIZE_MAX / (2 * sizeof(double))) return too_large();
  ThetaOrder* order = datamunge_alloc(n * sizeof *order);
  double* x = datamunge_alloc(2 * n * sizeof *x);
  if (!order || !x) {
    datamunge_free(order);
    datamunge_free(x);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) order[i] = (ThetaOrder){theta_at(fit, i, 0), i};
  qsort(order, n, sizeof *order, compare_theta);
  double* y = x + n;
  for (size_t i = 0; i < n; ++i) {
    x[i] = order[i].coordinate;
    const size_t point = order[i].index;
    const double vol = fit->theta_grid_cell_volumes.size == n && fit->theta_grid_cell_volumes.data
        ? datamunge_cvec_f64_get(fit->theta_grid_cell_volumes, point) : volume;
    y[i] = datamunge_cvec_f64_get(fit->theta_grid_weights, point) / vol;
  }
  *peak = max_of(y, n);
  const datamunge_status status = line_points(p, x, y, n, "", 2, 4);
  datamunge_free(x);
  datamunge_free(order);
  return status;
}

/** @brief Draws a weighted histogram of one coordinate in a multivariate integration grid. */
static datamunge_status inla_histogram(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_INLAResultView* fit,
                                       size_t axis, double* peak) {
  const size_t n = fit->theta_grid_weights.size;
  double lo = theta_at(fit, 0, axis), hi = lo;
  for (size_t i = 0; i < n; ++i) {
    const double x = theta_at(fit, i, axis);
    if (!isfinite(x)) return invalid("plot_inla: nonfinite hyperparameter coordinate");
    lo = minimum(lo, x);
    hi = maximum(hi, x);
  }
  const double width = hi > lo ? (hi - lo) / 20 : 1;
  if (!(width > 0) || !isfinite(width)) return invalid("plot_inla: nonfinite hyperparameter range");
  double mass[20] = {0}, heights[20];
  for (size_t i = 0; i < n; ++i) {
    const double index = (theta_at(fit, i, axis) - lo) / width;
    const size_t bin = index >= 19 ? 19 : (size_t)index;
    mass[bin] += datamunge_cvec_f64_get(fit->theta_grid_weights, i);
  }
  for (size_t b = 0; b < 20; ++b) {
    const double a = lo + width * (double)b, c = a + width;
    heights[b] = mass[b] / width;
    if (heights[b] > 0) DATAMUNGE_TRY(bar(plot, a, c, heights[b],
        opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, .55)));
  }
  *peak = max_of(heights, 20);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_bayes_plot_inla_marginal(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, size_t theta, datamunge_text name, double volume, double mean, double sd) {
  if (!has_integration_points(fit)) return invalid("plot_inla: no integration points");
  if (!plot || !has_text(name) || theta >= fit->theta_dim) return invalid("plot_inla: invalid marginal input");
  double peak = 0;
  const datamunge_status status = fit->theta_dim == 1 ? inla_density(plot, fit, volume, &peak)
                                                     : inla_histogram(plot, fit, theta, &peak);
  if (status != DATAMUNGE_OK) return status;
  datamunge_text_buffer title = {0}, subtitle = {0};
  datamunge_text_append(&title, datamunge_text_of("Hyperparameter "));
  datamunge_text_append(&title, name);
  appendf(&subtitle, "mean %.3g, SD %.3g; %zu integration points", mean, sd, fit->theta_grid_weights.size);
  if (title.failed) subtitle.failed = 1;
  const datamunge_status labels = captions(plot, datamunge_text_n(title.data, title.size), &subtitle, name, "Posterior density");
  datamunge_text_buffer_free(&title);
  if (labels != DATAMUNGE_OK) return labels;
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), 0, peak * 1.15);
}

/** @brief Draws scatter coordinates with weight-dependent opacities for two hyperparameters. */
static datamunge_status colored_points(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_INLAResultView* fit,
                                        double* x, double* y, double wmax) {
  const size_t n = fit->theta_grid_weights.size;
  if (n > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  datamunge_plot_RGB* colors = datamunge_alloc(n * sizeof *colors);
  if (!colors) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    x[i] = theta_at(fit, i, 0);
    y[i] = theta_at(fit, i, 1);
    colors[i] = opacity((datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE,
        .15 + .85 * datamunge_cvec_f64_get(fit->theta_grid_weights, i) / wmax);
  }
  const datamunge_status status = datamunge_plot_points_colored(plot, x, n, y, n, colors, n, 5);
  datamunge_free(colors);
  return status;
}

/** @brief Draws log-posterior points relative to the retained maximum. */
static datamunge_status log_points(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_INLAResultView* fit,
                                   double* x, double* y) {
  const size_t n = fit->theta_grid_weights.size;
  const bool logs = fit->theta_log_posterior.size == n && fit->theta_log_posterior.data;
  double top = 0.0;
  if (logs) {
    copy(y, fit->theta_log_posterior);
    top = max_of(y, n);
  }
  for (size_t i = 0; i < n; ++i) {
    x[i] = theta_at(fit, i, 0);
    y[i] = logs ? y[i] - top : copysign(NAN, 1.0);
  }
  return datamunge_plot_points(plot, x, n, y, n, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 4.5);
}

datamunge_status datamunge_bayes_plot_inla_points(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, const datamunge_text* names, size_t skipped, double edge_mass) {
  if (!has_integration_points(fit)) return invalid("plot_inla: no integration points");
  if (!plot || !names || !has_text(names[0]) || (fit->theta_dim > 1 && !has_text(names[1])))
    return invalid("plot_inla: missing integration builder or names");
  const size_t n = fit->theta_grid_weights.size;
  if (n > SIZE_MAX / (2 * sizeof(double))) return too_large();
  double* work = datamunge_alloc(2 * n * sizeof *work);
  if (!work) return no_memory();
  copy(work, fit->theta_grid_weights);
  const double wmax = max_of(work, n);
  const bool colored = fit->theta_dim > 1;
  const datamunge_status status = colored ? colored_points(plot, fit, work, work + n, wmax)
                                          : log_points(plot, fit, work, work + n);
  datamunge_free(work);
  if (status != DATAMUNGE_OK) return status;
  datamunge_text_buffer subtitle = {0};
  if (colored) appendf(&subtitle, "%zu retained, %zu skipped; darker = larger weight", n, skipped);
  else appendf(&subtitle, "%zu retained, %zu skipped; largest weight %.3f; edge mass %.2g", n, skipped, wmax, edge_mass);
  const datamunge_text title = datamunge_text_of("Integration points");
  if (!colored) return captions(plot, title, &subtitle, names[0], "log posterior − maximum");
  DATAMUNGE_TRY(captions(plot, title, &subtitle, names[0], ""));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, names[1]);
}

/** @brief Bisection of the original mixture CDF on its ten-SD window. */
static double mixture_quantile(const double* modes, const double* sd, datamunge_cvec_f64 w, double lo, double hi, double prob) {
  for (int i = 0; i < 200; ++i) {
    const double mid = .5 * (lo + hi);
    double cdf = 0;
    for (size_t j = 0; j < w.size; ++j) {
      const double s = sd[j], m = modes[j];
      const double c = s > 0 ? .5 * erfc(-(mid - m) / (s * 1.4142135623730950488))
                             : (mid >= m ? 1.0 : 0.0);
      cdf += datamunge_cvec_f64_get(w, j) * c;
    }
    if (cdf < prob) lo = mid;
    else hi = mid;
  }
  return .5 * (lo + hi);
}

/** @brief Assembles means and intervals for all chosen latent coordinates, with reversed ticks. */
static datamunge_status latent_layers(datamunge_plot_PlotBuilder* plot, const datamunge_bayes_INLAResultView* fit,
    datamunge_cvec_sz latent, const datamunge_text* names, size_t q, double level,
    double* work, double* components, datamunge_text* ticks, char* numeric) {
  const datamunge_cvec_f64 w = fit->theta_grid_weights;
  double* mean = work, *y = mean + q, *low = y + q, *high = low + q;
  double* modes = components, *sd = modes + w.size;
  for (size_t r = 0; r < q; ++r) {
    const size_t j = latent.size ? datamunge_cvec_sz_get(latent, r) : r;
    double lo = 1e300, hi = -1e300, m = 0;
    for (size_t i = 0; i < w.size; ++i) {
      modes[i] = datamunge_cvec_f64_get(fit->conditional_means[i], j);
      sd[i] = sqrt(maximum(0, datamunge_cmat_f64_get(fit->conditional_covariances[i], j, j)));
      lo = minimum(lo, modes[i] - 10 * sd[i]);
      hi = maximum(hi, modes[i] + 10 * sd[i]);
      m += datamunge_cvec_f64_get(w, i) * modes[i];
    }
    y[r] = (double)(q - 1 - r);
    mean[r] = m;
    low[r] = mixture_quantile(modes, sd, w, lo, hi, (1 - level) / 2);
    high[r] = mixture_quantile(modes, sd, w, lo, hi, (1 + level) / 2);
    if (names) ticks[q - 1 - r] = names[r];
    else {
      char* label = numeric + r * 32;
      const int length = datamunge_text_snprintf(label, 32, "x[%zu]", j);
      if (length < 0 || length >= 32) return no_memory();
      ticks[q - 1 - r] = datamunge_text_n(label, (size_t)length);
    }
  }
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, 0, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_LIGHT, 1));
  DATAMUNGE_TRY(datamunge_plot_segments(plot, low, q, y, q, high, q, y, q, (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_BLUE, 2));
  DATAMUNGE_TRY(datamunge_plot_points(plot, mean, q, y, q, datamunge_text_of(""),
      (datamunge_plot_RGB)DATAMUNGE_STATS_PLOT_INK, 5));
  DATAMUNGE_TRY(datamunge_plot_y_tick_labels(plot, ticks, q));
  const double xl = min_of(low, q), xh = max_of(high, q);
  datamunge_text_buffer subtitle = {0};
  appendf(&subtitle, "mixture mean and %g%% interval", 100 * level);
  DATAMUNGE_TRY(named(plot, "Latent field", &subtitle, "Value", ""));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot),
      xl - .08 * (xh - xl), xh + .08 * (xh - xl)));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(plot), -.6, (double)q - .4);
}

datamunge_status datamunge_bayes_plot_inla_latent(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_INLAResultView* fit, datamunge_cvec_sz latent, const datamunge_text* names, double level) {
  if (!has_integration_points(fit)) return invalid("plot_inla: no integration points");
  if (!(level > 0 && level < 1)) return invalid("plot_inla: level must be in (0, 1)");
  const size_t k = fit->theta_grid_weights.size;
  if (fit->conditional_means_size != k || fit->conditional_covariances_size != k ||
      !fit->conditional_means || !fit->conditional_covariances)
    return invalid("plot_inla: conditional fits missing");
  if (!plot || (latent.size && !latent.data)) return invalid("plot_inla: missing latent indices or builder");
  const size_t p = fit->conditional_means[0].size, q = latent.size ? latent.size : p;
  if (!q) return invalid("RPlot::segments: must not be empty");
  for (size_t r = 0; r < q; ++r) {
    if (latent.size && datamunge_cvec_sz_get(latent, r) >= p) return invalid("plot_inla: latent index out of range");
    if (names && !has_text(names[r])) return invalid("plot_inla: one name per shown latent coordinate");
  }
  for (size_t i = 0; i < k; ++i) {
    const datamunge_cmat_f64 cov = fit->conditional_covariances[i];
    const datamunge_cvec_f64 mu = fit->conditional_means[i];
    if (!cov.data || cov.rows != p || cov.cols != p || !mu.data || mu.size != p)
      return invalid("plot_inla: malformed conditional fit");
  }
  if (q > SIZE_MAX / (4 * sizeof(double)) || q > SIZE_MAX / 32 || q > SIZE_MAX / sizeof(datamunge_text) ||
      k > SIZE_MAX / (2 * sizeof(double))) return too_large();
  double* work = datamunge_alloc(4 * q * sizeof *work);
  double* components = datamunge_alloc(2 * k * sizeof *components);
  datamunge_text* ticks = datamunge_alloc(q * sizeof *ticks);
  char* numeric = names ? NULL : datamunge_alloc(32 * q);
  const datamunge_status status = work && components && ticks && (names || numeric)
      ? latent_layers(plot, fit, latent, names, q, level, work, components, ticks, numeric) : no_memory();
  datamunge_free(numeric);
  datamunge_free(ticks);
  datamunge_free(components);
  datamunge_free(work);
  return status;
}
