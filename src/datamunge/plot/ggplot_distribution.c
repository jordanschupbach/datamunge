/** @file ggplot_distribution.c
 *  @brief Native density estimates, density layers and violins.
 */
#include <datamunge/plot/ggplot_distribution.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief Number of points on the equally spaced density grid. */
enum { GRID_SIZE = 200 /**< Includes both padded endpoints. */ };

/** @brief Orders finite observations by value. */
static int compare(const void* first, const void* second) {
  const double a = *(const double*)first, b = *(const double*)second;
  return (a > b) - (a < b);
}

/** @brief Computes Silverman bandwidth using quartiles at truncated sample ranks. */
static double bandwidth(const double* sorted, size_t n) {
  double total = 0;
  for (size_t i = 0; i < n; ++i) total += sorted[i];
  const double mean = total / (double)n;
  double variance = 0;
  for (size_t i = 0; i < n; ++i) {
    const double delta = sorted[i] - mean;
    variance += delta * delta;
  }
  variance /= (double)(n - 1);
  const double sd = sqrt(variance);
  const double q1 = sorted[(size_t)(.25 * (double)(n - 1))];
  const double q3 = sorted[(size_t)(.75 * (double)(n - 1))];
  const double iqr = (q3 - q1) / 1.34;
  const double spread = iqr > 0 && iqr < sd ? iqr : sd;
  // The original expression is evaluated in the current rounding mode.
  const volatile double fifth = 5.0;
  return .9 * (spread > 0 ? spread : 1.0) * pow((double)n, -1.0 / fifth);
}

/** @brief Samples the Gaussian density on a padded grid, retaining sorted summation order. */
static datamunge_status estimate(datamunge_cvec_f64 sample, double* grid, double* density) {
  if (sample.size < 2 || !sample.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density: need at least two finite observations");
  if (sample.size > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "density: too many values");
  for (size_t i = 0; i < sample.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(sample, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density: need at least two finite observations");
  double* sorted = datamunge_alloc(sample.size * sizeof(*sorted));
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate density observations");
  for (size_t i = 0; i < sample.size; ++i) sorted[i] = datamunge_cvec_f64_get(sample, i);
  qsort(sorted, sample.size, sizeof(*sorted), compare);

  const double bw = bandwidth(sorted, sample.size);
  const double lo = sorted[0] - 3.0 * bw, hi = sorted[sample.size - 1] + 3.0 * bw;
  const double normalizer = (double)sample.size * bw * sqrt(0x1.921fb54442d18p+2);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t g = 0; g < GRID_SIZE; ++g) {
    const double position = lo + (hi - lo) * (double)g / (GRID_SIZE - 1);
    double total = 0;
    for (size_t i = 0; i < sample.size; ++i) {
      const double z = (position - sorted[i]) / bw;
      total += exp(-.5 * z * z);
    }
    grid[g] = position;
    density[g] = total / normalizer;
    if (!isfinite(grid[g]) || !isfinite(density[g])) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density: sample scale is outside the supported range");
      break;
    }
  }
  datamunge_free(sorted);
  return status;
}

datamunge_status datamunge_plot_density(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 sample,
    datamunge_text label, datamunge_plot_RGB color) {
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "density: missing plot");
  double grid[GRID_SIZE], density[GRID_SIZE];
  DATAMUNGE_TRY(estimate(sample, grid, density));
  return datamunge_plot_line(plot, grid, GRID_SIZE, density, GRID_SIZE, label, color, 2.0);
}

datamunge_status datamunge_plot_gg_density(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 sample,
    datamunge_plot_RGB color) {
  if (sample.size < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_density: need at least two values");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "geom_density: missing plot");
  double x[GRID_SIZE + 2], y[GRID_SIZE + 2];
  DATAMUNGE_TRY(estimate(sample, x + 1, y + 1));
  x[0] = x[1];
  x[GRID_SIZE + 1] = x[GRID_SIZE];
  y[0] = y[GRID_SIZE + 1] = 0;
  DATAMUNGE_TRY(datamunge_plot_polygon(plot, x, GRID_SIZE + 2, y, GRID_SIZE + 2, color, true));
  return datamunge_plot_line(plot, x + 1, GRID_SIZE, y + 1, GRID_SIZE, (datamunge_text){0}, color, 1.5);
}

datamunge_status datamunge_plot_violin(datamunge_plot_PlotBuilder* plot, double position, datamunge_cvec_f64 sample,
    double width, datamunge_plot_RGB color) {
  const double half = width / 2;
  if (!isfinite(position) || !(width > 0) || !isfinite(width) ||
      !isfinite(position + half) || !isfinite(position - half))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "violin: center and width must define finite bounds and width must be positive");
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "violin: missing plot");
  double x[2 * GRID_SIZE], y[2 * GRID_SIZE];
  DATAMUNGE_TRY(estimate(sample, y, x));
  double peak = x[0];
  for (size_t i = 1; i < GRID_SIZE; ++i) if (peak < x[i]) peak = x[i];
  if (!(peak > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "violin: expected a positive density");
  for (size_t i = 0; i < GRID_SIZE; ++i) {
    const size_t reflected = 2 * GRID_SIZE - 1 - i;
    const double offset = (x[i] / peak) * half;
    x[i] = position + offset;
    x[reflected] = position - offset;
    y[reflected] = y[i];
  }
  return datamunge_plot_polygon(plot, x, 2 * GRID_SIZE, y, 2 * GRID_SIZE, color, true);
}
