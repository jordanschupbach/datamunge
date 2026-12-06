/** @file splom_numeric.c
 *  @brief Native paired-number panels for Splom.
 */
#include <datamunge/plot/splom_numeric.h>

#include "../base/order_statistic.h"

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Counts used by the legacy panel grids. */
enum {
  curve_grid = 64,   /**< Fit and prediction band coordinates. */
  density_grid = 48, /**< Density samples along each axis. */
  contour_count = 4  /**< Highest-density regions per group. */
};

/** @brief Contiguous complete coordinate pairs, partitioned by group in stable row order. */
typedef struct Groups {
  size_t count;   /**< Groups (one even for ungrouped input). */
  size_t* ends;   /**< Exclusive end offset per group. */
  double* x;      /**< Horizontal points, owning both coordinate arrays. */
  double* y;      /**< Vertical points. */
} Groups;

/** @brief Coordinates of one group. */
typedef struct Sample {
  const double* x; /**< Horizontal coordinates. */
  const double* y; /**< Vertical coordinates. */
  size_t count;     /**< Number of complete pairs. */
} Sample;

/** @brief Reports missing complete cases using the variable names. */
static datamunge_status no_pairs(const datamunge_plot_SplomPairs* pairs) {
  const datamunge_text x = pairs->x_name, y = pairs->y_name;
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: no complete rows for %.*s vs %.*s",
      x.size > INT_MAX ? INT_MAX : (int)x.size, x.data ? x.data : "",
      y.size > INT_MAX ? INT_MAX : (int)y.size, y.data ? y.data : "");
}

/** @brief Reports an unrepresentable pairs panel allocation. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Splom::panel: too many observations or groups");
}

/** @brief Reports scratch allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate Splom numeric panel");
}

/** @brief Frees the partitions and sampled coordinates. */
static void groups_free(Groups groups) {
  datamunge_free(groups.x);
  datamunge_free(groups.ends);
}

/** @brief Resolves the group of a source row, using SIZE_MAX for an excluded row. */
static size_t group_of(const datamunge_plot_SplomPairs* pairs, bool grouped, size_t row) {
  if (!isfinite(pairs->x[row]) || !isfinite(pairs->y[row])) return SIZE_MAX;
  if (!grouped) return 0;
  const int group = pairs->group[row];
  return group >= 0 ? (size_t)group : SIZE_MAX;
}

/** @brief Filters complete pairs and groups them without changing their input order. */
static datamunge_status gather(const datamunge_plot_SplomPairs* pairs, Groups* out) {
  if (!pairs || (pairs->count && (!pairs->x || !pairs->y)) ||
      (pairs->n_colors && !pairs->palette) || (pairs->n_points && !pairs->points))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing pairs or colors");
  const bool grouped = pairs->n_groups && !pairs->n_points;
  const size_t groups = grouped ? pairs->n_groups : 1;
  if (grouped && !pairs->group)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing group indices");
  if (groups > SIZE_MAX / sizeof(size_t) || pairs->count > SIZE_MAX / sizeof(double) / 2) return too_large();
  size_t* ends = datamunge_calloc(groups, sizeof(*ends));
  if (!ends) return no_memory();
  size_t complete = 0;
  for (size_t i = 0; i < pairs->count; ++i) {
    const size_t g = group_of(pairs, grouped, i);
    if (g == SIZE_MAX) continue;
    if (g >= groups) {
      datamunge_free(ends);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: group index out of range");
    }
    ++ends[g];
    ++complete;
  }
  if (!complete) {
    datamunge_free(ends);
    return no_pairs(pairs);
  }
  double* x = datamunge_alloc(2 * complete * sizeof(*x));
  if (!x) {
    datamunge_free(ends);
    return no_memory();
  }
  double* y = x + complete;
  size_t start = 0;
  for (size_t g = 0; g < groups; ++g) {
    const size_t count = ends[g];
    ends[g] = start;
    start += count;
  }
  for (size_t i = 0; i < pairs->count; ++i) {
    const size_t g = group_of(pairs, grouped, i);
    if (g == SIZE_MAX) continue;
    const size_t k = ends[g]++;
    x[k] = pairs->x[i];
    y[k] = pairs->y[i];
  }
  *out = (Groups){groups,ends,x,y};
  return DATAMUNGE_OK;
}

/** @brief Selects one group inside the contiguous pair storage. */
static Sample group_sample(Groups groups, size_t g) {
  const size_t start = g ? groups.ends[g-1] : 0;
  return (Sample){groups.x + start, groups.y + start, groups.ends[g] - start};
}

/** @brief Uses the group palette only when row-specific coloring is inactive. */
static datamunge_plot_RGB group_color(const datamunge_plot_SplomPairs* pairs, size_t g) {
  if (pairs->n_points || !pairs->n_groups || !pairs->n_colors) return pairs->color;
  return pairs->palette[g % pairs->n_colors];
}

/** @brief Copies a color with its opacity multiplied by the given amount. */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double alpha) {
  color.alpha *= alpha;
  return color;
}

void datamunge_plot_splom_range(const double* values, size_t count, double range[2]) {
  double lo = INFINITY, hi = -INFINITY;
  for (size_t i = 0; i < count; ++i) {
    const double v = values[i];
    if (!isfinite(v)) continue;
    if (v < lo) lo = v;
    if (hi < v) hi = v;
  }
  if (!(lo <= hi)) {
    range[0] = 0;
    range[1] = 1;
  } else {
    const double pad = hi > lo ? .06 * (hi - lo) : .5;
    range[0] = lo - pad;
    range[1] = hi + pad;
  }
}

/** @brief Sets limits in the same order for smooth and contour panels. */
static datamunge_status limits(datamunge_plot_PlotBuilder* plot, const double x[2], const double y[2]) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x[0], x[1]));
  return datamunge_plot_PlotSettings_set_y_limits(settings, y[0], y[1]);
}

/** @brief Local-mean and prediction-band coordinates of one group. */
typedef struct Band {
  double x[curve_grid];      /**< Grid coordinates. */
  double fit[curve_grid];    /**< Local-linear mean. */
  double lower[curve_grid];  /**< Lower prediction limit. */
  double upper[curve_grid];  /**< Upper prediction limit. */
  bool available;            /**< Whether the group has enough spread for a fit. */
} Band;

/** @brief Finds the kth nearest x by partitioning the two ordered distance runs. */
static double neighborhood(const double* sorted, size_t n, double x0, size_t k) {
  size_t lo = 0, hi = n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (sorted[mid] < x0) lo = mid + 1;
    else hi = mid;
  }
  const size_t left = lo, right = n - left;
  lo = k > right ? k - right : 0;
  hi = k < left ? k : left;
  while (lo <= hi) {
    const size_t a = lo + (hi - lo) / 2, b = k - a;
    const double left_last = a ? fabs(sorted[left - a] - x0) : 0;
    const double right_last = b ? fabs(sorted[left + b - 1] - x0) : 0;
    if (a && b < right && left_last > fabs(sorted[left + b] - x0)) hi = a - 1;
    else if (b && a < left && right_last > fabs(sorted[left - a - 1] - x0)) lo = a + 1;
    else return left_last > right_last ? left_last : right_last;
  }
  return 0;
}

/** @brief Fills raw tricube weights and equivalent linear weights at one abscissa. */
static void local_weights(Sample sample, double x0, size_t k, double swell, const double* sorted,
    double* linear, double* kernel) {
  double h = neighborhood(sorted, sample.count, x0, k);
  if (!(h > 0.0)) {
    const double first = fabs(sorted[0] - x0), last = fabs(sorted[sample.count - 1] - x0);
    h = first > last ? first : last;
  }
  if (!(h > 0.0)) h = 1.0;
  h *= swell;
  double s0 = 0, s1 = 0, s2 = 0;
  for (size_t i = 0; i < sample.count; ++i) {
    kernel[i] = 0;
    const double u = fabs(sample.x[i] - x0) / h;
    if (u >= 1.0) continue;
    const double t = 1.0 - u * u * u;
    const double w = t * t * t;
    const double dx = sample.x[i] - x0;
    kernel[i] = w;
    s0 += w;
    s1 += w * dx;
    s2 += w * dx * dx;
  }
  const double det = s0 * s2 - s1 * s1;
  const bool slope = det > 1e-10 * s0 * s2;
  for (size_t i = 0; i < sample.count; ++i) {
    const double w = kernel[i];
    linear[i] = slope ? w * (s2 - (sample.x[i] - x0) * s1) / det : w / s0;
  }
}

/** @brief Computes prediction limits accounting for unequal residual variance. */
static datamunge_status estimate_band(Sample sample, double span, double level, Band* out) {
  out->available = false;
  const size_t n = sample.count;
  if (n < 5) return DATAMUNGE_OK;
  double lo = sample.x[0], hi = lo;
  for (size_t i = 1; i < n; ++i) {
    if (sample.x[i] < lo) lo = sample.x[i];
    if (!(sample.x[i] < hi)) hi = sample.x[i];
  }
  if (!(hi > lo)) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double) / 4) return too_large();
  double* adjusted = datamunge_alloc(4 * n * sizeof(*adjusted));
  if (!adjusted) return no_memory();
  double* sorted = adjusted + n;
  double* linear = sorted + n;
  double* kernel = linear + n;
  memcpy(sorted, sample.x, n * sizeof(*sorted));
  qsort(sorted, n, sizeof(*sorted), datamunge_compare_ordered_f64);
  size_t k = (size_t)ceil(span * (double)n);
  if (k < 4) k = 4;
  if (k > n) k = n;
  const volatile double one = 1.0;
  const double swell = one + 1e-9;
  double trace = 0;
  for (size_t i = 0; i < n; ++i) {
    local_weights(sample, sample.x[i], k, swell, sorted, linear, kernel);
    double fit = 0, sum_sq = 0;
    for (size_t j = 0; j < n; ++j) {
      fit += linear[j] * sample.y[j];
      sum_sq += linear[j] * linear[j];
    }
    const double lii = linear[i];
    trace += lii;
    const double residual = sample.y[i] - fit;
    const double factor = 1.0 - 2.0 * lii + sum_sq;
    adjusted[i] = residual * residual / (factor < .05 ? .05 : factor);
  }
  double df = (double)n - trace, critical;
  if (df < 1.0) df = 1.0;
  const datamunge_status status = datamunge_random_student_t_quantile(.5 + .5 * level, df, &critical);
  if (status == DATAMUNGE_OK) {
    for (size_t g = 0; g < curve_grid; ++g) {
      const double x0 = lo + (hi - lo) * (double)g / (curve_grid - 1);
      local_weights(sample, x0, k, swell, sorted, linear, kernel);
      double fit = 0, sum_sq = 0, var_num = 0, var_den = 0;
      for (size_t j = 0; j < n; ++j) {
        fit += linear[j] * sample.y[j];
        sum_sq += linear[j] * linear[j];
        var_num += kernel[j] * adjusted[j];
        var_den += kernel[j];
      }
      const double variance = var_den > 0 ? var_num / var_den : 0;
      const double half = critical * sqrt(variance * (1.0 + sum_sq));
      out->x[g] = x0;
      out->fit[g] = fit;
      out->lower[g] = fit - half;
      out->upper[g] = fit + half;
    }
    out->available = true;
  }
  datamunge_free(adjusted);
  return status;
}

/** @brief Restricts a band vertex to the vertical extent of the panel. */
static double clipped(double value, const double range[2]) {
  return value < range[0] ? range[0] : value > range[1] ? range[1] : value;
}

/** @brief Draws a band's upper edge forward and lower edge backward. */
static datamunge_status draw_band(datamunge_plot_PlotBuilder* plot, const Band* band, const double y_range[2],
    datamunge_plot_RGB color) {
  double x[2 * curve_grid], y[2 * curve_grid];
  for (size_t i = 0; i < curve_grid; ++i) {
    const size_t mirror = 2 * curve_grid - 1 - i;
    x[i] = x[mirror] = band->x[i];
    y[i] = clipped(band->upper[i], y_range);
    y[mirror] = clipped(band->lower[i], y_range);
  }
  return datamunge_plot_polygon(plot, x, 2 * curve_grid, y, 2 * curve_grid, opacity(color, .18), true);
}

/** @brief Draws complete cases with original row colors and a fixed opacity multiplier. */
static datamunge_status row_points(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs, Sample sample) {
  if (sample.count > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  datamunge_plot_RGB* colors = datamunge_alloc(sample.count * sizeof(*colors));
  if (!colors) return no_memory();
  size_t next = 0;
  for (size_t i = 0; i < pairs->count; ++i)
    if (group_of(pairs, false, i) != SIZE_MAX) colors[next++] = opacity(pairs->points[i % pairs->n_points], .55);
  const datamunge_status status = datamunge_plot_points_colored(plot, sample.x, sample.count, sample.y, sample.count,
      colors, sample.count, pairs->marker_size);
  datamunge_free(colors);
  return status;
}

/** @brief Draws scatter points in group order, or as one row-colored layer. */
static datamunge_status scatter(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs,
    Groups groups, double alpha) {
  if (pairs->n_points && alpha != 1.0) return row_points(plot, pairs, group_sample(groups, 0));
  for (size_t g = 0; g < groups.count; ++g) {
    const Sample s = group_sample(groups, g);
    if (s.count) DATAMUNGE_TRY(datamunge_plot_points(plot, s.x, s.count, s.y, s.count, (datamunge_text){0},
        opacity(group_color(pairs, g), alpha), pairs->marker_size));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws contiguous runs of the mean whose coordinates stay in the panel. */
static datamunge_status draw_mean(datamunge_plot_PlotBuilder* plot, const Band* band, const double range[2],
    datamunge_plot_RGB color) {
  size_t first = 0;
  for (size_t i = 0; i <= curve_grid; ++i) {
    if (i < curve_grid && !(band->fit[i] < range[0] || band->fit[i] > range[1])) continue;
    if (i - first >= 2)
      DATAMUNGE_TRY(datamunge_plot_line(plot, band->x + first, i - first, band->fit + first, i - first,
          (datamunge_text){0}, color, 2));
    first = i + 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Builds every fit before drawing any band or scatter layer. */
static datamunge_status draw_smooth(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs,
    Groups groups, double span, double level) {
  if (groups.count > SIZE_MAX / sizeof(Band)) return too_large();
  Band* bands = datamunge_alloc(groups.count * sizeof(*bands));
  if (!bands) return no_memory();
  double x[2], y[2];
  datamunge_plot_splom_range(pairs->x, pairs->count, x);
  datamunge_plot_splom_range(pairs->y, pairs->count, y);
  datamunge_status status = DATAMUNGE_OK;
  for (size_t g = 0; g < groups.count && status == DATAMUNGE_OK; ++g)
    status = estimate_band(group_sample(groups, g), span, level, &bands[g]);
  for (size_t g = 0; g < groups.count && status == DATAMUNGE_OK; ++g)
    if (bands[g].available) status = draw_band(plot, &bands[g], y, group_color(pairs, g));
  if (status == DATAMUNGE_OK) status = scatter(plot, pairs, groups, .55);
  for (size_t g = 0; g < groups.count && status == DATAMUNGE_OK; ++g)
    if (bands[g].available) status = draw_mean(plot, &bands[g], y, group_color(pairs, g));
  datamunge_free(bands);
  DATAMUNGE_TRY(status);
  return limits(plot, x, y);
}

datamunge_status datamunge_plot_splom_smooth(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs,
    double span, double level) {
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot");
  if (!(span > 0 && span <= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::span: span must be in (0, 1]");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::prediction_level: level must be in (0, 1)");
  Groups groups;
  DATAMUNGE_TRY(gather(pairs, &groups));
  const datamunge_status status = draw_smooth(plot, pairs, groups, span, level);
  groups_free(groups);
  return status;
}

/** @brief Type-7 quantile, with the next index capped at the end of a sorted sample. */
static double quantile(const double* values, size_t n, double p) {
  const double h = ((double)n - 1.0) * p;
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : n - 1;
  return values[lo] + (h - (double)lo) * (values[hi] - values[lo]);
}

/** @brief Estimates the normal-reference bandwidth of one axis, sorting scratch in place. */
static double bandwidth(double* values, size_t n) {
  qsort(values, n, sizeof(*values), datamunge_compare_ordered_f64);
  const double iqr = quantile(values, n, .75) - quantile(values, n, .25);
  double mean = 0, sum = 0;
  for (size_t i = 0; i < n; ++i) mean += values[i];
  mean /= (double)n;
  for (size_t i = 0; i < n; ++i) {
    const double centered = values[i] - mean;
    sum += centered * centered;
  }
  const double sd = sqrt(sum / (double)(n - 1)), width = iqr / 1.34;
  const double spread = width > 0 && width < sd ? width : sd;
  return 4.0 * 1.06 * spread * pow((double)n, -.2) / 4.0;
}

/** @brief Highest-density thresholds in reverse order of enclosed mass. */
static void contour_levels(double* values, double* scratch, double levels[contour_count]) {
  const size_t size = density_grid * density_grid;
  const double mass[] = {.95,.75,.5,.25};
  datamunge_sort_ordered_f64(values, scratch, size);
  double total = 0;
  for (size_t i = size; i-- > 0;) total += values[i];
  for (size_t g = 0; g < contour_count; ++g) {
    double accumulated = 0;
    for (size_t i = size; i-- > 0;) {
      accumulated += values[i];
      levels[g] = values[i];
      if (accumulated >= mass[g] * total) break;
    }
  }
}

/** @brief Coordinates of crossings from one grid cell. */
typedef struct Crossing {
  double x; /**< Horizontal coordinate. */
  double y; /**< Vertical coordinate. */
} Crossing;

/** @brief Interpolates a crossing in data coordinates before renderer mapping. */
static Crossing cross(double level, const double* x, const double* y, const double* z, int a, int b) {
  const double t = (level - z[a]) / (z[b] - z[a]);
  return (Crossing){x[a] + t * (x[b] - x[a]),y[a] + t * (y[b] - y[a])};
}

/** @brief Four coordinate arrays for the segments produced at one contour level. */
typedef struct Segments {
  double* x0;   /**< Starting x. */
  double* y0;   /**< Starting y. */
  double* x1;   /**< Ending x. */
  double* y1;   /**< Ending y. */
  size_t count; /**< Number of written segments. */
} Segments;

/** @brief Appends a pair of edge crossings to the contour. */
static void emit(Segments* segments, Crossing a, Crossing b) {
  const size_t k = segments->count++;
  segments->x0[k] = a.x;
  segments->y0[k] = a.y;
  segments->x1[k] = b.x;
  segments->y1[k] = b.y;
}

/** @brief Resolves saddles by cell mean and emits crossings in original x-major order. */
static void contour_segments(const double* z, const double* gx, const double* gy, double level, Segments* segments) {
  const size_t n = density_grid;
  segments->count = 0;
  for (size_t i = 0; i + 1 < n; ++i) {
    for (size_t j = 0; j + 1 < n; ++j) {
      const double x[] = {gx[i],gx[i+1],gx[i+1],gx[i]}, y[] = {gy[j],gy[j],gy[j+1],gy[j+1]};
      const double values[] = {z[i*n+j],z[(i+1)*n+j],z[(i+1)*n+j+1],z[i*n+j+1]};
      unsigned mask = 0;
      for (unsigned c = 0; c < 4; ++c)
        if (values[c] >= level) mask |= 1u << c;
      if (!mask || mask == 15) continue;
      Crossing points[4];
      size_t crossings = 0;
      for (int e = 0; e < 4; ++e) {
        const int b = (e + 1) % 4;
        if ((values[e] >= level) != (values[b] >= level)) points[crossings++] = cross(level, x, y, values, e, b);
      }
      if (mask == 5 || mask == 10) {
        const bool center_high = (values[0] + values[1] + values[2] + values[3]) / 4.0 >= level;
        if (center_high == ((mask & 1u) != 0)) {
          emit(segments, points[0], points[1]);
          emit(segments, points[2], points[3]);
        } else {
          emit(segments, points[3], points[0]);
          emit(segments, points[1], points[2]);
        }
      } else if (crossings == 2) emit(segments, points[0], points[1]);
    }
  }
}

/** @brief Opaque blend with white so overlapping contour ends do not darken. */
static datamunge_plot_RGB shade(datamunge_plot_RGB c, double strength) {
  return (datamunge_plot_RGB){(int)lround(255.0 - strength * (255.0 - (double)c.r)),
      (int)lround(255.0 - strength * (255.0 - (double)c.g)),
      (int)lround(255.0 - strength * (255.0 - (double)c.b)), 1};
}

/** @brief Smooths one group's product kernel and draws its mass contours. */
static datamunge_status contour_group(datamunge_plot_PlotBuilder* plot, Sample sample, const double* gx,
    const double* gy, datamunge_plot_RGB color, bool* drawn) {
  const size_t m = density_grid, n = sample.count;
  if (n < 3) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(double) / (2*m)) return too_large();
  double* kx = datamunge_alloc(2*m*n * sizeof(*kx));
  if (!kx) return no_memory();
  memcpy(kx, sample.x, n * sizeof(*kx));
  const double hx = bandwidth(kx, n);
  memcpy(kx, sample.y, n * sizeof(*kx));
  const double hy = bandwidth(kx, n);
  if (!(hx > 0.0) || !(hy > 0.0)) {
    datamunge_free(kx);
    return DATAMUNGE_OK;
  }
  double* ky = kx + m*n;
  for (size_t k = 0; k < m; ++k) {
    for (size_t i = 0; i < n; ++i) {
      const double zx = (gx[k] - sample.x[i]) / hx, zy = (gy[k] - sample.y[i]) / hy;
      kx[k*n+i] = exp(-.5 * zx * zx);
      ky[k*n+i] = exp(-.5 * zy * zy);
    }
  }
  double z[density_grid * density_grid], flat[density_grid * density_grid];
  for (size_t a = 0; a < m; ++a) {
    for (size_t b = 0; b < m; ++b) {
      double total = 0;
      for (size_t i = 0; i < n; ++i) total += kx[a*n+i] * ky[b*n+i];
      z[a*m+b] = flat[a*m+b] = total;
    }
  }
  datamunge_free(kx);
  const size_t capacity = 2 * (m - 1) * (m - 1);
  double* coordinates = datamunge_alloc(4 * capacity * sizeof(*coordinates));
  if (!coordinates) return no_memory();
  double levels[contour_count];
  contour_levels(flat, coordinates, levels);
  Segments s = {coordinates,coordinates+capacity,coordinates+2*capacity,coordinates+3*capacity,0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t l = 0; l < contour_count && status == DATAMUNGE_OK; ++l) {
    contour_segments(z, gx, gy, levels[l], &s);
    if (!s.count) continue;
    const double strength = .45 + .55 * (double)l / (contour_count - 1);
    status = datamunge_plot_segments(plot, s.x0, s.count, s.y0, s.count, s.x1, s.count, s.y1, s.count,
        shade(color, strength), 1.3);
    *drawn = true;
  }
  datamunge_free(coordinates);
  return status;
}

/** @brief Draws all group contours on one grid, falling back to points when none can be formed. */
static datamunge_status draw_contours(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs, Groups groups) {
  double xrange[2], yrange[2], gx[density_grid], gy[density_grid];
  datamunge_plot_splom_range(pairs->x, pairs->count, xrange);
  datamunge_plot_splom_range(pairs->y, pairs->count, yrange);
  for (size_t k = 0; k < density_grid; ++k) {
    const double t = (double)k / (density_grid - 1);
    gx[k] = xrange[0] + t * (xrange[1] - xrange[0]);
    gy[k] = yrange[0] + t * (yrange[1] - yrange[0]);
  }
  bool drawn = false;
  for (size_t g = 0; g < groups.count; ++g)
    DATAMUNGE_TRY(contour_group(plot, group_sample(groups, g), gx, gy, group_color(pairs, g), &drawn));
  if (!drawn) DATAMUNGE_TRY(scatter(plot, pairs, groups, 1));
  return limits(plot, xrange, yrange);
}

datamunge_status datamunge_plot_splom_contours(datamunge_plot_PlotBuilder* plot, const datamunge_plot_SplomPairs* pairs) {
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Splom::panel: missing plot");
  Groups groups;
  DATAMUNGE_TRY(gather(pairs, &groups));
  const datamunge_status status = draw_contours(plot, pairs, groups);
  groups_free(groups);
  return status;
}
