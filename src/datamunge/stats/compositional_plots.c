/** @file compositional_plots.c
 *  @brief Native compositional plot geometry and plot builder adapters.
 */
#include <datamunge/stats/compositional_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>
#include <datamunge/random/distributions.h>
#include <datamunge/stats/compositional.h>
#include <datamunge/stats/glm_plots.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Default single-group color for plots in the simplex or clr plane. */
static const datamunge_plot_RGB blue = DATAMUNGE_STATS_PLOT_BLUE;
/** @brief Stroke and interval color for the balance tree. */
static const datamunge_plot_RGB grey = DATAMUNGE_STATS_PLOT_GREY;
/** @brief Origin line color in the clr plane. */
static const datamunge_plot_RGB light = DATAMUNGE_STATS_PLOT_LIGHT;
/** @brief Text and arrow stroke color for the supplementary layers. */
static const datamunge_plot_RGB ink = DATAMUNGE_STATS_PLOT_INK;

/** @brief Reports a failed plot workspace allocation.
 *  @return DATAMUNGE_NO_MEMORY.
 */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "compositional plots: out of memory");
}

/** @brief Checks a matrix-shaped allocation against its addressable span.
 *  @param rows Matrix height.
 *  @param columns Matrix width.
 *  @return Whether the double allocation is addressable.
 */
static bool fits(size_t rows, size_t columns) {
  return !rows || columns <= (size_t)PTRDIFF_MAX / sizeof(double) / rows;
}

/** @brief Reports a plot workspace that cannot fit in addressable storage.
 *  @return DATAMUNGE_LENGTH_ERROR.
 */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "compositional plots: workspace exceeds storage capacity");
}

/** @brief Checks positivity before applying log-ratio transformations.
 *  @param x Borrowed composition data.
 *  @param who Caller name for the diagnostic.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_LENGTH_ERROR.
 */
static datamunge_status require_positive(datamunge_cmat_f64 x, const char* who) {
  if (x.rows && x.cols && !x.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing compositions", who);
  if (!fits(x.rows, x.cols)) return too_large();
  for (size_t i = 0; i < x.rows; ++i)
    for (size_t j = 0; j < x.cols; ++j) {
      const double value = datamunge_cmat_f64_get(x, i, j);
      if (!(value > 0) || !isfinite(value))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: compositions must be finite and strictly positive", who);
    }
  return DATAMUNGE_OK;
}

/** @brief A named group and its contiguous run of input row indices. */
typedef struct Group {
  datamunge_text name; /**< Borrowed, possibly empty group label. */
  size_t first;       /**< Offset into the shared row array. */
  size_t count;       /**< Number of observations in the group. */
} Group;

/** @brief Packed row groups with bytewise-sorted names. */
typedef struct Grouping {
  Group* groups; /**< Ordered group descriptors. */
  size_t* rows;  /**< Original row IDs packed by group. */
  size_t count;  /**< Number of groups, including the single unlabelled group. */
} Grouping;

/** @brief Frees partial or complete group allocations.
 *  @param grouping Owned row and group arrays.
 */
static void free_groups(Grouping* grouping) {
  datamunge_free(grouping->rows);
  datamunge_free(grouping->groups);
}

/** @brief Builds stable row lists, with one unlabelled group when no labels are supplied.
 *  @param labels Borrowed group names.
 *  @param count Number of names, or zero for all rows in one group.
 *  @param n Number of input rows.
 *  @param who Caller name for the diagnostic.
 *  @param grouping Receives owning arrays, including partial allocation on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
static datamunge_status group_rows(const datamunge_text* labels, size_t count, size_t n, const char* who,
    Grouping* grouping) {
  if (count && (count != n || !labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one group per row", who);
  if (count > (size_t)PTRDIFF_MAX / sizeof(Group) || n > (size_t)PTRDIFF_MAX / sizeof(size_t)) return too_large();
  grouping->groups = datamunge_alloc((count ? count : 1) * sizeof(Group));
  grouping->rows = datamunge_alloc(n * sizeof(size_t));
  if (!grouping->groups || !grouping->rows) return no_memory();
  if (!count) {
    grouping->count = 1;
    grouping->groups[0] = (Group){datamunge_text_of(""), 0, n};
    for (size_t i = 0; i < n; ++i) grouping->rows[i] = i;
    return DATAMUNGE_OK;
  }

  size_t* representatives = datamunge_alloc(n * sizeof(size_t));
  if (!representatives) return no_memory();
  const datamunge_status status = datamunge_stats_detail_sorted_levels(labels, n, representatives, &grouping->count);
  if (status == DATAMUNGE_OK) {
    size_t next = 0;
    for (size_t g = 0; g < grouping->count; ++g) {
      const datamunge_text name = labels[representatives[g]];
      const size_t first = next;
      for (size_t row = 0; row < n; ++row) {
        const datamunge_text text = labels[row];
        if (name.size == text.size && (!name.size || memcmp(name.data, text.data, name.size) == 0))
          grouping->rows[next++] = row;
      }
      grouping->groups[g] = (Group){name, first, next - first};
    }
  }
  datamunge_free(representatives);
  return status;
}

/** @brief Replaces the color's opacity for a supplementary plot layer.
 *  @param color Base color.
 *  @param alpha Opacity between zero and one.
 *  @return Color with the supplied opacity.
 */
static datamunge_plot_RGB opacity(datamunge_plot_RGB color, double alpha) {
  color.alpha = alpha;
  return color;
}

/** @brief Inverts one ilr point and projects the result into the ternary plane.
 *  @param basis Three-part Helmert basis.
 *  @param z1 First ilr coordinate.
 *  @param z2 Second ilr coordinate.
 *  @param xy Receives two projected coordinates.
 *  @return DATAMUNGE_OK or an inverse-transform error.
 */
static datamunge_status ternary_point(datamunge_cmat_f64 basis, double z1, double z2, double xy[2]) {
  const double coordinates[] = {z1, z2};
  double closed[3];
  DATAMUNGE_TRY(datamunge_stats_ilr_inverse(datamunge_cmat_f64_of(coordinates, 1, 2), basis, closed));
  return datamunge_stats_ternary_xy(closed[0], closed[1], closed[2], xy);
}

/** @brief Adds both transformed bivariate regions, prediction first and confidence second.
 *  @param plot Destination plot builder.
 *  @param basis Three-part Helmert basis.
 *  @param z Packed pairs of transformed coordinates.
 *  @param count Number of rows in the group, at least four.
 *  @param m1 First coordinate of the center.
 *  @param m2 Second coordinate of the center.
 *  @param level Region coverage.
 *  @param color Group color.
 *  @return DATAMUNGE_OK or a calculation or plot error.
 */
static datamunge_status ternary_regions(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 basis, const double* z,
    size_t count, double m1, double m2, double level, datamunge_plot_RGB color) {
  const double n = (double)count;
  double s11 = 0, s12 = 0, s22 = 0;
  for (size_t r = 0; r < count; ++r) {
    const double a = z[2 * r] - m1, b = z[2 * r + 1] - m2;
    s11 += a * a / (n - 1);
    s12 += a * b / (n - 1);
    s22 += b * b / (n - 1);
  }
  double f;
  DATAMUNGE_TRY(datamunge_random_f_quantile(level, 2.0, n - 2, &f));
  const double radius[] = {
      sqrt(2 * (n - 1) * (n + 1) / (n * (n - 2)) * f),
      sqrt(2 * (n - 1) / (n * (n - 2)) * f)};
  for (size_t region = 0; region < 2; ++region) {
    enum { steps = 120 };
    double ex[steps + 1], ey[steps + 1], zxy[2 * (steps + 1)], closed[3 * (steps + 1)];
    double tx[steps + 1], ty[steps + 1];
    datamunge_stats_detail_ellipse_points(m1, m2, s11, s12, s22, radius[region], steps, ex, ey);
    for (size_t j = 0; j <= steps; ++j) {
      zxy[2 * j] = ex[j];
      zxy[2 * j + 1] = ey[j];
    }
    DATAMUNGE_TRY(datamunge_stats_ilr_inverse(datamunge_cmat_f64_of(zxy, steps + 1, 2), basis, closed));
    for (size_t j = 0; j <= steps; ++j) {
      double xy[2];
      DATAMUNGE_TRY(datamunge_stats_ternary_xy(closed[3 * j], closed[3 * j + 1], closed[3 * j + 2], xy));
      tx[j] = xy[0];
      ty[j] = xy[1];
    }
    DATAMUNGE_TRY(datamunge_plot_line(plot, tx, steps + 1, ty, steps + 1, datamunge_text_of(""),
        opacity(color, region == 0 ? .45 : 1), region == 0 ? 1 : 2));
  }
  return DATAMUNGE_OK;
}

/** @brief Adds all layers of a ternary group with caller-provided scratch space.
 *  @param plot Destination plot builder.
 *  @param x Borrowed compositions.
 *  @param basis Three-part Helmert basis.
 *  @param group Group descriptor.
 *  @param rows Original row indices of the group.
 *  @param level Region coverage.
 *  @param color Group color.
 *  @param work Space for seven doubles per group row.
 *  @return DATAMUNGE_OK or a calculation or plot error.
 */
static datamunge_status ternary_group(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    datamunge_cmat_f64 basis, Group group, const size_t* rows, double level, datamunge_plot_RGB color, double* work) {
  const size_t n = group.count;
  double* sub = work;
  double* px = sub + n * 3;
  double* py = px + n;
  double* z = py + n;
  for (size_t r = 0; r < n; ++r) {
    double* values = sub + 3 * r;
    for (size_t j = 0; j < 3; ++j) values[j] = datamunge_cmat_f64_get(x, rows[r], j);
    double xy[2];
    DATAMUNGE_TRY(datamunge_stats_ternary_xy(values[0], values[1], values[2], xy));
    px[r] = xy[0];
    py[r] = xy[1];
  }
  DATAMUNGE_TRY(datamunge_plot_points(plot, px, n, py, n, group.name, opacity(color, .55), 4));
  DATAMUNGE_TRY(datamunge_stats_ilr(datamunge_cmat_f64_of(sub, n, 3), basis, z));
  double m1 = 0, m2 = 0;
  for (size_t r = 0; r < n; ++r) {
    m1 += z[2 * r] / (double)n;
    m2 += z[2 * r + 1] / (double)n;
  }
  if (n >= 4) DATAMUNGE_TRY(ternary_regions(plot, basis, z, n, m1, m2, level, color));
  double centre[2];
  DATAMUNGE_TRY(ternary_point(basis, m1, m2, centre));
  return datamunge_plot_points(plot, centre, 1, centre + 1, 1, datamunge_text_of(""), color, 9);
}

/** @brief Builds the native ternary scene for validated groups.
 *  @param plot Destination plot builder.
 *  @param x Borrowed compositions.
 *  @param parts Three corner labels.
 *  @param grouping Group order and membership.
 *  @param level Region coverage.
 *  @param work Shared workspace for seven doubles per input row.
 *  @return DATAMUNGE_OK or a calculation or plot error.
 */
static datamunge_status ternary_scene(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    const datamunge_text parts[3], const Grouping* grouping, double level, double* work) {
  DATAMUNGE_TRY(datamunge_stats_ternary_frame(plot, parts));
  double basis_values[6];
  DATAMUNGE_TRY(datamunge_stats_ilr_basis(3, DATAMUNGE_STATS_ILR_HELMERT, basis_values));
  const datamunge_cmat_f64 basis = datamunge_cmat_f64_of(basis_values, 3, 2);
  for (size_t g = 0; g < grouping->count; ++g) {
    const Group group = grouping->groups[g];
    DATAMUNGE_TRY(ternary_group(plot, x, basis, group, grouping->rows + group.first, level,
        grouping->count == 1 ? blue : datamunge_plot_class_color(g), work));
  }
  char coverage[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[256];
  datamunge_plot_format_value(100 * level, 3, coverage, sizeof coverage);
  datamunge_text_snprintf(subtitle, sizeof subtitle,
      "large markers: centres; heavy lines: %s%% region for the centre; light: %s%% prediction region", coverage, coverage);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Ternary diagram")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
}

datamunge_status datamunge_stats_plot_ternary(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    const datamunge_text parts[3], const datamunge_text* groups, size_t group_count, double level) {
  if (x.cols != 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ternary: x must have three columns");
  if (!(level > 0 && level < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_ternary: level must be in (0, 1)");
  DATAMUNGE_TRY(require_positive(x, "plot_ternary"));
  if (!plot || !plot->vt || !parts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ternary_frame: missing plot or labels");
  if (!fits(x.rows, 7)) return too_large();
  Grouping grouping = {0};
  datamunge_status status = group_rows(groups, group_count, x.rows, "plot_ternary", &grouping);
  if (status == DATAMUNGE_OK) {
    double* work = datamunge_alloc(x.rows * 7 * sizeof(double));
    status = work ? ternary_scene(plot, x, parts, &grouping, level, work) : no_memory();
    datamunge_free(work);
  }
  free_groups(&grouping);
  return status;
}

/** @brief Draws scores, arrows and labels from a fitted clr eigensystem.
 *  @param plot Destination plot builder.
 *  @param z Centered clr observations.
 *  @param parts One label per part.
 *  @param grouping Group order and membership.
 *  @param lambda Eigenvalues in descending order.
 *  @param vectors Row-major eigenvector matrix.
 *  @param point_work Scratch space for four values per observation.
 *  @param ray_work Zero-filled scratch space for five values per part.
 *  @return DATAMUNGE_OK or a calculation or plot error.
 */
static datamunge_status biplot_scene(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 z,
    const datamunge_text* parts, const Grouping* grouping, const double* lambda, const double* vectors,
    double* point_work, double* ray_work) {
  const size_t n = z.rows, d = z.cols;
  double total = 0;
  for (size_t j = 0; j < d; ++j) total += lambda[j] < 0 ? 0 : lambda[j];
  if (!(lambda[1] > 1e-14 * (total < 1.0 ? 1.0 : total)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clr_biplot: the compositions vary in fewer than two directions");
  const double l1 = sqrt(lambda[0]), l2 = sqrt(lambda[1]);
  double* score_x = point_work;
  double* score_y = score_x + n;
  double* px = score_y + n;
  double* py = px + n;
  double score_max = 0;
  for (size_t i = 0; i < n; ++i) {
    double a = 0, b = 0;
    for (size_t j = 0; j < d; ++j) {
      const double v = datamunge_cmat_f64_get(z, i, j);
      a += v * vectors[j * d];
      b += v * vectors[j * d + 1];
    }
    score_x[i] = a / l1;
    score_y[i] = b / l2;
    const double size = hypot(score_x[i], score_y[i]);
    if (size > score_max) score_max = size;
  }
  double* zero = ray_work;
  double* dx = zero + d;
  double* dy = dx + d;
  double* lx = dy + d;
  double* ly = lx + d;
  double ray_max = 0;
  for (size_t j = 0; j < d; ++j) {
    dx[j] = vectors[j * d] * l1;
    dy[j] = vectors[j * d + 1] * l2;
    const double size = hypot(dx[j], dy[j]);
    if (size > ray_max) ray_max = size;
  }
  const double stretch = ray_max > 0 ? 0.9 * score_max / ray_max : 1.0;
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, light, 1));
  DATAMUNGE_TRY(datamunge_plot_abline_v(plot, 0, light, 1));
  for (size_t g = 0; g < grouping->count; ++g) {
    const Group group = grouping->groups[g];
    for (size_t j = 0; j < group.count; ++j) {
      const size_t row = grouping->rows[group.first + j];
      px[j] = score_x[row];
      py[j] = score_y[row];
    }
    const datamunge_plot_RGB color = grouping->count == 1 ? blue : datamunge_plot_class_color(g);
    DATAMUNGE_TRY(datamunge_plot_points(plot, px, group.count, py, group.count, group.name, opacity(color, .6), 4.5));
    DATAMUNGE_TRY(datamunge_plot_marker(plot, datamunge_plot_class_marker(g)));
  }
  double extent = score_max;
  for (size_t j = 0; j < d; ++j) {
    dx[j] = stretch * dx[j];
    dy[j] = stretch * dy[j];
    lx[j] = 1.1 * dx[j];
    ly[j] = 1.1 * dy[j];
    const double radius = 1.2 * hypot(dx[j], dy[j]);
    if (radius > extent) extent = radius;
  }
  DATAMUNGE_TRY(datamunge_plot_arrows(plot, zero, d, zero, d, dx, d, dy, d, .08, ink, 1.6));
  DATAMUNGE_TRY(datamunge_stats_detail_spread_labels(lx, d, ly, d, .22 * extent, .07 * extent));
  for (size_t j = 0; j < d; ++j) DATAMUNGE_TRY(datamunge_plot_text(plot, lx[j], ly[j], parts[j], ink, 12, .5));

  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -1.1 * extent, 1.1 * extent));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -1.1 * extent, 1.1 * extent));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_aspect(settings, 1));
  datamunge_plot_PlotSettings_set_size(settings, 640, 600);
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 85], axis[64];
  datamunge_plot_format_value(stretch, 3, value, sizeof value);
  datamunge_text_snprintf(subtitle, sizeof subtitle,
      "covariance biplot; rays × %s; links between ray tips ≈ SD of log-ratios", value);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("clr biplot")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  datamunge_text_snprintf(axis, sizeof axis, "clr PC1 (%.1f%%)", 100 * lambda[0] / total);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(axis)));
  datamunge_text_snprintf(axis, sizeof axis, "clr PC2 (%.1f%%)", 100 * lambda[1] / total);
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(axis));
}

/** @brief Centers the clr columns and accumulates the upper covariance triangle.
 *  @param x Borrowed compositions.
 *  @param z Receives centered clr coordinates.
 *  @param cov Zero-filled destination covariance matrix.
 *  @return DATAMUNGE_OK or an error computing clr coordinates.
 */
static datamunge_status biplot_covariance(datamunge_cmat_f64 x, double* z, double* cov) {
  const size_t n = x.rows, d = x.cols;
  DATAMUNGE_TRY(datamunge_stats_clr(x, z));
  for (size_t j = 0; j < d; ++j) {
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += z[i * d + j] / (double)n;
    for (size_t i = 0; i < n; ++i) z[i * d + j] -= mean;
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < d; ++j)
      for (size_t k = j; k < d; ++k)
        cov[j * d + k] += z[i * d + j] * z[i * d + k] / (double)(n - 1);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_plot_clr_biplot(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    const datamunge_text* parts, size_t part_count, const datamunge_text* groups, size_t group_count) {
  const size_t n = x.rows, d = x.cols;
  if (d < 3 || n < 3)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clr_biplot: need at least three parts and three rows");
  if (part_count != d || !parts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clr_biplot: one name per part");
  DATAMUNGE_TRY(require_positive(x, "plot_clr_biplot"));
  if (!plot || !plot->vt) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clr_biplot: missing plot");
  if (!fits(d, d) || !fits(n, 4) || !fits(d, 5)) return too_large();
  Grouping grouping = {0};
  datamunge_status status = group_rows(groups, group_count, n, "plot_clr_biplot", &grouping);
  if (status == DATAMUNGE_OK) {
    double* z = datamunge_alloc(n * d * sizeof(double));
    double* cov = datamunge_calloc(d * d, sizeof(double));
    double* vectors = datamunge_alloc(d * d * sizeof(double));
    double* lambda = datamunge_alloc(d * sizeof(double));
    double* point_work = datamunge_alloc(n * 4 * sizeof(double));
    double* ray_work = datamunge_calloc(d * 5, sizeof(double));
    if (!z || !cov || !vectors || !lambda || !point_work || !ray_work) {
      status = no_memory();
    } else {
      status = biplot_covariance(x, z, cov);
      if (status == DATAMUNGE_OK)
        status = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(cov, d, d), lambda,
            datamunge_mat_f64_of(vectors, d, d));
      if (status == DATAMUNGE_OK)
        status = biplot_scene(plot, datamunge_cmat_f64_of(z, n, d), parts, &grouping, lambda, vectors, point_work, ray_work);
    }
    datamunge_free(ray_work);
    datamunge_free(point_work);
    datamunge_free(lambda);
    datamunge_free(vectors);
    datamunge_free(cov);
    datamunge_free(z);
  }
  free_groups(&grouping);
  return status;
}

/** @brief One balance, with its child links, coordinates and sample summary. */
typedef struct BalanceNode {
  size_t support;       /**< Number of participating parts. */
  ptrdiff_t child[2];   /**< Denominator and numerator. Negative values encode leaves. */
  double child_x[2];    /**< Horizontal positions of the child links. */
  double child_top[2];  /**< Vertical starts of the child links. */
  double centre;        /**< Horizontal midpoint. */
  double height;        /**< Height of the node's horizontal balance axis. */
  double top;           /**< Top of the bar above the node. */
  double variance;      /**< Sample variance of the balance. */
  double quartiles[3];  /**< First quartile, median and third quartile. */
  bool visited;         /**< Whether post-order traversal has entered this node. */
} BalanceNode;

/** @brief An iterative traversal entry with a cursor over its two children. */
typedef struct Frame {
  size_t node;  /**< Balance index. */
  size_t side;  /**< Next child to enter, or two after both. */
} Frame;

/** @brief Reports a sign partition that is not a rooted sequential binary tree.
 *  @return DATAMUNGE_INVALID_ARGUMENT.
 */
static datamunge_status not_a_tree(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: not a sequential binary partition");
}

/** @brief Finds the subtree supported on one side of a balance.
 *  @param partition Borrowed signs.
 *  @param nodes Balance descriptors with support counts.
 *  @param k Parent balance.
 *  @param sign Side of the parent, either -1 or 1.
 *  @param out Receives a balance index or -1 minus the leaf index.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT if the side lacks a child.
 */
static datamunge_status balance_child(datamunge_cmat_f64 partition, const BalanceNode* nodes,
    size_t k, double sign, ptrdiff_t* out) {
  size_t count = 0, last = 0;
  for (size_t i = 0; i < partition.rows; ++i)
    if (datamunge_cmat_f64_get(partition, i, k) == sign) {
      last = i;
      ++count;
    }
  if (count == 1) {
    *out = -1 - (ptrdiff_t)last;
    return DATAMUNGE_OK;
  }
  for (size_t node = 0; node < partition.cols; ++node) {
    if (nodes[node].support != count) continue;
    size_t i = 0;
    for (; i < partition.rows; ++i)
      if ((datamunge_cmat_f64_get(partition, i, node) != 0) != (datamunge_cmat_f64_get(partition, i, k) == sign))
        break;
    if (i == partition.rows) {
      *out = (ptrdiff_t)node;
      return DATAMUNGE_OK;
    }
  }
  return not_a_tree();
}

/** @brief Lays out the tree in post-order, placing negative children before positive children.
 *  @param partition Validated partition signs.
 *  @param nodes Node variances and destination geometry.
 *  @param stack Scratch array with one entry per balance.
 *  @param gap Vertical gap above each pair of children.
 *  @param leaf_x Destination positions by original part index.
 *  @param ymax Receives the root bar top.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for malformed topology.
 */
static datamunge_status balance_layout(datamunge_cmat_f64 partition, BalanceNode* nodes, Frame* stack,
    double gap, double* leaf_x, double* ymax) {
  const size_t d = partition.rows, m = partition.cols;
  size_t root = m;
  for (size_t k = 0; k < m; ++k) {
    for (size_t j = 0; j < d; ++j) nodes[k].support += datamunge_cmat_f64_get(partition, j, k) != 0;
    if (nodes[k].support == d && root == m) root = k;
  }
  if (root == m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: no balance uses every part");
  for (size_t k = 0; k < m; ++k) {
    DATAMUNGE_TRY(balance_child(partition, nodes, k, -1, &nodes[k].child[0]));
    DATAMUNGE_TRY(balance_child(partition, nodes, k, 1, &nodes[k].child[1]));
  }

  size_t depth = 1, next_leaf = 0, visited = 0;
  stack[0] = (Frame){root, 0};
  nodes[root].visited = true;
  while (depth) {
    Frame* frame = &stack[depth - 1];
    BalanceNode* current = &nodes[frame->node];
    if (frame->side < 2) {
      const size_t side = frame->side++;
      const ptrdiff_t child = current->child[side];
      if (child < 0) {
        const double x = (double)next_leaf++;
        leaf_x[-1 - child] = x;
        current->child_x[side] = x;
      } else {
        if (nodes[child].visited) return not_a_tree();
        nodes[child].visited = true;
        stack[depth++] = (Frame){(size_t)child, 0};
      }
    } else {
      current->centre = .5 * (current->child_x[0] + current->child_x[1]);
      const double lt = current->child_top[0], rt = current->child_top[1];
      current->height = (lt < rt ? rt : lt) + gap;
      current->top = current->height + current->variance;
      ++visited;
      --depth;
      if (depth) {
        const Frame parent = stack[depth - 1];
        nodes[parent.node].child_x[parent.side - 1] = current->centre;
        nodes[parent.node].child_top[parent.side - 1] = current->top;
      }
    }
  }
  if (visited != m || next_leaf != d) return not_a_tree();
  *ymax = nodes[root].top;
  return DATAMUNGE_OK;
}

/** @brief Sort callback for finite balance coordinates.
 *  @param a First coordinate address.
 *  @param b Second coordinate address.
 *  @return Negative, zero or positive as a compares to b.
 */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Interpolates a type-7 quantile of a sorted nonempty series.
 *  @param sorted Values in ascending order.
 *  @param n Positive array length.
 *  @param probability Requested quantile.
 *  @return Linearly interpolated sample quantile.
 */
static double quantile(const double* sorted, size_t n, double probability) {
  const double h = (double)(n - 1) * probability;
  const size_t lo = (size_t)floor(h), hi = lo + 1 < n ? lo + 1 : n - 1;
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

/** @brief Computes per-balance variances and quartiles, and the common vertical gap.
 *  @param b Borrowed balance scores.
 *  @param nodes Receives the summary of each column.
 *  @param samples Scratch array of one column.
 *  @return Gap as a fixed share of total variance.
 */
static double balance_summaries(datamunge_cmat_f64 b, BalanceNode* nodes, double* samples) {
  double gap = 0;
  for (size_t k = 0; k < b.cols; ++k) {
    double mean = 0, variance = 0;
    for (size_t i = 0; i < b.rows; ++i) {
      samples[i] = datamunge_cmat_f64_get(b, i, k);
      mean += samples[i] / (double)b.rows;
    }
    for (size_t i = 0; i < b.rows; ++i) {
      const double delta = samples[i] - mean;
      variance += delta * delta / (double)(b.rows - 1);
    }
    gap += .06 * variance;
    nodes[k].variance = variance;
    qsort(samples, b.rows, sizeof(double), ascending);
    nodes[k].quartiles[0] = quantile(samples, b.rows, .25);
    nodes[k].quartiles[1] = quantile(samples, b.rows, .5);
    nodes[k].quartiles[2] = quantile(samples, b.rows, .75);
  }
  return gap;
}

/** @brief Adds one two-endpoint line as a distinct segment layer.
 *  @param plot Destination plot builder.
 *  @param x0 Starting x coordinate.
 *  @param y0 Starting y coordinate.
 *  @param x1 Ending x coordinate.
 *  @param y1 Ending y coordinate.
 *  @param color Stroke color.
 *  @param width Stroke width in pixels.
 *  @return DATAMUNGE_OK or a plot error.
 */
static datamunge_status segment(datamunge_plot_PlotBuilder* plot, double x0, double y0, double x1, double y1,
    datamunge_plot_RGB color, double width) {
  return datamunge_plot_segments(plot, &x0, 1, &y0, 1, &x1, 1, &y1, 1, color, width);
}

/** @brief Adds a balance node's connectors, axis, quartiles, median mark and variance bar.
 *  @param plot Destination plot builder.
 *  @param node Fitted node geometry and quartiles.
 *  @param scale Shared horizontal scale.
 *  @param tick Half the vertical size of the median mark.
 *  @return DATAMUNGE_OK or a plot error.
 */
static datamunge_status balance_layers(datamunge_plot_PlotBuilder* plot, const BalanceNode* node,
    double scale, double tick) {
  const double x = node->centre, y = node->height, lx = node->child_x[0], rx = node->child_x[1];
  DATAMUNGE_TRY(segment(plot, lx, node->child_top[0], lx, y, grey, 1.2));
  DATAMUNGE_TRY(segment(plot, rx, node->child_top[1], rx, y, grey, 1.2));
  DATAMUNGE_TRY(segment(plot, lx, y, rx, y, grey, 1.2));
  DATAMUNGE_TRY(segment(plot, x + scale * node->quartiles[0], y, x + scale * node->quartiles[2], y,
      opacity(grey, .45), 9));
  const double median = x + scale * node->quartiles[1];
  DATAMUNGE_TRY(segment(plot, median, y - tick, median, y + tick, ink, 2));
  return segment(plot, x, y, x, node->top, blue, 5);
}

/** @brief Completes the balance scene from tree geometry and scores.
 *  @param plot Destination plot builder.
 *  @param b Borrowed balance scores.
 *  @param nodes Fitted tree geometry.
 *  @param grouping Group order and membership.
 *  @param parts Original part names.
 *  @param leaf_x Positions by part index.
 *  @param ymax Height of the root bar.
 *  @param means Scratch space for each group and balance.
 *  @param px Scratch scatter x values for each balance.
 *  @param py Scratch scatter y values for each balance.
 *  @return DATAMUNGE_OK or a plot error.
 */
static datamunge_status balance_scene(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 b,
    const BalanceNode* nodes, const Grouping* grouping, const datamunge_text* parts, const double* leaf_x,
    double ymax, double* means, double* px, double* py) {
  const size_t m = b.cols, d = m + 1;
  double half = 1e300, reach = 0, total = 0;
  for (size_t k = 0; k < m; ++k) {
    const BalanceNode* node = &nodes[k];
    const double width = .5 * (node->child_x[1] - node->child_x[0]);
    if (width < half) half = width;
    if (fabs(node->quartiles[0]) > reach) reach = fabs(node->quartiles[0]);
    if (fabs(node->quartiles[2]) > reach) reach = fabs(node->quartiles[2]);
    for (size_t g = 0; g < grouping->count; ++g) {
      const Group group = grouping->groups[g];
      double mean = 0;
      for (size_t i = 0; i < group.count; ++i)
        mean += datamunge_cmat_f64_get(b, grouping->rows[group.first + i], k) / (double)group.count;
      means[g * m + k] = mean;
      if (fabs(mean) > reach) reach = fabs(mean);
    }
    total += node->variance;
  }

  const double scale = reach > 0 ? .9 * half / reach : 1.0;
  const double tick = .025 * ymax;
  for (size_t k = 0; k < m; ++k) DATAMUNGE_TRY(balance_layers(plot, &nodes[k], scale, tick));
  for (size_t g = 0; g < grouping->count; ++g) {
    for (size_t k = 0; k < m; ++k) {
      px[k] = nodes[k].centre + scale * means[g * m + k];
      py[k] = nodes[k].height;
    }
    const datamunge_plot_RGB color = grouping->count == 1 ? ink : datamunge_plot_class_color(g);
    DATAMUNGE_TRY(datamunge_plot_points(plot, px, m, py, m, grouping->groups[g].name, color, 7));
    DATAMUNGE_TRY(datamunge_plot_marker(plot, datamunge_plot_class_marker(g)));
  }

  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, leaf_x, d, parts, d));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.6, (double)d - .4));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.12 * ymax));
  datamunge_plot_PlotSettings_set_size(settings, 720, 480);
  char subtitle[512];
  datamunge_text_snprintf(subtitle, sizeof subtitle,
      "bars: balance variance (total %.3f); grey: quartiles; tick: median; dots: means", total);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Balance dendrogram")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Variance (bar length)"));
}

/** @brief Fits the balance coordinates and builds the tree and its plot.
 *  @param plot Destination plot builder.
 *  @param x Borrowed compositions.
 *  @param partition Borrowed partition.
 *  @param parts Original part names.
 *  @param grouping Group order and membership.
 *  @return DATAMUNGE_OK or a storage, calculation or plot error.
 */
static datamunge_status balance_plot(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    datamunge_cmat_f64 partition, const datamunge_text* parts, const Grouping* grouping) {
  const size_t n = x.rows, d = x.cols, m = d - 1;
  if (!fits(d, m) || !fits(grouping->count, m) || !fits(m, 2) ||
      m > (size_t)PTRDIFF_MAX / sizeof(BalanceNode) || m > (size_t)PTRDIFF_MAX / sizeof(Frame))
    return too_large();
  double* basis = datamunge_alloc(d * m * sizeof(double));
  double* scores = datamunge_alloc(n * m * sizeof(double));
  double* means = datamunge_alloc(grouping->count * m * sizeof(double));
  double* px = datamunge_alloc(2 * m * sizeof(double));
  double* leaf_x = datamunge_alloc(d * sizeof(double));
  double* scratch = datamunge_alloc(n * sizeof(double));
  BalanceNode* nodes = datamunge_calloc(m, sizeof(BalanceNode));
  Frame* stack = datamunge_alloc(m * sizeof(Frame));
  datamunge_status status;
  if (!basis || !scores || !means || !px || !leaf_x || !scratch || !nodes || !stack) {
    status = no_memory();
  } else {
    status = datamunge_stats_balance_basis(partition, basis);
    if (status == DATAMUNGE_OK)
      status = datamunge_stats_ilr(x, datamunge_cmat_f64_of(basis, d, m), scores);
    if (status == DATAMUNGE_OK) {
      const datamunge_cmat_f64 b = datamunge_cmat_f64_of(scores, n, m);
      const double gap = balance_summaries(b, nodes, scratch);
      double ymax = 0;
      status = balance_layout(partition, nodes, stack, gap, leaf_x, &ymax);
      if (status == DATAMUNGE_OK)
        status = balance_scene(plot, b, nodes, grouping, parts, leaf_x, ymax, means, px, px + m);
    }
  }
  datamunge_free(stack);
  datamunge_free(nodes);
  datamunge_free(scratch);
  datamunge_free(leaf_x);
  datamunge_free(px);
  datamunge_free(means);
  datamunge_free(scores);
  datamunge_free(basis);
  return status;
}

datamunge_status datamunge_stats_plot_balance_dendrogram(datamunge_plot_PlotBuilder* plot, datamunge_cmat_f64 x,
    datamunge_cmat_f64 partition, const datamunge_text* parts, size_t part_count,
    const datamunge_text* groups, size_t group_count) {
  const size_t d = x.cols;
  if (d < 2 || partition.rows != d || partition.cols != d - 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: partition must be D x (D - 1)");
  if (part_count != d || !parts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: one name per part");
  if (x.rows < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: need at least two rows");
  DATAMUNGE_TRY(require_positive(x, "plot_balance_dendrogram"));
  if (!plot || !plot->vt || !partition.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_balance_dendrogram: missing plot or partition");
  Grouping grouping = {0};
  datamunge_status status = group_rows(groups, group_count, x.rows, "plot_balance_dendrogram", &grouping);
  if (status == DATAMUNGE_OK) status = balance_plot(plot, x, partition, parts, &grouping);
  free_groups(&grouping);
  return status;
}
