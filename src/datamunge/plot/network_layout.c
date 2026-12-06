/** @file network_layout.c
 *  @brief Native graph layout and network plot layers.
 */
#include <datamunge/plot/network_layout.h>

#include "detail/ranked_scores.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief The coordinates of one adjacency row or node. */
typedef datamunge_plot_DiagramPoint Point;

/** @brief Reports failure to allocate graph layout or plotting scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate network coordinates");
}

/** @brief Reports a graph whose scratch size cannot be represented. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "network has too many nodes");
}

/** @brief Looks up one weight without requiring contiguous rows. */
static double weight(const datamunge_cvec_f64* rows, size_t i, size_t j) {
  return datamunge_cvec_f64_get(rows[i], j);
}

/** @brief Finds the largest absolute weight, ignoring NaNs as in the old scan. */
static double largest_weight(const datamunge_cvec_f64* rows, size_t n) {
  double maximum = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      const double value = fabs(weight(rows, i, j));
      if (maximum < value) maximum = value;
    }
  return maximum;
}

/** @brief Matches the two-word libstdc++ uniform draw using the existing raw MT19937 stream. */
static double start_coordinate(datamunge_random_MersenneTwister32* rng) {
  const double low = (double)datamunge_random_MersenneTwister32_next(rng);
  const double high = (double)datamunge_random_MersenneTwister32_next(rng);
  const double unit = (low + high * 0x1p32) / 0x1p64;
  return 2.0 * (unit < 1 ? unit : 0x1.fffffffffffffp-1) - 1.0;
}

/** @brief Computes one force update from all unordered pairs. */
static void force_update(const datamunge_cvec_f64* matrix, size_t n, Point* out, Point* displacements,
    double target, double wmax, double temperature) {
  memset(displacements, 0, n * sizeof(*displacements));
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = i + 1; j < n; ++j) {
      double dx = out[i].x - out[j].x, dy = out[i].y - out[j].y;
      double distance = hypot(dx, dy);
      if (distance < 1e-9) {
        dx = 1e-3 * ((double)i - (double)j);
        dy = 1e-3;
        distance = hypot(dx, dy);
      }
      double force = target * target / distance;
      const double a = fabs(weight(matrix, i, j)), b = fabs(weight(matrix, j, i));
      const double w = a < b ? b : a;
      if (w > 0 && wmax > 0) force -= distance * distance / target * (w / wmax);
      const double fx = dx / distance * force, fy = dy / distance * force;
      displacements[i].x += fx;
      displacements[i].y += fy;
      displacements[j].x -= fx;
      displacements[j].y -= fy;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const Point delta = displacements[i];
    const double len = hypot(delta.x, delta.y);
    if (len > 0) {
      const double step = temperature < len ? temperature : len;
      out[i].x += delta.x / len * step;
      out[i].y += delta.y / len * step;
    }
    const double x = out[i].x, y = out[i].y;
    out[i] = (Point){x < -3 ? -3 : x > 3 ? 3 : x, y < -3 ? -3 : y > 3 ? 3 : y};
  }
}

/** @brief Centers the force layout and scales its largest absolute component to one. */
static void normalize_positions(Point* out, size_t n) {
  double cx = 0, cy = 0, r = 0;
  for (size_t i = 0; i < n; ++i) {
    cx += out[i].x / (double)n;
    cy += out[i].y / (double)n;
  }
  for (size_t i = 0; i < n; ++i) {
    const double x = fabs(out[i].x - cx), y = fabs(out[i].y - cy);
    if (r < x) r = x;
    if (r < y) r = y;
  }
  for (size_t i = 0; i < n; ++i)
    out[i] = r > 0 ? (Point){(out[i].x - cx) / r, (out[i].y - cy) / r} : (Point){0, 0};
}

/** @brief Initializes and runs the force layout using one reusable displacement buffer. */
static datamunge_status force_layout(const datamunge_cvec_f64* matrix, size_t n, uint32_t seed,
    size_t iterations, Point* out) {
  if (n > SIZE_MAX / sizeof(Point)) return too_large();
  Point* displacements = iterations ? datamunge_alloc(n * sizeof(*displacements)) : NULL;
  if (iterations && !displacements) return no_memory();
  datamunge_random_MersenneTwister32 rng;
  datamunge_random_MersenneTwister32_seed(&rng, seed);
  for (size_t i = 0; i < n; ++i) {
    out[i].x = start_coordinate(&rng);
    out[i].y = start_coordinate(&rng);
  }
  const double wmax = largest_weight(matrix, n), target = sqrt(4.0 / (double)n);
  for (size_t i = 0; i < iterations; ++i) {
    const double temperature = .2 * (1.0 - (double)i / (double)iterations) + 1e-3;
    force_update(matrix, n, out, displacements, target, wmax, temperature);
  }
  normalize_positions(out, n);
  datamunge_free(displacements);
  return DATAMUNGE_OK;
}

/** @brief Finds longest-path layers in topological order, preserving the input queue order. */
static datamunge_status find_layers(const datamunge_cvec_f64* matrix, size_t n, size_t* indegree,
    size_t* layer, size_t* queue, size_t* count) {
  memset(indegree, 0, n * sizeof(*indegree));
  memset(layer, 0, n * sizeof(*layer));
  size_t queued = 0, seen = 0;
  *count = 1;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      if (i != j && weight(matrix, i, j) != 0) ++indegree[j];
  for (size_t i = 0; i < n; ++i)
    if (!indegree[i]) queue[queued++] = i;
  while (seen < queued) {
    const size_t i = queue[seen++];
    for (size_t j = 0; j < n; ++j) {
      if (i == j || weight(matrix, i, j) == 0) continue;
      if (layer[j] <= layer[i]) layer[j] = layer[i] + 1;
      if (*count <= layer[j]) *count = layer[j] + 1;
      if (!--indegree[j]) queue[queued++] = j;
    }
  }
  return seen == n ? DATAMUNGE_OK :
      datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_layout: layered layout needs an acyclic graph");
}

/** @brief Gives nodes centered ranks within one layer. */
static void place_layer(const size_t* nodes, size_t count, double* rank) {
  for (size_t k = 0; k < count; ++k) rank[nodes[k]] = (double)k - .5 * (double)(count - 1);
}

/** @brief Sorts a layer by barycentric neighbor positions, preserving its previous order for ties. */
static void sweep_layer(const datamunge_cvec_f64* matrix, size_t n, size_t* nodes, size_t count,
    size_t* permutation, RankedScore* keys, bool down, double* rank) {
  for (size_t k = 0; k < count; ++k) {
    const size_t v = nodes[k];
    double sum = 0, linked = 0;
    for (size_t u = 0; u < n; ++u) {
      if (u != v && (down ? weight(matrix, u, v) : weight(matrix, v, u)) != 0) {
        sum += rank[u];
        linked += 1;
      }
    }
    keys[k] = (RankedScore){linked > 0 ? sum / linked : rank[v], k};
  }
  qsort(keys, count, sizeof(*keys), datamunge_rank_lowest_first);
  for (size_t k = 0; k < count; ++k) permutation[k] = nodes[keys[k].index];
  memcpy(nodes, permutation, count * sizeof(*nodes));
  place_layer(nodes, count, rank);
}

/** @brief Places nodes by their topological layers and six alternating neighbor sweeps. */
static datamunge_status layered_layout(const datamunge_cvec_f64* matrix, size_t n, Point* out) {
  if (n > (SIZE_MAX / sizeof(size_t) - 1) / 5 || n > SIZE_MAX / sizeof(RankedScore) || n > SIZE_MAX / sizeof(double))
    return too_large();
  size_t* scratch = datamunge_alloc((5 * n + 1) * sizeof(*scratch));
  RankedScore* keys = datamunge_alloc(n * sizeof(*keys));
  double* rank = datamunge_alloc(n * sizeof(*rank));
  datamunge_status status;
  if (scratch && keys && rank) {
    size_t* counts = scratch;
    size_t* layers = scratch + n;
    size_t* permutation = scratch + 2 * n;
    size_t* ordered = scratch + 3 * n;
    size_t* offsets = scratch + 4 * n;
    size_t n_layers;
    status = find_layers(matrix, n, counts, layers, permutation, &n_layers);
    if (status == DATAMUNGE_OK) {
      for (size_t i = 0; i < n; ++i) ++counts[layers[i]];
      offsets[0] = 0;
      for (size_t l = 0; l < n_layers; ++l) {
        offsets[l + 1] = offsets[l] + counts[l];
        counts[l] = 0;
      }
      for (size_t i = 0; i < n; ++i) ordered[offsets[layers[i]] + counts[layers[i]]++] = i;
      for (size_t l = 0; l < n_layers; ++l) place_layer(ordered + offsets[l], counts[l], rank);
      for (int sweep = 0; sweep < 6; ++sweep) {
        const bool down = sweep % 2 == 0;
        for (size_t i = 1; i < n_layers; ++i) {
          const size_t l = down ? i : n_layers - 1 - i;
          sweep_layer(matrix, n, ordered + offsets[l], counts[l], permutation, keys, down, rank);
        }
      }
      for (size_t i = 0; i < n; ++i) out[i] = (Point){(double)layers[i], -rank[i]};
    }
  } else status = no_memory();
  datamunge_free(rank);
  datamunge_free(keys);
  datamunge_free(scratch);
  return status;
}

datamunge_status datamunge_plot_network_layout(const datamunge_cvec_f64* adjacency, size_t n,
    datamunge_plot_NetworkLayout layout, uint32_t seed, size_t iterations, datamunge_plot_DiagramPoint* out) {
  if (!n) return DATAMUNGE_OK;
  if (!adjacency || !out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_layout: missing matrix or output");
  for (size_t i = 0; i < n; ++i)
    if (adjacency[i].size != n || !adjacency[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_layout: adjacency must be square");
  if (layout == DATAMUNGE_PLOT_NETWORK_LAYERED) return layered_layout(adjacency, n, out);
  if (layout == DATAMUNGE_PLOT_NETWORK_CIRCULAR) {
    for (size_t i = 0; i < n; ++i) {
      const double t = 0x1.921fb54442d18p+2 * (double)i / (double)n;
      const double y = sin(t);
      out[i] = (Point){cos(t), fabs(y) < 1e-12 ? 0 : y};
    }
    return DATAMUNGE_OK;
  }
  return force_layout(adjacency, n, seed, iterations, out);
}

/** @brief Draws an undirected segment or directed arrow at the original edge width. */
static datamunge_status network_edge(datamunge_plot_PlotBuilder* plot, Point a, Point b, double w,
    double wmax, double span, const datamunge_plot_NetworkOptions* options) {
  const datamunge_plot_RGB color = !options->signed_colors ? (datamunge_plot_RGB){100, 116, 139, .8} :
      w > 0 ? (datamunge_plot_RGB){37, 99, 235, .75} : (datamunge_plot_RGB){220, 38, 38, .75};
  const double width = .6 + (options->max_edge_width - .6) * fabs(w) / (wmax > 0 ? wmax : 1.0);
  if (!options->directed) return datamunge_plot_segments(plot, &a.x, 1, &a.y, 1, &b.x, 1, &b.y, 1, color, width);
  const double r = .04 * span, dx = b.x - a.x, dy = b.y - a.y, d = hypot(dx, dy);
  if (d <= 2 * r) return DATAMUNGE_OK;
  const double x = a.x + dx / d * r, y = a.y + dy / d * r;
  const double ux = dx * (1 - 2 * r / d), uy = dy * (1 - 2 * r / d);
  const double head = .08 * span / hypot(ux, uy);
  return datamunge_plot_arrows(plot, &x, 1, &y, 1, &ux, 1, &uy, 1, head < 1 ? head : 1, color, width);
}

/** @brief Draws the markers and labels after all edges. */
static datamunge_status network_nodes(datamunge_plot_PlotBuilder* plot, const Point* pos, size_t n,
    double span, const datamunge_plot_NetworkOptions* options) {
  if (n > SIZE_MAX / sizeof(double) / 2 || n > SIZE_MAX / sizeof(datamunge_plot_RGB)) return too_large();
  double* coords = datamunge_alloc(2 * n * sizeof(*coords));
  datamunge_plot_RGB* defaults = options->n_colors ? NULL : datamunge_alloc(n * sizeof(*defaults));
  datamunge_status status;
  if (!coords || (!options->n_colors && !defaults)) status = no_memory();
  else {
    for (size_t i = 0; i < n; ++i) {
      coords[i] = pos[i].x;
      coords[n + i] = pos[i].y;
      if (defaults) defaults[i] = (datamunge_plot_RGB){241, 245, 249, 1};
    }
    status = datamunge_plot_points_colored(plot, coords, n, coords + n, n,
        defaults ? defaults : options->node_colors, n, 9);
  }
  datamunge_free(defaults);
  datamunge_free(coords);
  if (status != DATAMUNGE_OK) return status;
  for (size_t i = 0; i < n; ++i) {
    char numeric[32];
    if (!options->n_labels) datamunge_text_snprintf(numeric, sizeof(numeric), "%zu", i + 1);
    const datamunge_text name = options->n_labels ? options->labels[i] : datamunge_text_of(numeric);
    DATAMUNGE_TRY(datamunge_plot_text(plot, pos[i].x, pos[i].y + .08 * span, name, (datamunge_plot_RGB){17, 24, 39, 1}, 12, .5));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws a network from the already computed positions. */
static datamunge_status draw_network(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* matrix, size_t n,
    const Point* pos, const datamunge_plot_NetworkOptions* options) {
  const double wmax = largest_weight(matrix, n);
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, (datamunge_text){0}));
  settings->hide_axes = true;
  settings->show_grid = false;
  if (!n) return datamunge_plot_points_colored(plot, NULL, 0, NULL, 0, NULL, 0, 9);
  double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;
  for (size_t i = 0; i < n; ++i) {
    if (pos[i].x < x0) x0 = pos[i].x;
    if (x1 < pos[i].x) x1 = pos[i].x;
    if (pos[i].y < y0) y0 = pos[i].y;
    if (y1 < pos[i].y) y1 = pos[i].y;
  }
  double span = x1 - x0;
  if (span < y1 - y0) span = y1 - y0;
  if (span < 1) span = 1;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = options->directed ? 0 : i + 1; j < n; ++j) {
      const double forward = weight(matrix, i, j);
      const double w = forward != 0 || options->directed ? forward : weight(matrix, j, i);
      if (i != j && w != 0) DATAMUNGE_TRY(network_edge(plot, pos[i], pos[j], w, wmax, span, options));
    }
  }
  DATAMUNGE_TRY(network_nodes(plot, pos, n, span, options));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, x0 - .15 * span, x1 + .15 * span));
  return datamunge_plot_PlotSettings_set_y_limits(settings, y0 - .12 * span, y1 + .18 * span);
}

datamunge_status datamunge_plot_network_plot(datamunge_plot_PlotBuilder* plot, const datamunge_cvec_f64* matrix, size_t n,
    const datamunge_plot_NetworkOptions* options) {
  const datamunge_plot_NetworkOptions defaults = {NULL, 0, DATAMUNGE_PLOT_NETWORK_FORCE, false, 5, true, NULL, 0, 1};
  if (!options) options = &defaults;
  if (!plot) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_plot: missing plot");
  if (n > SIZE_MAX / sizeof(Point)) return too_large();
  Point* pos = n ? datamunge_alloc(n * sizeof(*pos)) : NULL;
  if (n && !pos) return no_memory();
  datamunge_status status = datamunge_plot_network_layout(matrix, n, options->layout, options->seed, 300, pos);
  if (status == DATAMUNGE_OK) {
    if (options->n_labels && (options->n_labels != n || !options->labels))
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_plot: one label per node");
    else if (options->n_colors && (options->n_colors != n || !options->node_colors))
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network_plot: one colour per node");
    else status = draw_network(plot, matrix, n, pos, options);
  }
  datamunge_free(pos);
  return status;
}
