/** @file dendrogram.c
 *  @brief Native average linkage, binary merge trees and dendrogram layers.
 */
#include <datamunge/plot/dendrogram.h>

#include "detail/graph_palette.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/chart_layers.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief Active cluster occupying one row of the linkage work matrix. */
typedef struct Cluster {
  size_t id;   /**< Current tree id. */
  size_t size; /**< Leaf count, or zero after merging into another row. */
} Cluster;

/** @brief Reports a merge tree or work matrix that exceeds addressable memory. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dendrogram: too many leaves");
}

/** @brief Reports failed allocation of dendrogram scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate dendrogram scratch");
}

/** @brief The smaller of two tree ids. */
static size_t min_id(size_t a, size_t b) { return a < b ? a : b; }

datamunge_status datamunge_plot_average_linkage(const datamunge_cvec_f64* distances, size_t count,
    datamunge_plot_DendrogramMerge* out) {
  if (!count) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof(double) / count || count > SIZE_MAX / sizeof(Cluster)) return too_large();
  if (!distances || (count > 1 && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "average_linkage: missing matrix or output");
  for (size_t i = 0; i < count; ++i)
    if (distances[i].size != count || !distances[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "average_linkage: distance matrix must be square");
  if (count < 2) return DATAMUNGE_OK;
  double* d = datamunge_alloc(count * count * sizeof(*d));
  Cluster* clusters = datamunge_alloc(count * sizeof(*clusters));
  if (!d || !clusters) {
    datamunge_free(clusters);
    datamunge_free(d);
    return no_memory();
  }
  for (size_t i = 0; i < count; ++i) {
    clusters[i] = (Cluster){i, 1};
    for (size_t j = 0; j < count; ++j) d[i * count + j] = datamunge_cvec_f64_get(distances[i], j);
  }
  for (size_t step = 0; step + 1 < count; ++step) {
    double best = INFINITY;
    size_t bi = 0, bj = 0;
    for (size_t i = 0; i < count; ++i) {
      if (!clusters[i].size) continue;
      for (size_t j = i + 1; j < count; ++j) {
        if (!clusters[j].size) continue;
        const double candidate = d[i * count + j];
        if (candidate < best - 1e-15 ||
            (fabs(candidate - best) <= 1e-15 && min_id(clusters[i].id, clusters[j].id) <
              min_id(clusters[bi].id, clusters[bj].id))) {
          best = candidate;
          bi = i;
          bj = j;
        }
      }
    }
    const size_t left = clusters[bi].id, right = clusters[bj].id;
    out[step] = (datamunge_plot_DendrogramMerge){min_id(left, right), left < right ? right : left, best};
    const size_t size_i = clusters[bi].size, size_j = clusters[bj].size;
    for (size_t k = 0; k < count; ++k) {
      if (!clusters[k].size || k == bi || k == bj) continue;
      const double value = (d[bi * count + k] * (double)size_i + d[bj * count + k] * (double)size_j) /
          (double)(size_i + size_j);
      d[bi * count + k] = d[k * count + bi] = value;
    }
    clusters[bi] = (Cluster){count + step, size_i + size_j};
    clusters[bj].size = 0;
  }
  datamunge_free(clusters);
  datamunge_free(d);
  return DATAMUNGE_OK;
}

/** @brief Allocates and fills a scratch array while validating the merge tree. */
static datamunge_status tree_scratch(const datamunge_plot_DendrogramMerge* merges, size_t count, size_t** out) {
  if (count && !merges) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: missing merges");
  if (count > (SIZE_MAX / sizeof(size_t) - 1) / 2) return too_large();
  size_t* used = datamunge_calloc(2 * count + 1, sizeof(*used));
  if (!used) return no_memory();
  const size_t leaves = count + 1;
  for (size_t k = 0; k < count; ++k) {
    const size_t a = merges[k].left, b = merges[k].right;
    if (a >= leaves + k || b >= leaves + k || a == b || used[a] || used[b]) {
      datamunge_free(used);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: merges do not form a binary tree in merge order");
    }
    used[a] = used[b] = 1;
  }
  *out = used;
  return DATAMUNGE_OK;
}

/** @brief Writes a left-first traversal of a validated merge tree. */
static void leaf_order(const datamunge_plot_DendrogramMerge* merges, size_t count, size_t* stack, size_t* out) {
  size_t pending = 1, written = 0;
  stack[0] = 2 * count;
  while (pending) {
    const size_t v = stack[--pending];
    if (v <= count) out[written++] = v;
    else {
      const datamunge_plot_DendrogramMerge m = merges[v - count - 1];
      stack[pending++] = m.right;
      stack[pending++] = m.left;
    }
  }
}

datamunge_status datamunge_plot_dendrogram_order(const datamunge_plot_DendrogramMerge* merges, size_t count,
    size_t* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram_order: missing output");
  size_t* scratch;
  DATAMUNGE_TRY(tree_scratch(merges, count, &scratch));
  leaf_order(merges, count, scratch, out);
  datamunge_free(scratch);
  return DATAMUNGE_OK;
}

/** @brief Finds the cluster representative and shortens the traced parent chain. */
static size_t root_of(size_t* parent, size_t v) {
  while (parent[v] != v) {
    parent[v] = parent[parent[v]];
    v = parent[v];
  }
  return v;
}

/** @brief Labels a validated tree cut, assigning numbers by the first leaf in each cluster. */
static datamunge_status cut_tree(const datamunge_plot_DendrogramMerge* merges, size_t count,
    double height, size_t* parent, size_t* out) {
  size_t* numbers = datamunge_calloc(2 * count + 1, sizeof(*numbers));
  if (!numbers) return no_memory();
  for (size_t i = 0; i <= 2 * count; ++i) parent[i] = i;
  for (size_t k = 0; k < count; ++k) {
    if (merges[k].height <= height) {
      const size_t a = root_of(parent, merges[k].left), b = root_of(parent, merges[k].right);
      parent[a] = parent[b] = count + 1 + k;
    }
  }
  size_t next = 0;
  for (size_t i = 0; i <= count; ++i) {
    const size_t root = root_of(parent, i);
    if (!numbers[root]) numbers[root] = ++next;
    out[i] = numbers[root] - 1;
  }
  datamunge_free(numbers);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_cut_dendrogram(const datamunge_plot_DendrogramMerge* merges, size_t count,
    double height, size_t* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cut_dendrogram: missing output");
  size_t* scratch;
  DATAMUNGE_TRY(tree_scratch(merges, count, &scratch));
  const datamunge_status status = cut_tree(merges, count, height, scratch, out);
  datamunge_free(scratch);
  return status;
}

/** @brief Coordinates and cluster of one leaf or internal node, in tree-id order. */
typedef struct TreeNode {
  double x;     /**< Position along the leaf axis. */
  double y;     /**< Height of the merge, zero at leaves. */
  size_t group; /**< Cluster id, or the leaf count above the cut. */
} TreeNode;

/** @brief Initializes coordinates and cluster colors from left-to-right leaf order and merge order. */
static void tree_nodes(TreeNode* nodes, const datamunge_plot_DendrogramMerge* merges, size_t count,
    const size_t* order, const size_t* clusters, double height) {
  const size_t leaves = count + 1;
  for (size_t r = 0; r < leaves; ++r) {
    const size_t i = order[r];
    nodes[i] = (TreeNode){(double)r, 0, clusters ? clusters[i] : leaves};
  }
  for (size_t k = 0; k < count; ++k) {
    const datamunge_plot_DendrogramMerge m = merges[k];
    const TreeNode a = nodes[m.left], b = nodes[m.right];
    const size_t group = a.group == b.group && m.height <= height ? a.group : leaves;
    nodes[leaves + k] = (TreeNode){.5 * (a.x + b.x), m.height, group};
  }
}

/** @brief Assigns the two stems and the bar of one merge to their drawing groups. */
static void segment_groups(TreeNode a, TreeNode b, TreeNode join, size_t above_cut, size_t groups[3]) {
  groups[0] = join.group == above_cut ? a.group : join.group;
  groups[1] = join.group == above_cut ? b.group : join.group;
  groups[2] = join.group;
}

/** @brief Draws one segment layer per group, in increasing cluster order. */
static datamunge_status draw_segments(datamunge_plot_PlotBuilder* plot, const datamunge_plot_DendrogramMerge* merges,
    size_t count, const TreeNode* nodes, const datamunge_plot_DendrogramOptions* options) {
  if (count > SIZE_MAX / sizeof(double) / 12) return too_large();
  const size_t leaves = count + 1, segments = 3 * count;
  size_t* ends = datamunge_calloc(leaves + 1, sizeof(*ends));
  double* coordinates = datamunge_alloc(4 * segments * sizeof(*coordinates));
  if (!ends || !coordinates) {
    datamunge_free(coordinates);
    datamunge_free(ends);
    return no_memory();
  }
  for (size_t k = 0; k < count; ++k) {
    size_t g[3];
    segment_groups(nodes[merges[k].left], nodes[merges[k].right], nodes[leaves + k], leaves, g);
    for (size_t j = 0; j < 3; ++j) ++ends[g[j]];
  }
  size_t offset = 0;
  for (size_t i = 0; i <= leaves; ++i) {
    const size_t length = ends[i];
    ends[i] = offset;
    offset += length;
  }
  double* x0 = coordinates;
  double* y0 = x0 + segments;
  double* x1 = y0 + segments;
  double* y1 = x1 + segments;
  for (size_t k = 0; k < count; ++k) {
    const TreeNode a = nodes[merges[k].left], b = nodes[merges[k].right], join = nodes[leaves + k];
    const double p0[] = {a.x, b.x, a.x}, h0[] = {a.y, b.y, join.y};
    const double p1[] = {a.x, b.x, b.x};
    size_t g[3];
    segment_groups(a, b, join, leaves, g);
    for (size_t j = 0; j < 3; ++j) {
      const size_t at = ends[g[j]]++;
      x0[at] = options->horizontal ? h0[j] : p0[j];
      y0[at] = options->horizontal ? p0[j] : h0[j];
      x1[at] = options->horizontal ? join.y : p1[j];
      y1[at] = options->horizontal ? p1[j] : join.y;
    }
  }
  const datamunge_plot_RGB* colors = options->n_colors ? options->palette : datamunge_plot_graph_palette;
  const size_t n_colors = options->n_colors ? options->n_colors : sizeof(datamunge_plot_graph_palette) / sizeof(*datamunge_plot_graph_palette);
  datamunge_status status = DATAMUNGE_OK;
  size_t start = 0;
  for (size_t i = 0; i <= leaves && status == DATAMUNGE_OK; ++i) {
    const size_t length = ends[i] - start;
    const datamunge_plot_RGB color = i == leaves ? options->color : colors[i % n_colors];
    if (length) status = datamunge_plot_segments(plot, x0 + start, length, y0 + start, length,
        x1 + start, length, y1 + start, length, color, 1.5);
    start = ends[i];
  }
  datamunge_free(coordinates);
  datamunge_free(ends);
  return status;
}

/** @brief Adds custom or numeric leaf labels and explicit integer tick coordinates. */
static datamunge_status leaf_ticks(datamunge_plot_PlotBuilder* plot, const size_t* order, size_t leaves,
    const datamunge_plot_DendrogramOptions* options) {
  enum { LABEL_SIZE = 3 * sizeof(size_t) + 1 /**< Bytes reserved for a decimal leaf id. */ };
  if (leaves > SIZE_MAX / LABEL_SIZE || leaves > SIZE_MAX / sizeof(datamunge_text) ||
      leaves > SIZE_MAX / sizeof(double)) return too_large();
  datamunge_text* labels = datamunge_alloc(leaves * sizeof(*labels));
  double* ticks = datamunge_alloc(leaves * sizeof(*ticks));
  char* numbers = options->n_labels ? NULL : datamunge_alloc(leaves * LABEL_SIZE);
  datamunge_status status;
  if (!labels || !ticks || (!options->n_labels && !numbers)) status = no_memory();
  else {
    for (size_t i = 0; i < leaves; ++i) {
      ticks[i] = (double)i;
      if (options->n_labels) labels[i] = options->labels[order[i]];
      else {
        char* text = numbers + i * LABEL_SIZE;
        const int length = snprintf(text, LABEL_SIZE, "%zu", order[i] + 1);
        labels[i] = (datamunge_text){text, (size_t)length};
      }
    }
    status = options->horizontal ? datamunge_plot_y_ticks(plot, ticks, leaves, labels, leaves) :
        datamunge_plot_x_ticks(plot, ticks, leaves, labels, leaves);
  }
  datamunge_free(numbers);
  datamunge_free(ticks);
  datamunge_free(labels);
  return status;
}

/** @brief Sets axis titles and limits and draws an optional horizontal or vertical cut line. */
static datamunge_status axes(datamunge_plot_PlotBuilder* plot, size_t leaves, double height,
    const datamunge_plot_DendrogramOptions* options) {
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  const double top = (height > 0 ? height : 1.0) * 1.05;
  const double last = (double)leaves - .4;
  const datamunge_plot_RGB red = {220, 38, 38, 1};
  if (options->horizontal) {
    DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("height")));
    DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("")));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, -.6, last));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, 0, top));
    if (!isnan(options->cut_height)) return datamunge_plot_abline_v(plot, options->cut_height, red, 1.2);
  } else {
    DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("height")));
    DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("")));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.6, last));
    DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, top));
    if (!isnan(options->cut_height)) return datamunge_plot_abline(plot, options->cut_height, 0, red, 1.2);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_dendrogram(datamunge_plot_PlotBuilder* plot, const datamunge_plot_DendrogramMerge* merges,
    size_t count, const datamunge_plot_DendrogramOptions* options) {
  const datamunge_plot_DendrogramOptions defaults = {NULL, 0, NAN, false, NULL, 0, {55, 65, 81, 1}};
  if (!options) options = &defaults;
  if (!count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: need at least two leaves");
  if (count > (SIZE_MAX / sizeof(TreeNode) - 1) / 2) return too_large();
  const size_t leaves = count + 1;
  if (options->n_labels && (options->n_labels != leaves || !options->labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: one label per leaf");
  if (!plot || (options->n_colors && !options->palette))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: missing plot or palette");

  size_t* scratch;
  DATAMUNGE_TRY(tree_scratch(merges, count, &scratch));
  const bool cut = !isnan(options->cut_height);
  size_t* order = datamunge_alloc(leaves * sizeof(*order));
  size_t* clusters = cut ? datamunge_alloc(leaves * sizeof(*clusters)) : NULL;
  TreeNode* nodes = datamunge_alloc((2 * count + 1) * sizeof(*nodes));
  datamunge_status status = DATAMUNGE_OK;
  if (!order || !nodes || (cut && !clusters)) status = no_memory();
  if (status == DATAMUNGE_OK) {
    leaf_order(merges, count, scratch, order);
    if (cut) status = cut_tree(merges, count, options->cut_height, scratch, clusters);
  }
  if (status == DATAMUNGE_OK) {
    tree_nodes(nodes, merges, count, order, clusters, options->cut_height);
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(""));
  }
  if (status == DATAMUNGE_OK) {
    datamunge_plot_settings(plot)->show_grid = false;
    status = draw_segments(plot, merges, count, nodes, options);
  }
  if (status == DATAMUNGE_OK) status = leaf_ticks(plot, order, leaves, options);
  if (status == DATAMUNGE_OK) status = axes(plot, leaves, nodes[2 * count].y, options);
  datamunge_free(nodes);
  datamunge_free(clusters);
  datamunge_free(order);
  datamunge_free(scratch);
  return status;
}
