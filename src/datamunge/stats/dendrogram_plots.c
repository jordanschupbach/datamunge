/** @file dendrogram_plots.c
 *  @brief Native binary-tree traversal, diagnostic metrics and dendrogram figures.
 */
#include <datamunge/stats/dendrogram_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include "detail/density_kernels.h"

#include <string.h>

/** @brief Spelling of a native agglomerative merge record in this implementation. */
typedef datamunge_stats_AgglomerativeClustering_Merge Merge;
/** @brief Spelling of a borrowed native merge history. */
typedef datamunge_stats_MergeHistory Tree;

/** @brief Default branch colour. */
static const datamunge_plot_RGB branch = {51, 65, 85, 1};

/** @brief Reports a workspace allocation failure. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "dendrogram: out of memory");
}

/** @brief Validates dimensions, relative child IDs, and the one-parent invariant. */
static datamunge_status check_history(Tree tree) {
  const size_t n = tree.leaves;
  if (n < 2 || tree.count != n - 1 || !tree.merges)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: need leaves - 1 merges and at least 2 leaves");
  if (tree.count > SIZE_MAX - n) return no_memory();
  unsigned char* seen = datamunge_calloc(n + tree.count, sizeof(*seen));
  if (!seen) return no_memory();
  for (size_t t = 0; t < tree.count; ++t) {
    const size_t a = tree.merges[t].cluster_a, b = tree.merges[t].cluster_b;
    if (a >= n + t || b >= n + t || a == b || seen[a] || seen[b]) {
      datamunge_free(seen);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: invalid child id");
    }
    seen[a] = seen[b] = 1;
  }
  datamunge_free(seen);
  return DATAMUNGE_OK;
}

/** @brief Traverses an already-validated tree in input child order. */
static datamunge_status walk(Tree tree, datamunge_vec_sz out) {
  const size_t n = tree.leaves;
  if (out.size < n || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram_order: missing output buffer");
  size_t* stack = datamunge_calloc(n, sizeof(*stack));
  if (!stack) return no_memory();
  size_t used = 1, cursor = 0;
  stack[0] = n + tree.count - 1;
  while (used) {
    const size_t id = stack[--used];
    if (id < n) {
      *datamunge_vec_sz_at(out, cursor++) = id;
    } else {
      const Merge m = tree.merges[id - n];
      stack[used++] = m.cluster_b;
      stack[used++] = m.cluster_a;
    }
  }
  datamunge_free(stack);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_dendrogram_order(datamunge_stats_MergeHistory tree, datamunge_vec_sz out) {
  DATAMUNGE_TRY(check_history(tree));
  return walk(tree, out);
}

/** @brief Validates and owns the traversal order of a borrowed tree. */
static datamunge_status make_order(Tree tree, size_t** out) {
  DATAMUNGE_TRY(check_history(tree));
  size_t* order = datamunge_calloc(tree.leaves, sizeof(*order));
  if (!order) return no_memory();
  const datamunge_status status = walk(tree, datamunge_vec_sz_of(order, tree.leaves));
  if (status != DATAMUNGE_OK) datamunge_free(order);
  else *out = order;
  return status;
}

/** @brief Gets the largest nonnegative height, treating NaN as an absent height. */
static double top_height(Tree tree) {
  double top = 0;
  for (size_t t = 0; t < tree.count; ++t)
    if (top < tree.merges[t].distance) top = tree.merges[t].distance;
  return top;
}

/** @brief One colour's contiguous span in the segment-coordinate arrays. */
typedef struct SegmentGroup {
  datamunge_plot_RGB color; /**< Branch colour for this series. */
  size_t begin;            /**< Offset of the first segment. */
  size_t count;            /**< Number of segments in this group. */
} SegmentGroup;

/** @brief Compares all colour channels, as used by the C++ grouping rule. */
static bool equal_color(datamunge_plot_RGB a, datamunge_plot_RGB b) {
  return a.r == b.r && a.g == b.g && a.b == b.b && a.alpha == b.alpha;
}

/** @brief Appends the segments for a tree with a known traversal order. */
static datamunge_status add_tree(datamunge_plot_PlotBuilder* plot, Tree tree, const size_t* order,
    datamunge_stats_DendrogramStyle style, const datamunge_plot_RGB* colors) {
  const size_t n = tree.leaves, m = tree.count, nodes = n + m;
  const bool vertical = style.side == DATAMUNGE_STATS_DENDROGRAM_LEFT || style.side == DATAMUNGE_STATS_DENDROGRAM_RIGHT;
  const bool positive = style.side == DATAMUNGE_STATS_DENDROGRAM_TOP || style.side == DATAMUNGE_STATS_DENDROGRAM_RIGHT;
  const double top = top_height(tree);
  const double extent = (positive ? 1.0 : -1.0) * style.depth;
  const double scale = top > 0 ? top : 1;
  double* coordinates = datamunge_calloc(nodes, 2 * sizeof(*coordinates));
  double* segments = datamunge_calloc(m, 12 * sizeof(*segments));
  size_t* ids = datamunge_calloc(m, sizeof(*ids));
  SegmentGroup* groups = datamunge_calloc(m, sizeof(*groups));
  datamunge_status status = DATAMUNGE_OK;
  if (!coordinates || !segments || !ids || !groups) {
    status = no_memory();
    goto done;
  }
  double* along = coordinates;
  double* across = coordinates + nodes;
  for (size_t i = 0; i < n; ++i) along[order[i]] = vertical ? (double)(n - 1 - i) : (double)i;
  for (size_t i = 0; i < n; ++i) across[i] = style.base + extent * 0.0 / scale;
  size_t group_count = 0;
  for (size_t t = 0; t < m; ++t) {
    const Merge g = tree.merges[t];
    along[n + t] = 0.5 * (along[g.cluster_a] + along[g.cluster_b]);
    across[n + t] = style.base + extent * g.distance / scale;
    const datamunge_plot_RGB color = colors ? colors[t] : style.color;
    size_t i = 0;
    while (i < group_count && !equal_color(groups[i].color, color)) ++i;
    if (i == group_count) groups[group_count++].color = color;
    ids[t] = i;
    groups[i].count += 3;
  }
  for (size_t i = 0, cursor = 0; i < group_count; ++i) {
    groups[i].begin = cursor;
    cursor += groups[i].count;
    groups[i].count = 0;
  }

  const size_t count = m * 3;
  double* a0 = segments, *b0 = a0 + count, *a1 = b0 + count, *b1 = a1 + count;
  for (size_t t = 0; t < m; ++t) {
    SegmentGroup* out = &groups[ids[t]];
    const size_t i = out->begin + out->count;
    out->count += 3;
    const size_t a = tree.merges[t].cluster_a, b = tree.merges[t].cluster_b;
    const double h = across[n + t];
    a0[i] = a1[i] = a0[i + 2] = along[a];
    a0[i + 1] = a1[i + 1] = a1[i + 2] = along[b];
    b0[i] = across[a];
    b0[i + 1] = across[b];
    b1[i] = b1[i + 1] = b0[i + 2] = b1[i + 2] = h;
  }
  for (size_t g = 0; g < group_count; ++g) {
    const size_t begin = groups[g].begin, len = groups[g].count;
    status = datamunge_plot_segments(plot, (vertical ? b0 : a0) + begin, len, (vertical ? a0 : b0) + begin, len,
        (vertical ? b1 : a1) + begin, len, (vertical ? a1 : b1) + begin, len, groups[g].color, style.width);
    if (status != DATAMUNGE_OK) break;
  }
done:
  datamunge_free(groups);
  datamunge_free(ids);
  datamunge_free(segments);
  datamunge_free(coordinates);
  return status;
}

datamunge_status datamunge_stats_add_dendrogram(datamunge_plot_PlotBuilder* plot, datamunge_stats_MergeHistory tree,
    datamunge_stats_DendrogramStyle style, const datamunge_plot_RGB* colors, size_t color_count) {
  if (!(style.depth > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_dendrogram: depth must be positive");
  size_t* order = NULL;
  DATAMUNGE_TRY(make_order(tree, &order));
  datamunge_status status;
  if (color_count && (!colors || color_count != tree.count))
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_dendrogram: one colour per merge");
  else if (!plot)
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_dendrogram: missing plot builder");
  else
    status = add_tree(plot, tree, order, style, color_count ? colors : NULL);
  datamunge_free(order);
  return status;
}

/** @brief Applies the native agglomerative cut and renumbers it in leaf order. */
static datamunge_status cut_order(Tree tree, const size_t* order, size_t k, datamunge_vec_sz out) {
  if (!k || k > tree.leaves)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cut_tree: k must be between 1 and the number of leaves");
  if (!out.data || out.size < tree.leaves)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cut_tree: missing output buffer");
  size_t* labels = datamunge_calloc(k, sizeof(*labels));
  if (!labels) return no_memory();
  datamunge_status status = datamunge_stats_AgglomerativeClustering_cut(tree.merges, tree.count, tree.leaves, k, out);
  if (status == DATAMUNGE_OK) {
    size_t next = 0;
    for (size_t i = 0; i < tree.leaves; ++i) {
      size_t* value = datamunge_vec_sz_at(out, order[i]);
      const size_t old = *value;
      if (!labels[old]) labels[old] = ++next;
      *value = labels[old] - 1;
    }
  }
  datamunge_free(labels);
  return status;
}

datamunge_status datamunge_stats_cut_tree(datamunge_stats_MergeHistory tree, size_t k, datamunge_vec_sz out) {
  size_t* order = NULL;
  DATAMUNGE_TRY(make_order(tree, &order));
  const datamunge_status status = cut_order(tree, order, k, out);
  datamunge_free(order);
  return status;
}

/** @brief Sets numeric ticks in the top-to-bottom leaf order with their optional names. */
static datamunge_status leaf_ticks(datamunge_plot_PlotBuilder* plot, const size_t* order, size_t n,
    const datamunge_text* names) {
  double* positions = datamunge_calloc(n, sizeof(*positions));
  datamunge_text* text = datamunge_calloc(n, sizeof(*text));
  if (!positions || !text) {
    datamunge_free(text);
    datamunge_free(positions);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    positions[i] = (double)(n - 1 - i);
    text[i] = names ? names[order[i]] : datamunge_text_of("");
  }
  const datamunge_status status = datamunge_plot_y_ticks(plot, positions, n, text, n);
  datamunge_free(text);
  datamunge_free(positions);
  return status;
}

/** @brief Sets the four plot text fields. */
static datamunge_status titles(datamunge_plot_PlotBuilder* plot, const char* title, const char* subtitle,
    const char* x_label, const char* y_label) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x_label)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y_label));
}

datamunge_status datamunge_stats_plot_dendrogram_cut(datamunge_plot_PlotBuilder* plot, datamunge_stats_MergeHistory tree, size_t k,
    const datamunge_text* labels, size_t label_count, const double* cophenetic) {
  if (k < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dendrogram_cut: k must be at least 2");
  size_t* order = NULL;
  DATAMUNGE_TRY(make_order(tree, &order));
  const size_t n = tree.leaves;
  size_t* cluster = datamunge_calloc(n, sizeof(*cluster));
  size_t* size = NULL;
  size_t* any_leaf = NULL;
  datamunge_plot_RGB* colors = NULL;
  datamunge_text_buffer subtitle = {0};
  datamunge_status status = cluster ? cut_order(tree, order, k, datamunge_vec_sz_of(cluster, n)) : no_memory();
  if (status != DATAMUNGE_OK) goto done;
  if (label_count && (label_count != n || !labels)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dendrogram_cut: one label per leaf");
    goto done;
  }
  if (!plot) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_dendrogram_cut: missing plot builder");
    goto done;
  }
  any_leaf = datamunge_calloc(n + tree.count, sizeof(*any_leaf));
  size = datamunge_calloc(k, sizeof(*size));
  colors = datamunge_calloc(tree.count, sizeof(*colors));
  if (!any_leaf || !size || !colors) {
    status = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    any_leaf[i] = i;
    ++size[cluster[i]];
  }
  const size_t kept = n - k;
  for (size_t t = 0; t < tree.count; ++t) {
    const size_t leaf = any_leaf[tree.merges[t].cluster_a];
    any_leaf[n + t] = leaf;
    colors[t] = t < kept ? datamunge_plot_class_color(cluster[leaf]) : (datamunge_plot_RGB){148, 163, 184, 1};
  }
  const double height = 0.5 * ((kept ? tree.merges[kept - 1].distance : 0) + tree.merges[kept].distance);
  const double top = top_height(tree), reach = top > 0 ? top : 1;
  const datamunge_stats_DendrogramStyle style = {DATAMUNGE_STATS_DENDROGRAM_RIGHT, 0, reach, branch, 1.2};
  status = add_tree(plot, tree, order, style, colors);
  if (status != DATAMUNGE_OK) goto done;
  const double lx[] = {height, height}, ly[] = {-0.5, (double)n - 0.5};
  status = datamunge_plot_line(plot, lx, 2, ly, 2, datamunge_text_of(""), (datamunge_plot_RGB){100, 116, 139, 1}, 1.2);
  if (status != DATAMUNGE_OK) goto done;
  status = leaf_ticks(plot, order, n, label_count ? labels : NULL);
  if (status != DATAMUNGE_OK) goto done;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  status = datamunge_plot_PlotSettings_set_y_limits(settings, -0.6, (double)n - 0.4);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_PlotSettings_set_x_limits(settings, 0, 1.05 * reach);
  if (status != DATAMUNGE_OK) goto done;
  settings->show_grid = false;
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(height, 4, value, sizeof(value));
  datamunge_text_appendf(&subtitle, "%zu clusters at height %s: sizes", k, value);
  for (size_t i = 0; i < k; ++i) datamunge_text_appendf(&subtitle, "%s%zu", i ? ", " : " ", size[i]);
  if (cophenetic) {
    datamunge_plot_format_value(*cophenetic, 3, value, sizeof(value));
    datamunge_text_appendf(&subtitle, "; cophenetic correlation %s", value);
  }
  status = subtitle.failed ? no_memory() : titles(plot, "Dendrogram cut", subtitle.data, "merge height", "");
done:
  datamunge_text_buffer_free(&subtitle);
  datamunge_free(colors);
  datamunge_free(any_leaf);
  datamunge_free(size);
  datamunge_free(cluster);
  datamunge_free(order);
  return status;
}

datamunge_status datamunge_stats_rotate_to_match(datamunge_stats_MergeHistory tree, datamunge_cvec_sz reference, datamunge_stats_AgglomerativeClustering_Merge* out, size_t capacity) {
  DATAMUNGE_TRY(check_history(tree));
  const size_t n = tree.leaves;
  if (reference.size != n || !reference.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotate_to_match: reference must list every leaf once");
  if (capacity < tree.count || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotate_to_match: missing output buffer");
  const size_t nodes = n + tree.count;
  double* scores = datamunge_calloc(nodes, 2 * sizeof(*scores));
  if (!scores) return no_memory();
  double* sum = scores, *count = sum + nodes;
  for (size_t i = 0; i < n; ++i) sum[i] = -1;
  for (size_t q = 0; q < n; ++q) {
    const size_t i = datamunge_cvec_sz_get(reference, q);
    if (i >= n || sum[i] >= 0) {
      datamunge_free(scores);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rotate_to_match: reference must list every leaf once");
    }
    sum[i] = (double)q;
    count[i] = 1;
  }
  for (size_t t = 0; t < tree.count; ++t) {
    Merge m = tree.merges[t];
    if (sum[m.cluster_a] / count[m.cluster_a] > sum[m.cluster_b] / count[m.cluster_b]) {
      const size_t swap = m.cluster_a;
      m.cluster_a = m.cluster_b;
      m.cluster_b = swap;
    }
    sum[n + t] = sum[m.cluster_a] + sum[m.cluster_b];
    count[n + t] = count[m.cluster_a] + count[m.cluster_b];
    out[t] = m;
  }
  datamunge_free(scores);
  return DATAMUNGE_OK;
}

/** @brief Inverts a traversal order, so positions can be looked up by leaf ID. */
static void invert_order(const size_t* order, size_t n, size_t* positions) {
  for (size_t i = 0; i < n; ++i) positions[order[i]] = i;
}

/** @brief Computes entanglement from the inverse traversal orders. */
static double order_entanglement(const size_t* a, const size_t* b, size_t n) {
  double observed = 0, worst = 0;
  for (size_t i = 0; i < n; ++i) observed += fabs((double)a[i] - (double)b[i]);
  for (size_t q = 0; q < n; ++q) worst += fabs((double)q - (double)(n - 1 - q));
  return worst > 0 ? observed / worst : 0;
}

datamunge_status datamunge_stats_entanglement(datamunge_stats_MergeHistory a, datamunge_stats_MergeHistory b, double* out) {
  size_t* left = NULL;
  DATAMUNGE_TRY(make_order(a, &left));
  size_t* right = NULL;
  size_t* positions = NULL;
  datamunge_status status = make_order(b, &right);
  if (status != DATAMUNGE_OK) goto done;
  if (a.leaves != b.leaves || !out) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "entanglement: need matching leaves and an output");
    goto done;
  }
  const size_t n = a.leaves;
  positions = datamunge_calloc(n, 2 * sizeof(*positions));
  if (!positions) {
    status = no_memory();
    goto done;
  }
  invert_order(left, n, positions);
  invert_order(right, n, positions + n);
  *out = order_entanglement(positions, positions + n, n);
done:
  datamunge_free(positions);
  datamunge_free(right);
  datamunge_free(left);
  return status;
}

/** @brief Counts lines involved in an inversion using prefix maxima and suffix minima. */
static size_t count_crossings(const size_t* order, const size_t* right, size_t n, unsigned char* early) {
  size_t rightmost = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t current = right[order[i]];
    early[i] = current < rightmost;
    if (rightmost < current) rightmost = current;
  }
  size_t crossing = 0, leftmost = n;
  for (size_t i = n; i-- > 0;) {
    const size_t current = right[order[i]];
    crossing += early[i] || current > leftmost;
    if (current < leftmost) leftmost = current;
  }
  return crossing;
}

datamunge_status datamunge_stats_plot_tanglegram(datamunge_plot_PlotBuilder* plot, datamunge_stats_MergeHistory a, datamunge_stats_MergeHistory b,
    const datamunge_stats_TanglegramOptions* options) {
  size_t* oa = NULL;
  DATAMUNGE_TRY(make_order(a, &oa));
  const size_t n = a.leaves;
  Merge* rotated = NULL;
  size_t* state = NULL;
  unsigned char* early = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (b.leaves != n) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: need leaves - 1 merges and at least 2 leaves");
    goto done;
  }
  rotated = datamunge_calloc(a.count, sizeof(*rotated));
  state = datamunge_calloc(n, 4 * sizeof(*state));
  early = datamunge_calloc(n, sizeof(*early));
  if (!rotated || !state || !early) {
    status = no_memory();
    goto done;
  }
  status = datamunge_stats_rotate_to_match(b, datamunge_cvec_sz_of(oa, n), rotated, a.count);
  if (status != DATAMUNGE_OK) goto done;
  const Tree rotated_tree = {rotated, b.count, n};
  size_t* ob = state, *pa = state + n, *pb = state + 2 * n, *cl = state + 3 * n;
  status = walk(rotated_tree, datamunge_vec_sz_of(ob, n));
  if (status != DATAMUNGE_OK) goto done;
  if (!options || !plot) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tanglegram: missing options or plot builder");
    goto done;
  }
  if (options->label_count && (!options->labels || options->label_count != n)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_tanglegram: one label per leaf");
    goto done;
  }
  status = cut_order(a, oa, options->k, datamunge_vec_sz_of(cl, n));
  if (status != DATAMUNGE_OK) goto done;
  invert_order(oa, n, pa);
  invert_order(ob, n, pb);

  const double gap = 0.5 * (double)n / 4.0 + 2.0, depth = 0.35 * (double)n + 2.0;
  const datamunge_stats_DendrogramStyle left = {DATAMUNGE_STATS_DENDROGRAM_LEFT, -gap, depth, branch, 1.2};
  const datamunge_stats_DendrogramStyle right = {DATAMUNGE_STATS_DENDROGRAM_RIGHT, gap, depth, branch, 1.2};
  status = add_tree(plot, a, oa, left, NULL);
  if (status != DATAMUNGE_OK) goto done;
  status = add_tree(plot, rotated_tree, ob, right, NULL);
  if (status != DATAMUNGE_OK) goto done;
  const double lx[] = {-gap + 0.3, gap - 0.3};
  for (size_t i = 0; i < n; ++i) {
    const double ly[] = {(double)(n - 1 - pa[i]), (double)(n - 1 - pb[i])};
    status = datamunge_plot_line(plot, lx, 2, ly, 2, datamunge_text_of(""), datamunge_plot_class_color(cl[i]), 1.2);
    if (status != DATAMUNGE_OK) goto done;
  }
  if (options->label_count) status = leaf_ticks(plot, oa, n, options->labels);
  else status = datamunge_plot_y_ticks(plot, NULL, 0, NULL, 0);
  if (status != DATAMUNGE_OK) goto done;
  const datamunge_plot_RGB ink = {15, 23, 42, 1};
  status = datamunge_plot_text(plot, -gap - .5 * depth, (double)n + .3, options->left_title, ink, 14, .5);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_text(plot, gap + .5 * depth, (double)n + .3, options->right_title, ink, 14, .5);
  if (status != DATAMUNGE_OK) goto done;
  const double origin = 0;
  const datamunge_text blank = datamunge_text_of("");
  status = datamunge_plot_x_ticks(plot, &origin, 1, &blank, 1);
  if (status != DATAMUNGE_OK) goto done;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  status = datamunge_plot_PlotSettings_set_x_limits(settings, -gap - depth - .3, gap + depth + .3);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_PlotSettings_set_y_limits(settings, -.8, (double)n + 1);
  if (status != DATAMUNGE_OK) goto done;
  settings->show_grid = false;
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 100];
  datamunge_plot_format_value(order_entanglement(pa, pb, n), 3, value, sizeof(value));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "entanglement %s; %zu of %zu lines cross another",
      value, count_crossings(oa, pb, n, early), n);
  status = titles(plot, "Tanglegram", subtitle, "", "");
done:
  datamunge_free(early);
  datamunge_free(state);
  datamunge_free(rotated);
  datamunge_free(oa);
  return status;
}

/** @brief Half-open interval of a node's leaves in traversal order. */
typedef struct LeafRange {
  size_t begin; /**< First leaf position. */
  size_t end;   /**< One past its last leaf position. */
} LeafRange;

/** @brief Fills packed cophenetic heights by crossing the contiguous ranges of every merge. */
static void cophenetic_heights(Tree tree, const size_t* order, const size_t* offsets, LeafRange* ranges, double* out) {
  const size_t n = tree.leaves;
  for (size_t i = 0; i < n; ++i) ranges[order[i]] = (LeafRange){i, i + 1};
  for (size_t t = 0; t < tree.count; ++t) {
    const Merge m = tree.merges[t];
    const LeafRange a = ranges[m.cluster_a], b = ranges[m.cluster_b];
    for (size_t i = a.begin; i < a.end; ++i) {
      const size_t p = order[i];
      for (size_t j = b.begin; j < b.end; ++j) {
        const size_t q = order[j];
        if (p < q)
          out[offsets[p] + q - p - 1] = m.distance;
        else
          out[offsets[q] + p - q - 1] = m.distance;
      }
    }
    ranges[n + t] = (LeafRange){a.begin, b.end};
  }
}

datamunge_status datamunge_stats_cophenetic_correlation(datamunge_cmat_f64 points, datamunge_stats_MergeHistory tree, double* out) {
  const size_t n = points.rows;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cophenetic_correlation: need at least 3 rows");
  if (n != tree.leaves)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dendrogram: need leaves - 1 merges and at least 2 leaves");
  size_t* order = NULL;
  DATAMUNGE_TRY(make_order(tree, &order));
  double* pairs = NULL;
  LeafRange* ranges = NULL;
  size_t* offsets = NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!out || (points.cols && !points.data)) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cophenetic_correlation: missing input or output");
    goto done;
  }
  if (n > SIZE_MAX / sizeof(*pairs) / (n - 1)) {
    status = no_memory();
    goto done;
  }
  const size_t m = n * (n - 1) / 2;
  pairs = datamunge_alloc(2 * m * sizeof(*pairs));
  ranges = datamunge_calloc(n + tree.count, sizeof(*ranges));
  offsets = datamunge_calloc(n, sizeof(*offsets));
  if (!pairs || !ranges || !offsets) {
    status = no_memory();
    goto done;
  }
  double* d = pairs;
  double* c = pairs + m;
  for (size_t i = 0, pair = 0; i < n; ++i) {
    offsets[i] = pair;
    for (size_t j = i + 1; j < n; ++j) d[pair++] = density_euclidean(points, i, j);
  }
  cophenetic_heights(tree, order, offsets, ranges, c);
  double md = 0, mc = 0;
  for (size_t k = 0; k < m; ++k) {
    md += d[k] / (double)m;
    mc += c[k] / (double)m;
  }
  double sdc = 0, sdd = 0, scc = 0;
  for (size_t k = 0; k < m; ++k) {
    const double dv = d[k] - md, cv = c[k] - mc;
    sdc += dv * cv;
    sdd += dv * dv;
    scc += cv * cv;
  }
  *out = sdd > 0 && scc > 0 ? sdc / sqrt(sdd * scc) : 0;
done:
  datamunge_free(offsets);
  datamunge_free(ranges);
  datamunge_free(pairs);
  datamunge_free(order);
  return status;
}

datamunge_status datamunge_stats_merge_history(datamunge_cmat_f64 points, datamunge_stats_LinkageCriterion linkage,
    datamunge_stats_AgglomerativeClustering_Merge* out, size_t capacity) {
  if (points.rows < 2 || !points.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "merge_history: need at least 2 non-empty rows");
  size_t* labels = datamunge_calloc(points.rows, sizeof(*labels));
  if (!labels) return no_memory();
  const datamunge_stats_AgglomerativeClusteringOptions options = {
      1, linkage, DATAMUNGE_STATS_DISTANCE_METRIC_EUCLIDEAN};
  const datamunge_status status = datamunge_stats_fit_agglomerative_clustering(points, options, out, capacity,
      datamunge_vec_sz_of(labels, points.rows));
  datamunge_free(labels);
  return status;
}

/** @brief Standardizes the columns in place using the sample standard deviation. */
static datamunge_status standardize(double* x, size_t rows, size_t cols, const datamunge_text* names) {
  for (size_t j = 0; j < cols; ++j) {
    double mean = 0, ss = 0;
    for (size_t i = 0; i < rows; ++i) mean += x[i * cols + j] / (double)rows;
    for (size_t i = 0; i < rows; ++i) {
      const double centered = x[i * cols + j] - mean;
      ss += centered * centered;
    }
    const double sd = sqrt(ss / (double)(rows - 1));
    if (!(sd > 0)) {
      const size_t length = names[j].size < 4096 ? names[j].size : 4096;
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clustered_heatmap: constant column %.*s",
          (int)length, names[j].data ? names[j].data : "");
    }
    for (size_t i = 0; i < rows; ++i) x[i * cols + j] = (x[i * cols + j] - mean) / sd;
  }
  return DATAMUNGE_OK;
}

/** @brief Fits the heatmap's sequential or zero-centered diverging scale over reordered values. */
static datamunge_status heat_scale(const double* values, size_t count, bool centered, datamunge_plot_RGB* palette,
    datamunge_plot_ColorScale* out) {
  if (centered) {
    const size_t colors = DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE;
    const double half = datamunge_plot_ColorScale_fit_diverging_half_width(values, count, 0);
    DATAMUNGE_TRY(datamunge_plot_diverging_colors(colors, palette));
    return datamunge_plot_ColorScale_diverging(-half, half, 0, palette, colors, out);
  }
  const size_t colors = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  double low, high;
  datamunge_plot_ColorScale_fit_range(values, count, &low, &high);
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(colors, palette));
  return datamunge_plot_ColorScale_sequential(low, high, palette, colors, out);
}

/** @brief Caption spelling of the linkage used by the clustered heatmap. */
static const char* heat_linkage(datamunge_stats_LinkageCriterion linkage) {
  if (linkage == DATAMUNGE_STATS_LINKAGE_WARD) return "Ward";
  return linkage == DATAMUNGE_STATS_LINKAGE_UNKNOWN ? "" : datamunge_stats_LinkageCriterion_name(linkage);
}

datamunge_status datamunge_stats_plot_clustered_heatmap(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 values, const datamunge_text* row_labels, size_t row_count, const datamunge_text* col_labels,
    size_t col_count, const datamunge_stats_ClusteredHeatmapOptions* options) {
  const size_t r = values.rows, c = values.cols;
  if (r < 2 || c < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clustered_heatmap: need at least a 2 x 2 matrix");
  if (!row_labels || !col_labels || row_count != r || col_count != c)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clustered_heatmap: one label per row and column");
  if (!values.data || !options || !plot)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_clustered_heatmap: missing values, options or plot builder");
  if (r > SIZE_MAX / (2 * sizeof(double)) / c) return no_memory();
  const size_t count = r * c;
  double* matrices = datamunge_alloc(2 * count * sizeof(*matrices));
  size_t* ro = NULL, *co = NULL;
  Merge* rows_tree = datamunge_calloc(r - 1, sizeof(*rows_tree));
  Merge* cols_tree = datamunge_calloc(c - 1, sizeof(*cols_tree));
  datamunge_text* rl = datamunge_calloc(r, sizeof(*rl));
  datamunge_text* cl = datamunge_calloc(c, sizeof(*cl));
  datamunge_cvec_f64* rows = datamunge_calloc(r, sizeof(*rows));
  datamunge_status status = DATAMUNGE_OK;
  if (!matrices || !rows_tree || !cols_tree || !rl || !cl || !rows) {
    status = no_memory();
    goto done;
  }
  double* x = matrices, *ordered = matrices + count;
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j < c; ++j) x[i * c + j] = datamunge_cmat_f64_get(values, i, j);
  if (options->standardize_columns) {
    status = standardize(x, r, c, col_labels);
    if (status != DATAMUNGE_OK) goto done;
  }

  const datamunge_cmat_f64 points = datamunge_cmat_f64_of(x, r, c);
  const datamunge_cmat_f64 transpose = {x, c, r, 1, (ptrdiff_t)c};
  status = datamunge_stats_merge_history(points, options->linkage, rows_tree, r - 1);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_stats_merge_history(transpose, options->linkage, cols_tree, c - 1);
  if (status != DATAMUNGE_OK) goto done;
  const Tree rt = {rows_tree, r - 1, r}, ct = {cols_tree, c - 1, c};
  status = make_order(rt, &ro);
  if (status != DATAMUNGE_OK) goto done;
  status = make_order(ct, &co);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < r; ++i) {
    rl[i] = row_labels[ro[i]];
    rows[i] = datamunge_cvec_f64_of(ordered + i * c, c);
    for (size_t j = 0; j < c; ++j) ordered[i * c + j] = x[ro[i] * c + co[j]];
  }
  for (size_t j = 0; j < c; ++j) cl[j] = col_labels[co[j]];

  datamunge_plot_RGB palette[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];
  datamunge_plot_HeatmapOptions heatmap = datamunge_plot_HeatmapOptions_default();
  status = heat_scale(ordered, count, options->standardize_columns, palette, &heatmap.scale);
  if (status != DATAMUNGE_OK) goto done;
  heatmap.row_labels = rl;
  heatmap.n_row_labels = r;
  heatmap.col_labels = cl;
  heatmap.n_col_labels = c;
  heatmap.has_scale = true;
  heatmap.color_bar = false;
  heatmap.cell_border = (datamunge_plot_RGB){255, 255, 255, 0};
  status = datamunge_plot_heatmap(plot, rows, r, &heatmap);
  if (status != DATAMUNGE_OK) goto done;

  const double left_depth = fmax(1.5, .35 * (double)c), top_depth = fmax(1.5, .18 * (double)r);
  const datamunge_stats_DendrogramStyle left = {DATAMUNGE_STATS_DENDROGRAM_LEFT, -.6, left_depth, branch, 1.2};
  const datamunge_stats_DendrogramStyle top = {DATAMUNGE_STATS_DENDROGRAM_TOP, (double)r - .4, top_depth, branch, 1.2};
  status = add_tree(plot, rt, ro, left, NULL);
  if (status != DATAMUNGE_OK) goto done;
  status = add_tree(plot, ct, co, top, NULL);
  if (status != DATAMUNGE_OK) goto done;
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  status = datamunge_plot_PlotSettings_set_x_limits(settings, -.6 - left_depth, (double)c - .5);
  if (status != DATAMUNGE_OK) goto done;
  status = datamunge_plot_PlotSettings_set_y_limits(settings, -.5, (double)r - .4 + top_depth);
  if (status != DATAMUNGE_OK) goto done;

  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  bar.label = options->color_bar_label;
  status = datamunge_plot_add_color_bar(plot, &heatmap.scale, &bar);
  if (status != DATAMUNGE_OK) goto done;
  double correlation = 1;
  if (r >= 3) {
    status = datamunge_stats_cophenetic_correlation(points, rt, &correlation);
    if (status != DATAMUNGE_OK) goto done;
  }
  char value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 80];
  datamunge_plot_format_value(correlation, 3, value, sizeof(value));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "%s linkage; row cophenetic correlation %s",
      heat_linkage(options->linkage), value);
  status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, options->title);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle));
done:
  datamunge_free(rows);
  datamunge_free(cl);
  datamunge_free(rl);
  datamunge_free(cols_tree);
  datamunge_free(rows_tree);
  datamunge_free(co);
  datamunge_free(ro);
  datamunge_free(matrices);
  return status;
}
