/** @file sankey.c
 *  @brief Native Sankey placement and alluvial aggregation.
 */
#include <datamunge/plot/sankey.h>

#include "detail/graph_palette.h"

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Width of a stage's node rectangles. */
static const double node_width = .06;

/** @brief Size and placement of one node. The totals become stacking offsets after scaling. */
typedef struct Node {
  double in;     /**< Incoming total, then incoming offset. */
  double out;    /**< Outgoing total, then outgoing offset. */
  double size;   /**< Maximum of incoming and outgoing totals. */
  double top;    /**< Top edge of the rectangle. */
} Node;

/** @brief Scratch for a flow band with its stable input rank and target offset. */
typedef struct Band {
  datamunge_plot_SankeyFlow flow; /**< Original endpoints and styling. */
  size_t rank;                   /**< Input order, to keep ties stable. */
  double target_offset;          /**< Space occupied by earlier target bands. */
} Band;

/** @brief Reports an unrepresentable number of graph entries. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sankey: too many items, stages or flows");
}

/** @brief Reports failed scratch allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate Sankey layout");
}

/** @brief Three-way comparison of unsigned ids. */
static int compare_id(size_t a, size_t b) { return (a > b) - (a < b); }

/** @brief Sorts bands by stage, sender, receiver and input order. */
static int by_source(const void* first, const void* second) {
  const Band* a = first;
  const Band* b = second;
  if (a->flow.stage != b->flow.stage) return compare_id(a->flow.stage, b->flow.stage);
  if (a->flow.from != b->flow.from) return compare_id(a->flow.from, b->flow.from);
  if (a->flow.to != b->flow.to) return compare_id(a->flow.to, b->flow.to);
  return compare_id(a->rank, b->rank);
}

/** @brief Sorts bands by stage, receiver, sender and input order. */
static int by_target(const void* first, const void* second) {
  const Band* a = first;
  const Band* b = second;
  if (a->flow.stage != b->flow.stage) return compare_id(a->flow.stage, b->flow.stage);
  if (a->flow.to != b->flow.to) return compare_id(a->flow.to, b->flow.to);
  if (a->flow.from != b->flow.from) return compare_id(a->flow.from, b->flow.from);
  return compare_id(a->rank, b->rank);
}

/** @brief Computes a common vertical scale and stacks each stage's nodes around its midpoint. */
static double place_nodes(Node* nodes, const size_t* offsets, size_t count) {
  const double gap = .03;
  double scale = INFINITY;
  for (size_t s = 0; s < count; ++s) {
    double total = 0;
    const size_t n = offsets[s + 1] - offsets[s];
    for (size_t k = offsets[s]; k < offsets[s + 1]; ++k) {
      Node* node = &nodes[k];
      node->size = node->in < node->out ? node->out : node->in;
      node->in = node->out = 0;
      total += node->size;
    }
    const double room = 1.0 - gap * (double)(n ? n - 1 : 0);
    if (total > 0) {
      const double ratio = room / total;
      if (ratio < scale) scale = ratio;
    }
  }
  if (!isfinite(scale)) scale = 1.0;
  for (size_t s = 0; s < count; ++s) {
    double used = 0;
    const size_t n = offsets[s + 1] - offsets[s];
    for (size_t k = offsets[s]; k < offsets[s + 1]; ++k) used += nodes[k].size * scale;
    used += gap * (double)(n ? n - 1 : 0);
    double y = .5 + used / 2;
    for (size_t k = offsets[s]; k < offsets[s + 1]; ++k) {
      nodes[k].top = y;
      y -= nodes[k].size * scale + gap;
    }
  }
  return scale;
}

/** @brief Samples both straight-width edges of one S-curve band. */
static datamunge_status draw_band(datamunge_plot_PlotBuilder* plot, const Band* band, Node* from, const Node* to,
    double height, const datamunge_plot_RGB* colors, size_t n_colors) {
  const datamunge_plot_SankeyFlow f = band->flow;
  const double a = from->top - from->out, b = to->top - band->target_offset;
  from->out += height;
  const double xa = (double)f.stage + node_width, xb = (double)(f.stage + 1);
  double x[50], y[50];
  for (size_t t = 0; t <= 24; ++t) {
    const double u = (double)t / 24, s = u * u * (3 - 2 * u);
    x[t] = x[49 - t] = xa + (xb - xa) * u;
    y[t] = a + (b - a) * s;
    y[49 - t] = a - height + (b - a) * s;
  }
  datamunge_plot_RGB color = colors[(f.group == SIZE_MAX ? f.from : f.group) % n_colors];
  color.alpha = .35;
  return datamunge_plot_polygon(plot, x, 50, y, 50, color, true);
}

/** @brief Draws sorted bands, rectangles and stage labels. */
static datamunge_status draw_flows(datamunge_plot_PlotBuilder* plot, const datamunge_plot_FlowStage* stages,
    size_t count, Node* nodes, const size_t* offsets, Band* bands, size_t n_bands, bool grouped,
    const datamunge_plot_RGB* colors, size_t n_colors) {
  const double scale = place_nodes(nodes, offsets, count);
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("")));
  settings->hide_axes = true;
  settings->show_grid = false;
  if (n_bands) {
    qsort(bands, n_bands, sizeof(*bands), by_target);
    for (size_t i = 0; i < n_bands; ++i) {
      const datamunge_plot_SankeyFlow f = bands[i].flow;
      Node* target = &nodes[offsets[f.stage + 1] + f.to];
      bands[i].target_offset = target->in;
      target->in += f.value * scale;
    }
    qsort(bands, n_bands, sizeof(*bands), by_source);
  }
  for (size_t i = 0; i < n_bands; ++i) {
    const datamunge_plot_SankeyFlow f = bands[i].flow;
    const double h = f.value * scale;
    if (h <= 0) continue;
    DATAMUNGE_TRY(draw_band(plot, &bands[i], &nodes[offsets[f.stage] + f.from],
        &nodes[offsets[f.stage + 1] + f.to], h, colors, n_colors));
  }
  const double interior = (double)settings->width - 114.0;
  const double upx = ((double)(count - 1) + .5) / (interior < 100.0 ? 100.0 : interior);
  /* Preserve runtime rounding of the original label-width calculation. */
  const volatile double font_size = 12.0;
  const double char_half_width = .3 * font_size;
  for (size_t s = 0; s < count; ++s) {
    const double x = (double)s;
    const double rect_x[] = {x, x + node_width, x + node_width, x};
    for (size_t k = 0; k < stages[s].count; ++k) {
      const Node node = nodes[offsets[s] + k];
      if (node.size <= 0) continue;
      const double t = node.top, b = t - node.size * scale;
      const double rect_y[] = {b, b, t, t};
      const datamunge_plot_RGB color = s && grouped ? (datamunge_plot_RGB){100, 116, 139, 1} : colors[k % n_colors];
      DATAMUNGE_TRY(datamunge_plot_polygon(plot, rect_x, 4, rect_y, 4, color, true));
      const datamunge_text label = stages[s].labels[k];
      const double half = char_half_width * (double)label.size * upx;
      const double lx = s + 1 == count ? x - .01 - half : x + node_width + .01 + half;
      DATAMUNGE_TRY(datamunge_plot_text(plot, lx, .5 * (t + b), label, (datamunge_plot_RGB){17,24,39,1}, 12, .5));
    }
  }
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.25, (double)(count - 1) + .25));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -.02, 1.05);
}

datamunge_status datamunge_plot_sankey(datamunge_plot_PlotBuilder* plot, const datamunge_plot_FlowStage* stages,
    size_t count, const datamunge_plot_SankeyFlow* flows, size_t n_flows,
    const datamunge_plot_RGB* palette, size_t n_colors) {
  if (count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sankey: need at least two stages");
  if (!plot || !stages || (n_flows && !flows) || (n_colors && !palette))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sankey: missing plot, stages, flows or palette");
  if (count >= SIZE_MAX / sizeof(size_t) || n_flows > SIZE_MAX / sizeof(Band)) return too_large();
  size_t total = 0;
  for (size_t s = 0; s < count; ++s) {
    if (stages[s].count && !stages[s].labels)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sankey: missing stage labels");
    if (stages[s].count > SIZE_MAX / sizeof(Node) - total) return too_large();
    total += stages[s].count;
  }
  bool grouped = false;
  for (size_t i = 0; i < n_flows; ++i) {
    const datamunge_plot_SankeyFlow f = flows[i];
    if (f.stage >= count - 1 || f.from >= stages[f.stage].count || f.to >= stages[f.stage + 1].count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sankey: flow refers to a missing stage or node");
    if (!(f.value >= 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sankey: flow values must be nonnegative");
    grouped |= f.group != SIZE_MAX;
  }
  size_t* offsets = datamunge_alloc((count + 1) * sizeof(*offsets));
  Node* nodes = total ? datamunge_calloc(total, sizeof(*nodes)) : NULL;
  Band* bands = n_flows ? datamunge_alloc(n_flows * sizeof(*bands)) : NULL;
  datamunge_status status;
  if (!offsets || (total && !nodes) || (n_flows && !bands)) status = no_memory();
  else {
    offsets[0] = 0;
    for (size_t s = 0; s < count; ++s) offsets[s + 1] = offsets[s] + stages[s].count;
    for (size_t i = 0; i < n_flows; ++i) {
      const datamunge_plot_SankeyFlow f = flows[i];
      nodes[offsets[f.stage] + f.from].out += f.value;
      nodes[offsets[f.stage + 1] + f.to].in += f.value;
      bands[i] = (Band){f, i, 0};
    }
    if (!n_colors) {
      palette = datamunge_plot_graph_palette;
      n_colors = sizeof(datamunge_plot_graph_palette) / sizeof(*palette);
    }
    status = draw_flows(plot, stages, count, nodes, offsets, bands, n_flows, grouped, palette, n_colors);
  }
  datamunge_free(bands);
  datamunge_free(nodes);
  datamunge_free(offsets);
  return status;
}

/** @brief One borrowed item label and its original row position. */
typedef struct Item {
  datamunge_text label; /**< Borrowed bytes. */
  size_t index;         /**< Position within the stage before sorting. */
} Item;

/** @brief Compares byte strings lexicographically, including embedded NULs. */
static int compare_labels(datamunge_text a, datamunge_text b) {
  const size_t length = a.size < b.size ? a.size : b.size;
  const int initial = length ? memcmp(a.data, b.data, length) : 0;
  return initial ? initial : compare_id(a.size, b.size);
}

/** @brief Orders item labels for deduplication. */
static int by_label(const void* first, const void* second) {
  const Item* a = first;
  const Item* b = second;
  return compare_labels(a->label, b->label);
}

/** @brief Extracts sorted levels and records each label's node id. */
static size_t stage_levels(const datamunge_text* labels, size_t n, Item* items, datamunge_text* levels, size_t* ids) {
  for (size_t i = 0; i < n; ++i) items[i] = (Item){labels[i], i};
  if (n) qsort(items, n, sizeof(*items), by_label);
  size_t unique = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!unique || compare_labels(items[i].label, levels[unique - 1])) levels[unique++] = items[i].label;
    ids[items[i].index] = unique - 1;
  }
  return unique;
}

/** @brief Orders transitions by both endpoints and first-stage group. */
static int by_transition(const void* first, const void* second) {
  const datamunge_plot_SankeyFlow* a = first;
  const datamunge_plot_SankeyFlow* b = second;
  if (a->from != b->from) return compare_id(a->from, b->from);
  if (a->to != b->to) return compare_id(a->to, b->to);
  return compare_id(a->group, b->group);
}

/** @brief Aggregates each stage's transitions in sorted endpoint and group order. */
static size_t count_transitions(datamunge_plot_SankeyFlow* flows, const size_t* ids, size_t count, size_t n) {
  if (!n) return 0;
  size_t written = 0;
  for (size_t s = 0; s + 1 < count; ++s) {
    datamunge_plot_SankeyFlow* stage = flows + written;
    for (size_t i = 0; i < n; ++i) stage[i] = (datamunge_plot_SankeyFlow){s, ids[s*n+i], ids[(s+1)*n+i], 1, ids[i]};
    qsort(stage, n, sizeof(*stage), by_transition);
    size_t distinct = 0;
    for (size_t i = 0; i < n; ++i) {
      if (distinct && !by_transition(&stage[i], &stage[distinct - 1])) ++stage[distinct - 1].value;
      else stage[distinct++] = stage[i];
    }
    written += distinct;
  }
  return written;
}

datamunge_status datamunge_plot_alluvial(datamunge_plot_PlotBuilder* plot, const datamunge_plot_FlowStage* assignments,
    size_t count, const datamunge_text* titles, size_t n_titles) {
  if (count < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alluvial: need at least two stages");
  if (!plot || !assignments || (n_titles && !titles))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alluvial: missing plot, assignments or titles");
  const size_t n = assignments[0].count;
  if (count > SIZE_MAX / sizeof(datamunge_plot_FlowStage) ||
      n > SIZE_MAX / sizeof(datamunge_plot_SankeyFlow) / count ||
      n > SIZE_MAX / sizeof(Item)) return too_large();
  for (size_t s = 0; s < count; ++s) {
    if (assignments[s].count != n || (n && !assignments[s].labels))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alluvial: every stage needs one label per item");
    for (size_t i = 0; i < n; ++i)
      if (assignments[s].labels[i].size && !assignments[s].labels[i].data)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "alluvial: missing label bytes");
  }
  datamunge_plot_FlowStage* stages = datamunge_alloc(count * sizeof(*stages));
  datamunge_text* levels = n ? datamunge_alloc(count * n * sizeof(*levels)) : NULL;
  size_t* ids = n ? datamunge_alloc(count * n * sizeof(*ids)) : NULL;
  Item* items = n ? datamunge_alloc(n * sizeof(*items)) : NULL;
  datamunge_plot_SankeyFlow* flows = n ? datamunge_alloc((count - 1) * n * sizeof(*flows)) : NULL;
  datamunge_status status;
  if (!stages || (n && (!levels || !ids || !items || !flows))) status = no_memory();
  else {
    for (size_t s = 0; s < count; ++s) {
      stages[s] = (datamunge_plot_FlowStage){0};
      if (n) stages[s] = (datamunge_plot_FlowStage){levels + s*n,
          stage_levels(assignments[s].labels, n, items, levels + s*n, ids + s*n)};
    }
    status = datamunge_plot_sankey(plot, stages, count, flows, count_transitions(flows, ids, count, n), NULL, 0);
    for (size_t s = 0; s < count && s < n_titles && status == DATAMUNGE_OK; ++s)
      status = datamunge_plot_text(plot, (double)s + .03, 1.03, titles[s], (datamunge_plot_RGB){55,65,81,1}, 13, .5);
  }
  datamunge_free(flows);
  datamunge_free(items);
  datamunge_free(ids);
  datamunge_free(levels);
  datamunge_free(stages);
  return status;
}
