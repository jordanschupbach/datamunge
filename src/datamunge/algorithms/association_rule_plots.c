/** @file association_rule_plots.c
 *  @brief Native plotting of association-rule scores, grouped counts, and item connections. */
#include <datamunge/algorithms/association_rule_plots.h>
#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

typedef datamunge_algorithms_AssociationRule Rule;
typedef datamunge_algorithms_RulePlotInput   Input;
typedef datamunge_plot_PlotBuilder           Plot;
typedef datamunge_plot_Diagram               Diagram;
typedef datamunge_plot_DiagramPoint          Point;
typedef datamunge_plot_DiagramStroke         Stroke;
typedef datamunge_plot_RGB                   RGB;
typedef datamunge_plot_ColorScale            Scale;

/** @brief Validate every borrowed item id, including those beyond any display cap. */
static datamunge_status check_input(Input input) {
  if (!input.rule_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "association rule plots: no rules");
  if (!input.rules || (input.label_count && !input.labels))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "association rule plots: missing input");
  for (size_t i = 0; i < input.rule_count; ++i) {
    const datamunge_cvec_sz sides[] = {input.rules[i].antecedent, input.rules[i].consequent};
    for (size_t j = 0; j < 2; ++j) {
      if (sides[j].size && !sides[j].data)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "association rule plots: missing item ids");
      for (size_t k = 0; k < sides[j].size; ++k)
        if (datamunge_cvec_sz_get(sides[j], k) >= input.label_count)
          return datamunge_error(
              DATAMUNGE_INVALID_ARGUMENT, "association rule plots: item id without a label");
    }
  }
  return DATAMUNGE_OK;
}

/** @brief A sortable view retaining the original index for ties and later aggregation. */
typedef struct OrderedRule {
  const Rule* rule;
  size_t      index;
} OrderedRule;

/** @brief Sort by descending lift, with NaNs last and ties in input order. */
static int compare_lift(const void* lhs, const void* rhs) {
  const OrderedRule* a = lhs;
  const OrderedRule* b = rhs;
  const double       x = a->rule->lift, y = b->rule->lift;
  if (isnan(x) != isnan(y))
    return isnan(x) ? 1 : -1;
  if (x != y && !isnan(x))
    return x > y ? -1 : 1;
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Compare consecutive item ids lexicographically, then by sequence length. */
static int compare_items(datamunge_cvec_sz a, datamunge_cvec_sz b) {
  for (size_t i = 0; i < a.size && i < b.size; ++i) {
    const size_t x = datamunge_cvec_sz_get(a, i), y = datamunge_cvec_sz_get(b, i);
    if (x != y)
      return x < y ? -1 : 1;
  }
  return (a.size > b.size) - (a.size < b.size);
}

/** @brief Compare consequent keys, preserving their input order within a group. */
static int compare_consequents(const void* lhs, const void* rhs) {
  const OrderedRule* a   = lhs;
  const OrderedRule* b   = rhs;
  const int          cmp = compare_items(a->rule->consequent, b->rule->consequent);
  return cmp ? cmp : (a->index > b->index) - (a->index < b->index);
}

/** @brief Create sortable borrowed rule records with checked storage. */
static datamunge_status
order_rules(Input input, int (*compare)(const void*, const void*), OrderedRule** out) {
  if (input.rule_count > (size_t)PTRDIFF_MAX / sizeof(OrderedRule))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "association rule plots: rule count");
  OrderedRule* order = datamunge_alloc(input.rule_count * sizeof *order);
  if (!order)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < input.rule_count; ++i)
    order[i] = (OrderedRule){&input.rules[i], i};
  qsort(order, input.rule_count, sizeof *order, compare);
  *out = order;
  return DATAMUNGE_OK;
}

/** @brief Owned itemset text from the same formatter as the rule-mining API. */
static datamunge_status item_label(Input input, datamunge_cvec_sz items, datamunge_text* out) {
  return datamunge_algorithms_itemset_label(items, input.labels, input.label_count, out);
}

/** @brief Set the standard heading and axis fields after drawing the layers. */
static datamunge_status titles(
    Plot*                        plot,
    const char*                  title,
    const datamunge_text_buffer* subtitle,
    const char*                  x,
    const char*                  y) {
  if (subtitle->failed)
    return DATAMUNGE_NO_MEMORY;
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(
      plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(subtitle->data, subtitle->size)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(x)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y));
}

/** @brief Label the scatter with its lift range and the original first highest-scoring rule. */
static datamunge_status
scatter_title(Plot* plot, Input input, const Rule* best, double low, double high) {
  char lo[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], hi[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE],
      lift[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  datamunge_plot_format_value(low, 3, lo, sizeof lo);
  datamunge_plot_format_value(high, 3, hi, sizeof hi);
  datamunge_plot_format_value(best->lift, 3, lift, sizeof lift);
  datamunge_text   lhs = {0}, rhs = {0};
  datamunge_status status = item_label(input, best->antecedent, &lhs);
  if (status == DATAMUNGE_OK)
    status = item_label(input, best->consequent, &rhs);
  if (status == DATAMUNGE_OK) {
    datamunge_text_buffer subtitle = {0};
    datamunge_text_appendf(
        &subtitle, "%zu rules; lift %s to %s; highest: ", input.rule_count, lo, hi);
    datamunge_text_append(&subtitle, lhs);
    datamunge_text_append(&subtitle, datamunge_text_of(" => "));
    datamunge_text_append(&subtitle, rhs);
    datamunge_text_appendf(&subtitle, " (%s)", lift);
    status = titles(
        plot,
        "Rules by support and confidence",
        &subtitle,
        "support (share of transactions)",
        "confidence");
    datamunge_text_buffer_free(&subtitle);
  }
  datamunge_free((void*)lhs.data);
  datamunge_free((void*)rhs.data);
  return status;
}

/** @brief Draw the scatter from the already ordered rules, reversing point order for overplotting.
 */
static datamunge_status
scatter(Plot* plot, Input input, const OrderedRule* order, size_t transactions, size_t top) {
  double low = 1e300, high = -1e300;
  for (size_t i = 0; i < input.rule_count; ++i) {
    const double lift = input.rules[i].lift;
    if (lift < low)
      low = lift;
    if (lift > high)
      high = lift;
  }
  RGB palette[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, palette));
  Scale scale;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(
      low, high > low ? high : low + 1, palette, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &scale));

  const size_t     n      = input.rule_count;
  double*          x      = datamunge_calloc(n, sizeof *x);
  double*          y      = datamunge_calloc(n, sizeof *y);
  RGB*             colors = datamunge_calloc(n, sizeof *colors);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (x && y && colors) {
    status = DATAMUNGE_OK;
    for (size_t i = 0; i < n && status == DATAMUNGE_OK; ++i) {
      const Rule* r = order[n - 1 - i].rule;
      x[i]          = (double)r->support / (double)transactions;
      y[i]          = r->confidence;
      status        = datamunge_plot_ColorScale_color(&scale, r->lift, &colors[i]);
    }
    if (status == DATAMUNGE_OK)
      status = datamunge_plot_points_colored(plot, x, n, y, n, colors, n, 5);
    for (size_t i = 0; i < top && i < n && status == DATAMUNGE_OK; ++i) {
      char label[sizeof(size_t) * CHAR_BIT + 3];
      datamunge_text_snprintf(label, sizeof label, "  %zu", i + 1);
      status = datamunge_plot_text(
          plot, x[n - 1 - i], y[n - 1 - i], datamunge_text_of(label), (RGB){17, 24, 39, 1}, 12, 0);
    }
  }
  datamunge_free(colors);
  datamunge_free(y);
  datamunge_free(x);
  DATAMUNGE_TRY(status);
  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  bar.label                          = datamunge_text_of("lift");
  DATAMUNGE_TRY(datamunge_plot_add_color_bar(plot, &scale, &bar));
  return scatter_title(plot, input, order[0].rule, low, high);
}

datamunge_status
datamunge_algorithms_plot_rule_scatter(Plot* plot, Input input, size_t transactions, size_t top) {
  DATAMUNGE_TRY(check_input(input));
  if (!transactions)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_rule_scatter: need at least one transaction");
  OrderedRule* order = NULL;
  DATAMUNGE_TRY(order_rules(input, compare_lift, &order));
  const datamunge_status status = scatter(plot, input, order, transactions, top);
  datamunge_free(order);
  return status;
}

/** @brief Item column rank, using count descending then id ascending. */
typedef struct ItemRank {
  size_t id, count;
} ItemRank;

/** @brief Order more frequent items first, breaking ties by id. */
static int compare_columns(const void* lhs, const void* rhs) {
  const ItemRank* a = lhs;
  const ItemRank* b = rhs;
  if (a->count != b->count)
    return a->count > b->count ? -1 : 1;
  return (a->id > b->id) - (a->id < b->id);
}

/** @brief Count antecedent occurrences and return the sorted table of the observed ids. */
static datamunge_status rank_columns(Input input, size_t* columns, ItemRank** out, size_t* count) {
  size_t unique = 0;
  for (size_t i = 0; i < input.rule_count; ++i) {
    const datamunge_cvec_sz items = input.rules[i].antecedent;
    for (size_t k = 0; k < items.size; ++k)
      unique += columns[datamunge_cvec_sz_get(items, k)]++ == 0;
  }
  if (!unique)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "add_heatmap: matrix is empty");
  ItemRank* ranks = datamunge_calloc(unique, sizeof *ranks);
  if (!ranks)
    return DATAMUNGE_NO_MEMORY;
  size_t at = 0;
  for (size_t i = 0; i < input.label_count; ++i) {
    if (columns[i])
      ranks[at++] = (ItemRank){i, columns[i]};
    columns[i] = SIZE_MAX;
  }
  qsort(ranks, unique, sizeof *ranks, compare_columns);
  *out   = ranks;
  *count = unique;
  return DATAMUNGE_OK;
}

/** @brief One aggregate matrix cell, preserving the original input order for maximum lift. */
typedef struct Cell {
  size_t count;
  char   digits[sizeof(size_t) * CHAR_BIT / 3 + 3];
} Cell;

/** @brief Temporary storage shared by grouping and the heatmap builder. */
typedef struct Matrix {
  datamunge_cvec_f64* rows;
  datamunge_text*     row_labels;
  datamunge_text*     col_labels;
  size_t*             row_sizes;
  double*             values;
  datamunge_text*     text;
  Cell*               cells;
} Matrix;

/** @brief Fill heatmap row views, grouped labels, and counts, then draw and title the plot. */
static datamunge_status draw_matrix(
    Plot*                    plot,
    Input                    input,
    Matrix*                  matrix,
    size_t                   rows,
    size_t                   cols,
    size_t                   total_cols,
    const datamunge_cvec_sz* keys) {
  for (size_t r = 0; r < rows; ++r) {
    DATAMUNGE_TRY(item_label(input, keys[r], &matrix->row_labels[r]));
    matrix->rows[r]      = datamunge_cvec_f64_of(matrix->values + r * cols, cols);
    matrix->row_sizes[r] = cols;
  }
  for (size_t i = 0; i < rows * cols; ++i) {
    Cell* cell = &matrix->cells[i];
    if (cell->count) {
      datamunge_text_snprintf(cell->digits, sizeof cell->digits, "%zu", cell->count);
      matrix->text[i] = datamunge_text_of(cell->digits);
    }
  }
  datamunge_plot_HeatmapOptions heatmap = datamunge_plot_HeatmapOptions_default();
  heatmap.row_labels                    = matrix->row_labels;
  heatmap.n_row_labels                  = rows;
  heatmap.col_labels                    = matrix->col_labels;
  heatmap.n_col_labels                  = cols;
  heatmap.cell_text                     = matrix->text;
  heatmap.cell_text_row_sizes           = matrix->row_sizes;
  heatmap.cell_text_rows                = rows;
  heatmap.font_size                     = 12;
  heatmap.color_bar_label               = datamunge_text_of("max lift");
  DATAMUNGE_TRY(datamunge_plot_heatmap(plot, matrix->rows, rows, &heatmap));
  datamunge_text_buffer subtitle = {0};
  datamunge_text_appendf(
      &subtitle,
      "%zu rules: %zu consequents × %zu antecedent items (of %zu); colour = max lift, text = rules",
      input.rule_count,
      rows,
      cols,
      total_cols);
  const datamunge_status status =
      titles(plot, "Grouped rule matrix", &subtitle, "antecedent item", "consequent");
  datamunge_text_buffer_free(&subtitle);
  return status;
}

/** @brief Store counts and maxima of retained antecedents for each consequent in input order. */
static void
aggregate(Matrix* matrix, Input input, const size_t* row_of, const size_t* columns, size_t width) {
  for (size_t i = 0; i < input.rule_count; ++i) {
    const Rule*             rule  = &input.rules[i];
    const datamunge_cvec_sz items = rule->antecedent;
    const size_t            row   = row_of[i] * width;
    for (size_t j = 0; j < items.size; ++j) {
      const size_t col = columns[datamunge_cvec_sz_get(items, j)];
      if (col == SIZE_MAX)
        continue;
      const size_t cell = row + col;
      if (isnan(matrix->values[cell]) || matrix->values[cell] < rule->lift)
        matrix->values[cell] = rule->lift;
      ++matrix->cells[cell].count;
    }
  }
}

/** @brief Allocate the rectangular heatmap after admission and release all its temporary inputs. */
static datamunge_status matrix_plot(
    Plot*                    plot,
    Input                    input,
    const ItemRank*          ranks,
    size_t                   total_cols,
    size_t                   cols,
    size_t*                  columns,
    const datamunge_cvec_sz* keys,
    size_t                   rows,
    const size_t*            row_of) {
  if (rows > ((size_t)PTRDIFF_MAX / sizeof(Cell)) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot_rule_matrix: matrix size");
  const size_t n = rows * cols;
  Matrix       m = {
            .rows       = datamunge_calloc(rows, sizeof *m.rows),
            .row_labels = datamunge_calloc(rows, sizeof *m.row_labels),
            .col_labels = datamunge_calloc(cols, sizeof *m.col_labels),
            .row_sizes  = datamunge_calloc(rows, sizeof *m.row_sizes),
            .values     = datamunge_calloc(n, sizeof *m.values),
            .text       = datamunge_calloc(n, sizeof *m.text),
            .cells      = datamunge_calloc(n, sizeof *m.cells)};
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (m.rows && m.row_labels && m.col_labels && m.row_sizes && m.values && m.text && m.cells) {
    for (size_t i = 0; i < n; ++i)
      m.values[i] = NAN;
    for (size_t i = 0; i < cols; ++i) {
      const size_t id = ranks[i].id;
      columns[id]     = i;
      m.col_labels[i] = input.labels[id];
    }
    aggregate(&m, input, row_of, columns, cols);
    status = draw_matrix(plot, input, &m, rows, cols, total_cols, keys);
  }
  if (m.row_labels)
    for (size_t r = 0; r < rows; ++r)
      datamunge_free((void*)m.row_labels[r].data);
  datamunge_free(m.cells);
  datamunge_free(m.text);
  datamunge_free(m.values);
  datamunge_free(m.row_sizes);
  datamunge_free(m.col_labels);
  datamunge_free(m.row_labels);
  datamunge_free(m.rows);
  return status;
}

datamunge_status datamunge_algorithms_plot_rule_matrix(Plot* plot, Input input, size_t max_items) {
  DATAMUNGE_TRY(check_input(input));
  if (!max_items)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_rule_matrix: max_items must be positive");
  OrderedRule* order = NULL;
  DATAMUNGE_TRY(order_rules(input, compare_consequents, &order));
  size_t*            columns = datamunge_calloc(input.label_count, sizeof *columns);
  size_t*            row_of  = datamunge_calloc(input.rule_count, sizeof *row_of);
  datamunge_cvec_sz* keys    = datamunge_calloc(input.rule_count, sizeof *keys);
  ItemRank*          ranks   = NULL;
  datamunge_status   status  = DATAMUNGE_NO_MEMORY;
  if (columns && row_of && keys) {
    size_t rows = 0, items = 0;
    for (size_t i = 0; i < input.rule_count; ++i) {
      const datamunge_cvec_sz key = order[i].rule->consequent;
      if (!rows || compare_items(key, keys[rows - 1]))
        keys[rows++] = key;
      row_of[order[i].index] = rows - 1;
    }
    status = rank_columns(input, columns, &ranks, &items);
    if (status == DATAMUNGE_OK)
      status = matrix_plot(
          plot,
          input,
          ranks,
          items,
          items < max_items ? items : max_items,
          columns,
          keys,
          rows,
          row_of);
  }
  datamunge_free(ranks);
  datamunge_free(keys);
  datamunge_free(row_of);
  datamunge_free(columns);
  datamunge_free(order);
  return status;
}

/** @brief Item slots in one graph column, assigned in item id order. */
typedef struct Side {
  size_t* slots; /**< One-based position by id, or zero when absent. */
  size_t  count; /**< Number of items displayed on this side. */
  double  x;     /**< Horizontal coordinate. */
} Side;

static const RGB muted = {100, 116, 139, 1};
static const RGB ink   = {15, 23, 42, 1};

/** @brief Mark the displayed items in one rule side. */
static void mark(Side* side, datamunge_cvec_sz items) {
  for (size_t i = 0; i < items.size; ++i)
    side->slots[datamunge_cvec_sz_get(items, i)] = 1;
}

/** @brief Vertical position in a column centered around zero. */
static double height(size_t slot, size_t count, double gap) {
  return gap * ((double)(count - 1) / 2 - (double)slot);
}

/** @brief Draw one rule's ordered incoming and outgoing arrows, its disk, and its lift label. */
static datamunge_status draw_rule(
    Diagram*     diagram,
    const Rule*  rule,
    Point        mid,
    double       radius,
    Side         left,
    Side         right,
    const Scale* scale) {
  const Stroke incoming = {{148, 163, 184, 1}, 1.3, true, false},
               outgoing = {{100, 116, 139, 1}, 1.6, true, false},
               outline  = {{127, 29, 29, 1}, 1.2, false, false};
  for (size_t i = 0; i < rule->antecedent.size; ++i) {
    const size_t id       = datamunge_cvec_sz_get(rule->antecedent, i);
    const Point  a        = {left.x, height(left.slots[id] - 1, left.count, 1.15)};
    const double length   = hypot(mid.x - a.x, mid.y - a.y);
    const Point  points[] = {
        {a.x + 1.55, a.y + (mid.y - a.y) * 1.55 / length},
        {mid.x - (radius + 0.05) * (mid.x - a.x) / length,
          mid.y - (radius + 0.05) * (mid.y - a.y) / length}};
    DATAMUNGE_TRY(datamunge_plot_Diagram_path(diagram, points, 2, &incoming));
  }
  for (size_t i = 0; i < rule->consequent.size; ++i) {
    const size_t id       = datamunge_cvec_sz_get(rule->consequent, i);
    const Point  b        = {right.x, height(right.slots[id] - 1, right.count, 1.15)};
    const double length   = hypot(b.x - mid.x, b.y - mid.y);
    const Point  points[] = {
        {mid.x + radius * (b.x - mid.x) / length, mid.y + radius * (b.y - mid.y) / length},
        {b.x - 1.6, b.y - (b.y - mid.y) * 1.6 / length}};
    DATAMUNGE_TRY(datamunge_plot_Diagram_path(diagram, points, 2, &outgoing));
  }
  RGB color;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_color(scale, rule->lift, &color));
  color.alpha = 1;
  DATAMUNGE_TRY(datamunge_plot_Diagram_ellipse(diagram, mid, radius, radius, color, &outline));
  datamunge_text_buffer label = {0};
  datamunge_text_appendf(&label, "lift %.2f", rule->lift);
  const datamunge_status status = label.failed ? DATAMUNGE_NO_MEMORY
                                               : datamunge_plot_Diagram_label(
                                                     diagram,
                                                     (Point){mid.x, mid.y + radius + 0.22},
                                                     datamunge_text_n(label.data, label.size),
                                                     11,
                                                     (RGB){71, 85, 105, 1});
  datamunge_text_buffer_free(&label);
  return status;
}

/** @brief Draw all names in one item column in ascending item id order. */
static datamunge_status draw_side(Diagram* diagram, Input input, Side side) {
  for (size_t i = 0; i < input.label_count; ++i)
    if (side.slots[i])
      DATAMUNGE_TRY(datamunge_plot_Diagram_label(
          diagram,
          (Point){side.x, height(side.slots[i] - 1, side.count, 1.15)},
          input.labels[i],
          14,
          ink));
  return DATAMUNGE_OK;
}

/** @brief Draw rules in stable lift order and add the three column headings. */
static datamunge_status draw_graph(
    Diagram*           diagram,
    Input              input,
    const OrderedRule* order,
    size_t             n,
    Side               left,
    Side               right) {
  double low = 1e300, high = -1e300;
  size_t support = 0;
  for (size_t i = 0; i < n; ++i) {
    const Rule* r = order[i].rule;
    if (r->lift < low)
      low = r->lift;
    if (r->lift > high)
      high = r->lift;
    if (r->support > support)
      support = r->support;
    mark(&left, r->antecedent);
    mark(&right, r->consequent);
  }
  for (size_t i = 0; i < input.label_count; ++i) {
    if (left.slots[i])
      left.slots[i] = ++left.count;
    if (right.slots[i])
      right.slots[i] = ++right.count;
  }
  const RGB palette[] = {{254, 226, 226, 1}, {185, 28, 28, 1}};
  Scale     scale;
  DATAMUNGE_TRY(
      datamunge_plot_ColorScale_sequential(low, high > low ? high : low + 1, palette, 2, &scale));
  const double gap =
      fmax(1.15, 1.15 * (double)(left.count > right.count ? left.count : right.count) / (double)n);
  for (size_t i = 0; i < n; ++i) {
    const Rule*  r      = order[i].rule;
    const double radius = 0.16 + 0.26 * sqrt((double)r->support / (double)support);
    DATAMUNGE_TRY(
        draw_rule(diagram, r, (Point){6, height(i, n, gap)}, radius, left, right, &scale));
  }
  DATAMUNGE_TRY(draw_side(diagram, input, left));
  DATAMUNGE_TRY(draw_side(diagram, input, right));
  const double top =
      fmax(fmax(height(0, left.count, 1.15), height(0, right.count, 1.15)), height(0, n, gap)) + 1;
  char text[sizeof(size_t) * CHAR_BIT + 16];
  datamunge_text_snprintf(text, sizeof text, "%zu rules by lift", n);
  DATAMUNGE_TRY(datamunge_plot_Diagram_label(
      diagram, (Point){left.x, top}, datamunge_text_of("antecedent items"), 13, muted));
  DATAMUNGE_TRY(
      datamunge_plot_Diagram_label(diagram, (Point){6, top}, datamunge_text_of(text), 13, muted));
  return datamunge_plot_Diagram_label(
      diagram, (Point){right.x, top}, datamunge_text_of("consequent items"), 13, muted);
}

datamunge_status datamunge_algorithms_rule_graph(Input input, size_t max_rules, Diagram** out) {
  DATAMUNGE_TRY(check_input(input));
  if (!max_rules)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rule_graph: max_rules must be positive");
  OrderedRule* order = NULL;
  DATAMUNGE_TRY(order_rules(input, compare_lift, &order));
  const size_t     count   = input.rule_count < max_rules ? input.rule_count : max_rules;
  Side             left    = {datamunge_calloc(input.label_count, sizeof(size_t)), 0, 0};
  Side             right   = {datamunge_calloc(input.label_count, sizeof(size_t)), 0, 12};
  Diagram*         diagram = NULL;
  datamunge_status status  = DATAMUNGE_NO_MEMORY;
  if (left.slots && right.slots) {
    status = datamunge_plot_Diagram_create(58, 1100, &diagram);
    if (status == DATAMUNGE_OK)
      status = draw_graph(diagram, input, order, count, left, right);
  }
  datamunge_free(right.slots);
  datamunge_free(left.slots);
  datamunge_free(order);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
