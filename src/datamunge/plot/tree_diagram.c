/** @file tree_diagram.c
 *  @brief Tidy top-down layout and rendering of decision-tree diagrams (see tree_diagram.h).
 */
#include <datamunge/plot/tree_diagram.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Pixels per diagram unit. */
#define UNIT 60.0
/** @brief Interior padding of a node box in pixels. */
#define PADDING 11.0
/** @brief Horizontal gap between neighbouring leaf slots, in diagram units. */
#define SLOT_GAP 0.45
/** @brief Vertical room between levels for branches and their labels, in diagram units. */
#define LEVEL_GAP 1.35

datamunge_plot_TreeDiagramOptions datamunge_plot_TreeDiagramOptions_default(void) {
  datamunge_plot_TreeDiagramOptions o;
  memset(&o, 0, sizeof o);
  o.title.data = "";
  o.subtitle.data = "";
  o.font_size = 19;
  o.node_width = 3.0;
  o.max_width = 1100;
  o.max_nodes = 255;
  return o;
}

size_t datamunge_plot_tree_diagram_palette(const datamunge_plot_RGB** out) { return datamunge_plot_class_palette(out); }

datamunge_status datamunge_plot_tree_diagram_number(double value, int significant, char** out) {
  char exact[64];
  size_t n;
  int digits = 0, leading = 1;
  datamunge_text_buffer b = {0};
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram_number: value must be finite");
  if (significant < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram_number: need at least one significant digit");
  n = datamunge_text_format_double(value, exact, sizeof exact);
  for (size_t i = 0; i < n; ++i) {
    const char c = exact[i];
    if (c == 'e' || c == 'E') break;
    if (c < '0' || c > '9') continue;
    if (c != '0') leading = 0;
    if (!leading) ++digits;
  }
  if (digits <= significant) {
    if (n == 2 && exact[0] == '-' && exact[1] == '0') return datamunge_text_dup((datamunge_text){"0", 1}, out);
    return datamunge_text_dup((datamunge_text){exact, n}, out);
  }
  datamunge_text_appendf(&b, "%.*g", significant, value);
  if (datamunge_text_take(&b, out) != DATAMUNGE_OK) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  return DATAMUNGE_OK;
}

/** @brief Validates shares; whether a bar is drawn (nonempty with a positive total). */
static datamunge_status has_bar(const double* shares, size_t n, int* bar) {
  double total = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(shares[i]) || shares[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: shares must be finite and nonnegative");
    total += shares[i];
  }
  *bar = total > 0;
  return DATAMUNGE_OK;
}

/** @brief Decimal text of @p v (std::to_string). */
static datamunge_text index_text(size_t v, char buffer[24]) {
  char tmp[24];
  size_t k = sizeof tmp;
  datamunge_text t;
  do {
    tmp[--k] = (char)('0' + (int)(v % 10));
    v /= 10;
  } while (v);
  memcpy(buffer, tmp + k, sizeof tmp - k);
  t.data = buffer;
  t.size = sizeof tmp - k;
  return t;
}

/** @brief Axis-aligned rectangle [x0, x1] x [y0, y1] as a polygon. */
static datamunge_status box(datamunge_plot_Diagram* d, double x0, double x1, double y0, double y1,
                            datamunge_plot_RGB fill, const datamunge_plot_DiagramStroke* stroke) {
  datamunge_plot_DiagramPoint p[4];
  p[0].x = x0;
  p[0].y = y0;
  p[1].x = x1;
  p[1].y = y0;
  p[2].x = x1;
  p[2].y = y1;
  p[3].x = x0;
  p[3].y = y1;
  return datamunge_plot_Diagram_polygon(d, p, 4, fill, stroke);
}

/** @brief Scratch of one layout. */
typedef struct Layout {
  size_t* parents;  /**< Parent per node (n while unset). */
  size_t* depth;    /**< Depth per node. */
  size_t* order;    /**< Depth-first order. */
  size_t* stack;    /**< DFS stack: node, done flag (pairs). */
  double* x;        /**< Slot per node. */
  double* width;    /**< Box width in pixels. */
  double* height;   /**< Box height in pixels. */
  char* bars;       /**< Whether each node has a bar. */
  datamunge_text_buffer* labels; /**< Box text per node. */
} Layout;

static datamunge_status draw(const datamunge_plot_TreeDiagramNode* nodes, size_t n,
                             const datamunge_plot_TreeDiagramOptions* o, Layout* L, datamunge_plot_Diagram** out) {
  size_t n_order = 0, n_stack = 0;
  double next_slot = 0, fs, line_height, widest, tallest = 0, slot, level, middle, top;
  const datamunge_plot_RGB* palette;
  size_t n_palette;
  const datamunge_plot_RGB ink = {15, 23, 42, 1.0}, branch = {100, 116, 139, 1.0};
  datamunge_plot_DiagramStroke none = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT, outline = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT,
                               branch_stroke = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  datamunge_plot_Diagram* d = NULL;
  datamunge_status st;
  const datamunge_plot_RGB clear = {0, 0, 0, 0.0};
  for (size_t i = 0; i < n; ++i) L->parents[i] = n;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_plot_TreeDiagramNode* node = &nodes[i];
    if (node->n_branch_labels != 0 && node->n_branch_labels != node->n_children)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: branch_labels must be empty or one per child");
    for (size_t k = 0; k < node->n_children; ++k) {
      const size_t c = node->children[k];
      if (c >= n || c == 0 || L->parents[c] != n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: children must be distinct non-root nodes");
      L->parents[c] = i;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    L->depth[i] = 0;
    L->x[i] = 0;
  }
  L->stack[n_stack++] = 0;
  L->stack[n_stack++] = 0;
  while (n_stack) {
    const size_t done = L->stack[--n_stack], i = L->stack[--n_stack];
    const datamunge_plot_TreeDiagramNode* node = &nodes[i];
    if (node->n_children == 0) {
      L->x[i] = next_slot++;
      L->order[n_order++] = i;
    } else if (done) {
      L->x[i] = (L->x[node->children[0]] + L->x[node->children[node->n_children - 1]]) / 2;
    } else {
      L->order[n_order++] = i;
      L->stack[n_stack++] = i;
      L->stack[n_stack++] = 1;
      for (size_t k = node->n_children; k-- > 0;) {
        const size_t c = node->children[k];
        L->depth[c] = L->depth[i] + 1;
        L->stack[n_stack++] = c;
        L->stack[n_stack++] = 0;
      }
    }
  }
  if (n_order != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: every node must be reachable from node 0");

  /* Box sizes in pixels, chosen so the diagram never re-wraps the text. */
  fs = o->font_size;
  line_height = fs * 1.3;
  widest = o->node_width * UNIT;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_plot_TreeDiagramNode* node = &nodes[i];
    datamunge_text_buffer* label = &L->labels[i];
    double text = 0, w;
    size_t lines = 1;
    int bar = 0;
    DATAMUNGE_TRY(has_bar(node->shares, node->n_shares, &bar));
    L->bars[i] = (char)bar;
    /* Lines: heading, each detail line, and an empty one for the bar; joined by newlines (a
     * final empty line stays a trailing newline, which the diagram keeps as a row). */
    DATAMUNGE_TRY(datamunge_plot_Diagram_measure_text(node->heading, fs, &w));
    text = text < w ? w : text;
    datamunge_text_append(label, node->heading);
    if (node->detail.size != 0) {
      size_t begin = 0;
      for (;;) {
        const char* nl = (const char*)memchr(node->detail.data + begin, '\n', node->detail.size - begin);
        const size_t end = nl ? (size_t)(nl - node->detail.data) : node->detail.size;
        const datamunge_text piece = {node->detail.data + begin, end - begin};
        DATAMUNGE_TRY(datamunge_plot_Diagram_measure_text(piece, fs, &w));
        text = text < w ? w : text;
        datamunge_text_append(label, (datamunge_text){"\n", 1});
        datamunge_text_append(label, piece);
        ++lines;
        if (!nl) break;
        begin = end + 1;
      }
    }
    if (bar) {
      DATAMUNGE_TRY(datamunge_plot_Diagram_measure_text((datamunge_text){"", 0}, fs, &w));
      text = text < w ? w : text;
      datamunge_text_append(label, (datamunge_text){"\n", 1});
      ++lines;
    }
    if (label->failed) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    {
      const double a = o->node_width * UNIT, b = ceil(text + 2 * PADDING + 2);
      L->width[i] = a < b ? b : a;
    }
    L->height[i] = (double)lines * line_height + 2 * PADDING;
    widest = widest < L->width[i] ? L->width[i] : widest;
    tallest = tallest < L->height[i] ? L->height[i] : tallest;
  }
  slot = widest / UNIT + SLOT_GAP;
  level = tallest / UNIT + LEVEL_GAP;
#define CX(i) (L->x[i] * slot)
#define CY(i) (-(double)L->depth[i] * level)

  DATAMUNGE_TRY(datamunge_plot_Diagram_create(UNIT, o->max_width, &d));
  if (o->n_palette) {
    palette = o->palette;
    n_palette = o->n_palette;
  } else {
    n_palette = datamunge_plot_class_palette(&palette);
  }
  none.color = clear;
  none.width = 1;
  outline.color.r = 71;
  outline.color.g = 85;
  outline.color.b = 105;
  outline.width = 0.8;
  branch_stroke.color = branch;
  branch_stroke.width = 1.6;

#define TRY_D(expr)                   \
  do {                                \
    st = (expr);                      \
    if (st != DATAMUNGE_OK) goto fail; \
  } while (0)

  /* Title, subtitle and legend above the root. */
  middle = (next_slot - 1) * slot / 2;
  top = tallest / UNIT / 2 + 0.45;
  if (o->n_legend) {
    const double swatch = fs * 0.75 / UNIT, gap = fs * 0.4 / UNIT, spacing = fs * 1.2 / UNIT;
    double total = 0, pen, y;
    for (size_t k = 0; k < o->n_legend; ++k) {
      double w;
      TRY_D(datamunge_plot_Diagram_measure_text(o->legend[k], fs * 0.9, &w));
      total += swatch + gap + w / UNIT + spacing;
    }
    total -= spacing;
    pen = middle - total / 2;
    y = top + swatch / 2;
    for (size_t k = 0; k < o->n_legend; ++k) {
      double w;
      datamunge_plot_DiagramPoint at;
      TRY_D(box(d, pen, pen + swatch, y - swatch / 2, y + swatch / 2, palette[k % n_palette], &none));
      TRY_D(datamunge_plot_Diagram_measure_text(o->legend[k], fs * 0.9, &w));
      w /= UNIT;
      at.x = pen + swatch + gap + w / 2;
      at.y = y;
      TRY_D(datamunge_plot_Diagram_text(d, at, o->legend[k], fs * 0.9, ink));
      pen += swatch + gap + w + spacing;
    }
    top += swatch + 0.35;
  }
  if (o->subtitle.size) {
    const datamunge_plot_RGB grey = {71, 85, 105, 1.0};
    datamunge_plot_DiagramPoint at;
    at.x = middle;
    at.y = top + fs * 0.45 / UNIT;
    TRY_D(datamunge_plot_Diagram_text(d, at, o->subtitle, fs * 0.9, grey));
    top += fs * 1.25 / UNIT;
  }
  if (o->title.size) {
    datamunge_plot_DiagramPoint at;
    at.x = middle;
    at.y = top + fs * 0.6 / UNIT;
    TRY_D(datamunge_plot_Diagram_text(d, at, o->title, fs * 1.25, ink));
  }

  /* Boxes in depth-first order, then bars on top of them. */
  for (size_t k = 0; k < n; ++k) {
    const size_t i = L->order[k];
    datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
    datamunge_plot_DiagramPoint at;
    char id[24];
    const datamunge_text label = {L->labels[i].data ? L->labels[i].data : "", L->labels[i].size};
    style.width = L->width[i] / UNIT;
    style.height = L->height[i] / UNIT;
    style.font_size = fs;
    style.padding = PADDING;
    style.fill = nodes[i].fill;
    style.border = nodes[i].border;
    style.ink = ink;
    at.x = CX(i);
    at.y = CY(i);
    TRY_D(datamunge_plot_Diagram_node(d, index_text(i, id), at, label, &style));
    if (!L->bars[i]) continue;
    {
      const double* shares = nodes[i].shares;
      double total = 0.0, lines, y, half_h, left, span, pen;
      for (size_t s = 0; s < nodes[i].n_shares; ++s) total = total + shares[s];
      lines = round((L->height[i] - 2 * PADDING) / line_height);
      y = CY(i) - (lines - 1) / 2 * line_height / UNIT;
      half_h = fs * 0.32 / UNIT;
      left = CX(i) - (L->width[i] / 2 - PADDING) / UNIT;
      span = (L->width[i] - 2 * PADDING) / UNIT;
      pen = left;
      for (size_t s = 0; s < nodes[i].n_shares; ++s) {
        double w;
        if (shares[s] <= 0) continue;
        w = span * shares[s] / total;
        TRY_D(box(d, pen, pen + w, y - half_h, y + half_h, palette[s % n_palette], &none));
        pen += w;
      }
      TRY_D(box(d, left, left + span, y - half_h, y + half_h, clear, &outline));
    }
  }

  /* Branches, with labels where the branch crosses the middle of the gap between levels. */
  for (size_t k = 0; k < n; ++k) {
    const size_t i = L->order[k];
    for (size_t b = 0; b < nodes[i].n_children; ++b) {
      const size_t c = nodes[i].children[b];
      char from[24], to[24];
      double y0, y1, ym, t;
      datamunge_plot_DiagramPoint at;
      const datamunge_plot_RGB label_ink = {51, 65, 85, 1.0};
      TRY_D(datamunge_plot_Diagram_link(d, index_text(i, from), index_text(c, to), (datamunge_text){"", 0},
                                        &branch_stroke));
      if (nodes[i].n_branch_labels == 0 || nodes[i].branch_labels[b].size == 0) continue;
      y0 = CY(i) - L->height[i] / UNIT / 2;
      y1 = CY(c) + L->height[c] / UNIT / 2;
      ym = (y0 + y1) / 2;
      t = (CY(i) - ym) / (CY(i) - CY(c));
      at.x = CX(i) + t * (CX(c) - CX(i));
      at.y = ym;
      TRY_D(datamunge_plot_Diagram_label(d, at, nodes[i].branch_labels[b], fs * 0.85, label_ink));
    }
  }
#undef CX
#undef CY
#undef TRY_D
  *out = d;
  return DATAMUNGE_OK;
fail:
  datamunge_plot_Diagram_free(d);
  return st;
}

datamunge_status datamunge_plot_tree_diagram(const datamunge_plot_TreeDiagramNode* nodes, size_t n,
                                            const datamunge_plot_TreeDiagramOptions* options,
                                            datamunge_plot_Diagram** out) {
  datamunge_plot_TreeDiagramOptions defaults;
  Layout L;
  datamunge_status st;
  if (!options) {
    defaults = datamunge_plot_TreeDiagramOptions_default();
    options = &defaults;
  }
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: no nodes");
  if (options->max_nodes && n > options->max_nodes)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "tree_diagram: more nodes than max_nodes");
  if (!(options->font_size > 0) || !isfinite(options->font_size) || !(options->node_width > 0) ||
      !isfinite(options->node_width) || !(options->max_width > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tree_diagram: sizes must be finite and positive");
  if (n > SIZE_MAX / (6 * sizeof(size_t) + 3 * sizeof(double) + 1 + sizeof(datamunge_text_buffer)))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(&L, 0, sizeof L);
  L.parents = (size_t*)datamunge_alloc(n * sizeof(size_t));
  L.depth = (size_t*)datamunge_alloc(n * sizeof(size_t));
  L.order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  L.stack = (size_t*)datamunge_alloc(4 * n * sizeof(size_t));
  L.x = (double*)datamunge_alloc(n * sizeof(double));
  L.width = (double*)datamunge_alloc(n * sizeof(double));
  L.height = (double*)datamunge_alloc(n * sizeof(double));
  L.bars = (char*)datamunge_alloc(n);
  L.labels = (datamunge_text_buffer*)datamunge_alloc(n * sizeof(datamunge_text_buffer));
  if (L.labels) memset(L.labels, 0, n * sizeof(datamunge_text_buffer));
  if (!L.parents || !L.depth || !L.order || !L.stack || !L.x || !L.width || !L.height || !L.bars || !L.labels)
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  else
    st = draw(nodes, n, options, &L, out);
  if (L.labels)
    for (size_t i = 0; i < n; ++i) datamunge_text_buffer_free(&L.labels[i]);
  datamunge_free(L.parents);
  datamunge_free(L.depth);
  datamunge_free(L.order);
  datamunge_free(L.stack);
  datamunge_free(L.x);
  datamunge_free(L.width);
  datamunge_free(L.height);
  datamunge_free(L.bars);
  datamunge_free(L.labels);
  return st;
}
