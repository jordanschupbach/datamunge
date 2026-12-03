/** @file diagram.c
 *  @brief Native diagrams (see diagram.h): validation, script-aware text layout, boundary
 *         anchoring, rooted-tree layout and the fitted SVG writer.
 *
 *  A literal port of the C++ graphics::Diagram: the same operations in the same order, so the
 *  geometry and the SVG bytes are identical. Numbers are written as the C++ ostream wrote them
 *  in the classic locale (std::fixed, 3 decimals; 2 in raster paths; 6 for glyph scales),
 *  locale-independently.
 */
#include <datamunge/plot/diagram.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cmu_serif_font_data.h"
#include "detail/text.h"

/* ------------------------------------------------------------------ items */

/** @brief What an item draws (C++ `Item::kind`). */
typedef enum Kind { KIND_NODE, KIND_TEXT, KIND_PATH, KIND_POLYGON, KIND_ELLIPSE, KIND_RASTER } Kind;

/** @brief One owned drawing operation; coordinates and extents are pixels. */
typedef struct Item {
  Kind kind;                              /**< What is drawn. */
  char* id;                               /**< Node identifier (NULL for none). */
  size_t id_size;                         /**< Its length. */
  datamunge_plot_DiagramPoint centre;     /**< Centre of a box, ellipse or label. */
  datamunge_plot_DiagramPoint* points;    /**< Polyline/polygon vertices, or the raster corners. */
  size_t n_points;                        /**< Number of points. */
  char* text;                             /**< The wrapped lines, concatenated. */
  size_t* line_end;                       /**< End offset of each line in text. */
  size_t n_lines;                         /**< Number of lines. */
  double width;                           /**< Pixel width of a box, ellipse or label. */
  double height;                          /**< Pixel height of a box, ellipse or label. */
  datamunge_plot_DiagramNodeStyle style;  /**< Font, padding, colours and circle setting. */
  datamunge_plot_DiagramStroke stroke;    /**< Path/outline style. */
  datamunge_plot_RGB fill;                /**< Shape fill (transparent white by default). */
  datamunge_plot_RGB* cells;              /**< Raster colours, row-major. */
  size_t n_cells;                         /**< Number of cells. */
  size_t columns;                         /**< Raster cells per row. */
} Item;

struct datamunge_plot_Diagram {
  double unit;      /**< Pixels per diagram unit. */
  double max_width; /**< Maximum output width in pixels. */
  Item* items;      /**< Items in insertion order. */
  size_t n;         /**< Number of items. */
  size_t capacity;  /**< Allocated items. */
};

static const datamunge_plot_DiagramStroke kDefaultStroke = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
static const datamunge_plot_DiagramNodeStyle kDefaultStyle = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
static const datamunge_plot_RGB kDefaultInk = {15, 23, 42, 1.0};

datamunge_plot_DiagramStroke datamunge_plot_DiagramStroke_default(void) { return kDefaultStroke; }
datamunge_plot_DiagramNodeStyle datamunge_plot_DiagramNodeStyle_default(void) { return kDefaultStyle; }

/** @brief An item with the C++ member defaults. */
static Item item_init(Kind kind) {
  Item item;
  memset(&item, 0, sizeof item);
  item.kind = kind;
  item.style = kDefaultStyle;
  item.stroke = kDefaultStroke;
  item.fill.r = 255;
  item.fill.g = 255;
  item.fill.b = 255;
  item.fill.alpha = 0.0;
  return item;
}

static void item_free(Item* item) {
  datamunge_free(item->id);
  datamunge_free(item->points);
  datamunge_free(item->text);
  datamunge_free(item->line_end);
  datamunge_free(item->cells);
}

/** @brief Appends @p item (taking its storage); frees it on failure. */
static datamunge_status push_item(datamunge_plot_Diagram* d, Item* item) {
  if (d->n == d->capacity) {
    const size_t grown = d->capacity ? 2 * d->capacity : 8;
    Item* items;
    if (grown > SIZE_MAX / sizeof(Item)) {
      item_free(item);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    items = (Item*)datamunge_realloc(d->items, grown * sizeof(Item));
    if (!items) {
      item_free(item);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    d->items = items;
    d->capacity = grown;
  }
  d->items[d->n++] = *item;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ validation */

static datamunge_status check_point(datamunge_plot_DiagramPoint p) {
  if (!isfinite(p.x) || !isfinite(p.y))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: coordinates must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status positive(double value) {
  if (!isfinite(value) || value <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: sizes must be positive and finite");
  return DATAMUNGE_OK;
}

static datamunge_status check_color(datamunge_plot_RGB color) {
  if (!isfinite(color.alpha)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: opacity must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status check_stroke(const datamunge_plot_DiagramStroke* stroke) {
  DATAMUNGE_TRY(positive(stroke->width));
  return check_color(stroke->color);
}

/* ------------------------------------------------------------------ text layout */

/** @brief One embedded-font glyph with its script transform. */
typedef struct LabelGlyph {
  size_t index; /**< Glyph-table index. */
  double scale; /**< Relative size: 0.7 for a script, 1 otherwise. */
  double shift; /**< Baseline shift in ems, positive downwards. */
} LabelGlyph;

/** @brief Decodes the next character of @p s at *@p i (lenient UTF-8: a truncated sequence
 *         keeps the bits read so far, a stray byte is its own code point) and maps Unicode
 *         sub/superscripts and script ell onto base glyphs. */
static LabelGlyph next_glyph(const char* s, size_t n, size_t* i) {
  const unsigned lead = (unsigned char)s[(*i)++];
  uint32_t cp = lead;
  int remaining = 0;
  LabelGlyph g;
  if ((lead & 0xe0u) == 0xc0u) {
    cp = lead & 0x1fu;
    remaining = 1;
  } else if ((lead & 0xf0u) == 0xe0u) {
    cp = lead & 0x0fu;
    remaining = 2;
  } else if ((lead & 0xf8u) == 0xf0u) {
    cp = lead & 0x07u;
    remaining = 3;
  }
  while (remaining-- > 0 && *i < n) cp = (cp << 6) | ((unsigned char)s[(*i)++] & 0x3fu);
  g.scale = 1;
  g.shift = 0;
  if (cp >= 0x2080u && cp <= 0x2089u) { /* subscript digits */
    cp = (uint32_t)'0' + cp - 0x2080u;
    g.scale = .7;
    g.shift = .25;
  } else if (cp == 0x2070u || (cp >= 0x2074u && cp <= 0x2079u)) { /* superscript 0, 4-9 */
    cp = (uint32_t)'0' + cp - 0x2070u;
    g.scale = .7;
    g.shift = -.4;
  } else if (cp == 0xB9u || cp == 0xB2u || cp == 0xB3u) { /* superscript 1-3 */
    cp = cp == 0xB9u ? (uint32_t)'1' : cp == 0xB2u ? (uint32_t)'2' : (uint32_t)'3';
    g.scale = .7;
    g.shift = -.4;
  } else if (cp == 0x207Bu || cp == 0x207Au || cp == 0x1D40u) { /* superscript minus, plus, T */
    cp = cp == 0x207Bu ? 0x2212u : cp == 0x207Au ? (uint32_t)'+' : (uint32_t)'T';
    g.scale = .7;
    g.shift = -.4;
  } else if (cp == 0x2113u) { /* script ell */
    cp = (uint32_t)'l';
  }
  g.index = datamunge_plot_detail_glyph_index(cp);
  return g;
}

/** @brief Width in pixels, summing the glyph advances in the same order as the SVG writer. */
static double text_width(const char* s, size_t n, double size) {
  double width = 0;
  size_t i = 0;
  while (i < n) {
    const LabelGlyph g = next_glyph(s, n, &i);
    width += datamunge_plot_cmu_serif_glyphs[g.index].advance * size * g.scale / 1000;
  }
  return width;
}

/** @brief Wrapped lines under construction: concatenated text plus line ends. */
typedef struct Lines {
  datamunge_text_buffer text; /**< Concatenated lines. */
  size_t* end;                /**< End offset of each line. */
  size_t n;                   /**< Number of lines. */
  size_t capacity;            /**< Allocated ends. */
  int failed;                 /**< Allocation failed. */
} Lines;

static void lines_push(Lines* l, const char* s, size_t n) {
  if (l->failed) return;
  if (l->n == l->capacity) {
    const size_t grown = l->capacity ? 2 * l->capacity : 4;
    size_t* end = (size_t*)datamunge_realloc(l->end, grown * sizeof(size_t));
    if (!end) {
      l->failed = 1;
      return;
    }
    l->end = end;
    l->capacity = grown;
  }
  datamunge_text_append(&l->text, (datamunge_text){s, n});
  if (l->text.failed) {
    l->failed = 1;
    return;
  }
  l->end[l->n++] = l->text.size;
}

/** @brief White space as the classic-locale `operator>>` sees it. */
static int classic_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\v' || c == '\f' || c == '\r';
}

/** @brief Splits @p label at newlines (std::getline) and wraps each line wider than @p width at
 *         white space (words joined by one space); an empty label or a trailing newline adds an
 *         empty line. Infinite width disables wrapping. */
static datamunge_status make_lines(const char* label, size_t size, double font, double width, Lines* out) {
  datamunge_text_buffer current = {0}, candidate = {0};
  size_t pos = 0;
  memset(out, 0, sizeof *out);
  while (pos < size && !out->failed) {
    const char* nl = (const char*)memchr(label + pos, '\n', size - pos);
    const size_t stop = nl ? (size_t)(nl - label) : size;
    const char* line = label + pos;
    const size_t len = stop - pos;
    pos = nl ? stop + 1 : size;
    if (!isfinite(width) || text_width(line, len, font) <= width) {
      lines_push(out, line, len);
      continue;
    }
    current.size = 0;
    for (size_t k = 0; k < len;) {
      size_t w;
      while (k < len && classic_space(line[k])) ++k;
      if (k == len) break;
      w = k;
      while (k < len && !classic_space(line[k])) ++k;
      candidate.size = 0;
      if (current.size != 0) {
        datamunge_text_append(&candidate, (datamunge_text){current.data, current.size});
        datamunge_text_append(&candidate, (datamunge_text){" ", 1});
      }
      datamunge_text_append(&candidate, (datamunge_text){line + w, k - w});
      if (candidate.failed) {
        out->failed = 1;
        break;
      }
      if (current.size != 0 && text_width(candidate.data, candidate.size, font) > width) {
        lines_push(out, current.data, current.size);
        current.size = 0;
        datamunge_text_append(&current, (datamunge_text){line + w, k - w});
      } else {
        current.size = 0;
        datamunge_text_append(&current, (datamunge_text){candidate.data, candidate.size});
      }
      if (current.failed) out->failed = 1;
    }
    lines_push(out, current.size ? current.data : "", current.size);
  }
  if (out->n == 0 || (size != 0 && label[size - 1] == '\n')) lines_push(out, "", 0);
  datamunge_text_buffer_free(&current);
  datamunge_text_buffer_free(&candidate);
  if (out->failed) {
    datamunge_text_buffer_free(&out->text);
    datamunge_free(out->end);
    memset(out, 0, sizeof *out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Moves @p l into @p item (text stays NULL when every line is empty). */
static void take_lines(Item* item, Lines* l) {
  item->text = l->text.data; /* NULL when every line is empty */
  item->line_end = l->end;
  item->n_lines = l->n;
  memset(l, 0, sizeof *l);
}

static const char* line_at(const Item* item, size_t k, size_t* n) {
  const size_t begin = k ? item->line_end[k - 1] : 0;
  *n = item->line_end[k] - begin;
  return item->text ? item->text + begin : "";
}

static double max_line_width(const Item* item, double font) {
  double width = 0;
  for (size_t k = 0; k < item->n_lines; ++k) {
    size_t n;
    const char* s = line_at(item, k, &n);
    const double w = text_width(s, n, font);
    width = width < w ? w : width;
  }
  return width;
}

/* ------------------------------------------------------------------ construction */

datamunge_status datamunge_plot_Diagram_create(double unit_pixels, double max_width, datamunge_plot_Diagram** out) {
  datamunge_plot_Diagram* d;
  DATAMUNGE_TRY(positive(unit_pixels));
  DATAMUNGE_TRY(positive(max_width));
  d = (datamunge_plot_Diagram*)datamunge_alloc(sizeof *d);
  if (!d) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  d->unit = unit_pixels;
  d->max_width = max_width;
  d->items = NULL;
  d->n = d->capacity = 0;
  *out = d;
  return DATAMUNGE_OK;
}

void datamunge_plot_Diagram_free(datamunge_plot_Diagram* d) {
  if (!d) return;
  for (size_t i = 0; i < d->n; ++i) item_free(&d->items[i]);
  datamunge_free(d->items);
  datamunge_free(d);
}

/** @brief Copies @p n bytes (NULL source or zero size gives NULL). */
static int dup_bytes(const void* src, size_t n, void** out) {
  *out = NULL;
  if (!src || n == 0) return 1;
  *out = datamunge_alloc(n);
  if (!*out) return 0;
  memcpy(*out, src, n);
  return 1;
}

datamunge_status datamunge_plot_Diagram_clone(const datamunge_plot_Diagram* d, datamunge_plot_Diagram** out) {
  datamunge_plot_Diagram* c;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(d->unit, d->max_width, &c));
  if (d->n) {
    c->items = (Item*)datamunge_alloc(d->n * sizeof(Item));
    if (!c->items) {
      datamunge_free(c);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    c->capacity = d->n;
  }
  for (size_t i = 0; i < d->n; ++i) {
    const Item* s = &d->items[i];
    Item t = *s;
    void *id, *points, *text, *ends, *cells;
    const size_t text_size = s->n_lines ? s->line_end[s->n_lines - 1] + 1 : 0;
    const int ok = dup_bytes(s->id, s->id ? s->id_size + 1 : 0, &id) &
                   dup_bytes(s->points, s->n_points * sizeof *s->points, &points) &
                   dup_bytes(s->text, s->text ? text_size : 0, &text) &
                   dup_bytes(s->line_end, s->n_lines * sizeof *s->line_end, &ends) &
                   dup_bytes(s->cells, s->n_cells * sizeof *s->cells, &cells);
    t.id = (char*)id;
    t.points = (datamunge_plot_DiagramPoint*)points;
    t.text = (char*)text;
    t.line_end = (size_t*)ends;
    t.cells = (datamunge_plot_RGB*)cells;
    if (!ok) {
      item_free(&t);
      datamunge_plot_Diagram_free(c);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    c->items[c->n++] = t;
  }
  *out = c;
  return DATAMUNGE_OK;
}

double datamunge_plot_Diagram_unit(const datamunge_plot_Diagram* d) { return d->unit; }
double datamunge_plot_Diagram_max_width(const datamunge_plot_Diagram* d) { return d->max_width; }
size_t datamunge_plot_Diagram_item_count(const datamunge_plot_Diagram* d) { return d->n; }

/** @brief Index of the first node named @p id, or SIZE_MAX. */
static size_t find_node(const datamunge_plot_Diagram* d, datamunge_text id) {
  for (size_t i = 0; i < d->n; ++i) {
    const Item* item = &d->items[i];
    if (item->kind == KIND_NODE && item->id_size == id.size && (id.size == 0 || memcmp(item->id, id.data, id.size) == 0))
      return i;
  }
  return SIZE_MAX;
}

/** @brief Validates a node style (C++ node() checks after the centre). */
static datamunge_status check_style(const datamunge_plot_DiagramNodeStyle* style) {
  DATAMUNGE_TRY(positive(style->width));
  DATAMUNGE_TRY(positive(style->height));
  DATAMUNGE_TRY(positive(style->font_size));
  if (!isfinite(style->padding) || style->padding < 0 || !isfinite(style->corner_radius) || style->corner_radius < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "Diagram: padding and corner radius must be finite and nonnegative");
  DATAMUNGE_TRY(check_color(style->fill));
  DATAMUNGE_TRY(check_color(style->border));
  return check_color(style->ink);
}

/** @brief Appends a validated node (the id is unique). */
static datamunge_status append_node(datamunge_plot_Diagram* d, datamunge_text id, datamunge_plot_DiagramPoint centre,
                                    datamunge_text label, const datamunge_plot_DiagramNodeStyle* style) {
  Item item = item_init(KIND_NODE);
  Lines lines;
  double width, wrap = style->width * d->unit - 2 * style->padding, block;
  void* id_copy;
  wrap = 1.0 < wrap ? wrap : 1.0;
  DATAMUNGE_TRY(make_lines(label.data, label.size, style->font_size, wrap, &lines));
  take_lines(&item, &lines);
  id_copy = datamunge_alloc(id.size + 1);
  if (!id_copy) {
    item_free(&item);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memcpy(id_copy, id.data, id.size);
  ((char*)id_copy)[id.size] = '\0';
  item.id = (char*)id_copy;
  item.id_size = id.size;
  item.centre.x = centre.x * d->unit;
  item.centre.y = centre.y * d->unit;
  item.style = *style;
  item.fill = style->fill;
  item.stroke.color = style->border;
  width = max_line_width(&item, style->font_size);
  {
    const double a = style->width * d->unit, b = width + 2 * style->padding;
    item.width = a < b ? b : a;
  }
  {
    const double a = style->height * d->unit,
                 b = (double)item.n_lines * style->font_size * 1.3 + 2 * style->padding;
    item.height = a < b ? b : a;
  }
  if (style->circle) {
    /* std::max({width, height, hypot(...) + 2 padding}): the first largest. */
    double diameter = item.width;
    block = hypot(width, (double)item.n_lines * style->font_size * 1.3) + 2 * style->padding;
    if (diameter < item.height) diameter = item.height;
    if (diameter < block) diameter = block;
    item.width = item.height = diameter;
  }
  return push_item(d, &item);
}

datamunge_status datamunge_plot_Diagram_node(datamunge_plot_Diagram* d, datamunge_text id,
                                            datamunge_plot_DiagramPoint centre, datamunge_text label,
                                            const datamunge_plot_DiagramNodeStyle* style) {
  if (!style) style = &kDefaultStyle;
  DATAMUNGE_TRY(check_point(centre));
  DATAMUNGE_TRY(check_style(style));
  if (id.size == 0 || find_node(d, id) != SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: node ids must be nonempty and unique");
  return append_node(d, id, centre, label, style);
}

datamunge_status datamunge_plot_Diagram_text(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint centre,
                                            datamunge_text label, double font_size, datamunge_plot_RGB ink) {
  Item item;
  Lines lines;
  DATAMUNGE_TRY(check_point(centre));
  DATAMUNGE_TRY(positive(font_size));
  DATAMUNGE_TRY(check_color(ink));
  item = item_init(KIND_TEXT);
  item.centre.x = centre.x * d->unit;
  item.centre.y = centre.y * d->unit;
  item.style.font_size = font_size;
  item.style.ink = ink;
  DATAMUNGE_TRY(make_lines(label.data, label.size, font_size, INFINITY, &lines));
  take_lines(&item, &lines);
  item.width = max_line_width(&item, font_size);
  item.height = (double)item.n_lines * font_size * 1.3;
  return push_item(d, &item);
}

datamunge_status datamunge_plot_Diagram_label(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint centre,
                                             datamunge_text label, double font_size, datamunge_plot_RGB ink) {
  static const datamunge_plot_RGB white = {255, 255, 255, 1.0};
  DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, centre, label, font_size, ink));
  d->items[d->n - 1].fill = white;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_Diagram_path(datamunge_plot_Diagram* d, const datamunge_plot_DiagramPoint* points,
                                            size_t n, const datamunge_plot_DiagramStroke* stroke) {
  Item item;
  datamunge_plot_DiagramPoint* copy = NULL;
  size_t kept = 0;
  if (!stroke) stroke = &kDefaultStroke;
  DATAMUNGE_TRY(check_stroke(stroke));
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(check_point(points[i]));
  if (n) {
    if (n > SIZE_MAX / sizeof *copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    copy = (datamunge_plot_DiagramPoint*)datamunge_alloc(n * sizeof *copy);
    if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  /* Scale, then drop adjacent repeats (std::unique). */
  for (size_t i = 0; i < n; ++i) {
    datamunge_plot_DiagramPoint p;
    p.x = points[i].x * d->unit;
    p.y = points[i].y * d->unit;
    if (kept && copy[kept - 1].x == p.x && copy[kept - 1].y == p.y) continue;
    copy[kept++] = p;
  }
  if (kept < 2) {
    datamunge_free(copy);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: a path needs two distinct points");
  }
  item = item_init(KIND_PATH);
  item.points = copy;
  item.n_points = kept;
  item.stroke = *stroke;
  return push_item(d, &item);
}

/** @brief Copies @p n points scaled by the unit size. */
static datamunge_status scaled_points(const datamunge_plot_Diagram* d, const datamunge_plot_DiagramPoint* points,
                                      size_t n, datamunge_plot_DiagramPoint** out) {
  datamunge_plot_DiagramPoint* copy;
  if (n > SIZE_MAX / sizeof *copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  copy = (datamunge_plot_DiagramPoint*)datamunge_alloc(n * sizeof *copy);
  if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) {
    copy[i].x = points[i].x * d->unit;
    copy[i].y = points[i].y * d->unit;
  }
  *out = copy;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_Diagram_polygon(datamunge_plot_Diagram* d, const datamunge_plot_DiagramPoint* points,
                                               size_t n, datamunge_plot_RGB fill,
                                               const datamunge_plot_DiagramStroke* stroke) {
  Item item;
  if (!stroke) stroke = &kDefaultStroke;
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: a polygon needs three vertices");
  DATAMUNGE_TRY(check_color(fill));
  DATAMUNGE_TRY(check_stroke(stroke));
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(check_point(points[i]));
  item = item_init(KIND_POLYGON);
  DATAMUNGE_TRY(scaled_points(d, points, n, &item.points));
  item.n_points = n;
  item.stroke = *stroke;
  item.fill = fill;
  return push_item(d, &item);
}

datamunge_status datamunge_plot_Diagram_raster(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint top_left,
                                              double cell_width, double cell_height, size_t columns,
                                              const datamunge_plot_RGB* cells, size_t n) {
  Item item;
  double rows;
  DATAMUNGE_TRY(check_point(top_left));
  DATAMUNGE_TRY(positive(cell_width));
  DATAMUNGE_TRY(positive(cell_height));
  if (columns == 0 || n == 0 || n % columns != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: raster cells must fill whole rows");
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(check_color(cells[i]));
  rows = (double)(n / columns);
  item = item_init(KIND_RASTER);
  item.points = (datamunge_plot_DiagramPoint*)datamunge_alloc(2 * sizeof *item.points);
  {
    void* copy = NULL;
    const int ok = item.points && n <= SIZE_MAX / sizeof *cells && dup_bytes(cells, n * sizeof *cells, &copy);
    item.cells = (datamunge_plot_RGB*)copy;
    if (!ok) {
      item_free(&item);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  item.n_points = 2;
  item.points[0].x = top_left.x * d->unit;
  item.points[0].y = top_left.y * d->unit;
  item.points[1].x = (top_left.x + cell_width * (double)columns) * d->unit;
  item.points[1].y = (top_left.y - cell_height * rows) * d->unit;
  item.n_cells = n;
  item.columns = columns;
  return push_item(d, &item);
}

datamunge_status datamunge_plot_Diagram_ellipse(datamunge_plot_Diagram* d, datamunge_plot_DiagramPoint centre,
                                               double radius_x, double radius_y, datamunge_plot_RGB fill,
                                               const datamunge_plot_DiagramStroke* stroke) {
  Item item;
  if (!stroke) stroke = &kDefaultStroke;
  DATAMUNGE_TRY(check_point(centre));
  DATAMUNGE_TRY(positive(radius_x));
  DATAMUNGE_TRY(positive(radius_y));
  DATAMUNGE_TRY(check_color(fill));
  DATAMUNGE_TRY(check_stroke(stroke));
  item = item_init(KIND_ELLIPSE);
  item.centre.x = centre.x * d->unit;
  item.centre.y = centre.y * d->unit;
  item.width = 2 * radius_x * d->unit;
  item.height = 2 * radius_y * d->unit;
  item.stroke = *stroke;
  item.fill = fill;
  return push_item(d, &item);
}

/** @brief Point on the boundary of node @p item along (dx, dy), in diagram units. */
static datamunge_plot_DiagramPoint boundary(const datamunge_plot_Diagram* d, const Item* item, double sign, double dx,
                                            double dy) {
  datamunge_plot_DiagramPoint p;
  double t;
  if (item->style.circle) {
    t = item->width / (2 * hypot(dx, dy));
  } else {
    const double a = 2 * fabs(dx) / item->width, b = 2 * fabs(dy) / item->height;
    t = 1 / (a < b ? b : a);
  }
  p.x = (item->centre.x + sign * dx * t) / d->unit;
  p.y = (item->centre.y + sign * dy * t) / d->unit;
  return p;
}

/** @brief Joins nodes @p a and @p b (item indices) as Diagram::connect() does. */
static datamunge_status connect_nodes(datamunge_plot_Diagram* d, size_t ia, size_t ib, datamunge_text label,
                                      const datamunge_plot_DiagramStroke* stroke, bool arrow) {
  datamunge_plot_DiagramPoint ends[2], start, end;
  datamunge_plot_DiagramStroke s = *stroke;
  const Item* a = &d->items[ia];
  const Item* b = &d->items[ib];
  const double dx = b->centre.x - a->centre.x, dy = b->centre.y - a->centre.y;
  if (dx == 0 && dy == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: edge nodes must have different centres");
  start = boundary(d, a, 1, dx, dy);
  end = boundary(d, b, -1, dx, dy);
  if ((end.x - start.x) * dx + (end.y - start.y) * dy <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: connected node boxes overlap");
  s.arrow = arrow;
  ends[0] = start;
  ends[1] = end;
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, ends, 2, &s));
  if (label.size != 0) {
    static const datamunge_plot_RGB white = {255, 255, 255, 1.0};
    const double length = hypot(dx, dy);
    datamunge_plot_DiagramPoint at;
    at.x = (start.x + end.x) / 2 - dy / length * .34;
    at.y = (start.y + end.y) / 2 + dx / length * .34;
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, label, 16, kDefaultInk));
    d->items[d->n - 1].fill = white;
  }
  return DATAMUNGE_OK;
}

static datamunge_status connect(datamunge_plot_Diagram* d, datamunge_text from, datamunge_text to,
                                datamunge_text label, const datamunge_plot_DiagramStroke* stroke, bool arrow) {
  size_t a, b;
  if (!stroke) stroke = &kDefaultStroke;
  DATAMUNGE_TRY(check_stroke(stroke));
  a = find_node(d, from);
  if (a == SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: unknown node %.*s", (int)from.size, from.data);
  b = find_node(d, to);
  if (b == SIZE_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram: unknown node %.*s", (int)to.size, to.data);
  return connect_nodes(d, a, b, label, stroke, arrow);
}

datamunge_status datamunge_plot_Diagram_edge(datamunge_plot_Diagram* d, datamunge_text from, datamunge_text to,
                                            datamunge_text label, const datamunge_plot_DiagramStroke* stroke) {
  return connect(d, from, to, label, stroke, true);
}

datamunge_status datamunge_plot_Diagram_link(datamunge_plot_Diagram* d, datamunge_text from, datamunge_text to,
                                            datamunge_text label, const datamunge_plot_DiagramStroke* stroke) {
  return connect(d, from, to, label, stroke, false);
}

datamunge_status datamunge_plot_Diagram_measure_text(datamunge_text line, double font_size, double* out) {
  DATAMUNGE_TRY(positive(font_size));
  *out = text_width(line.data, line.size, font_size);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ SVG writer */

/** @brief Output buffer with number formatting as the classic-locale ostream. */
typedef datamunge_text_buffer Out;

static void put(Out* o, const char* s) { datamunge_text_append(o, (datamunge_text){s, strlen(s)}); }
static void put_n(Out* o, const char* s, size_t n) { datamunge_text_append(o, (datamunge_text){s, n}); }
static void put_c(Out* o, char c) { datamunge_text_append(o, (datamunge_text){&c, 1}); }

/** @brief Decimal integer (ostream << integer). */
static void put_i(Out* o, long long v) {
  char tmp[24];
  size_t k = sizeof tmp;
  unsigned long long u = v < 0 ? 0ULL - (unsigned long long)v : (unsigned long long)v;
  do {
    tmp[--k] = (char)('0' + (int)(u % 10));
    u /= 10;
  } while (u);
  if (v < 0) tmp[--k] = '-';
  put_n(o, tmp + k, sizeof tmp - k);
}

static void put_u(Out* o, size_t v) {
  char tmp[24];
  size_t k = sizeof tmp;
  do {
    tmp[--k] = (char)('0' + (int)(v % 10));
    v /= 10;
  } while (v);
  put_n(o, tmp + k, sizeof tmp - k);
}

/** @brief `%.<digits>f` of @p v, as std::fixed with that precision prints it.
 *
 *  Fast path: with an x87-or-wider long double (64+ mantissa bits), v * 10^digits is exact for
 *  digits <= 3 (53 + 10 bits), so rounding that product to an integer in the current
 *  (round-to-nearest-even) mode gives exactly the digits printf would produce. Anything else
 *  (other precisions, huge or non-finite values, narrower long double) uses
 *  datamunge_text_snprintf. */
static void put_fixed(Out* o, double v, int digits) {
  char tmp[512];
  int n;
#if LDBL_MANT_DIG >= 64
  if ((digits == 3 || digits == 2) && fabs(v) < 1e15) {
    const long double scale = digits == 3 ? 1000.0L : 100.0L;
    const long double r = rintl((long double)v * scale);
    unsigned long long u = (unsigned long long)fabsl(r);
    const unsigned long long div = digits == 3 ? 1000ULL : 100ULL;
    unsigned long long whole = u / div, frac = u % div;
    size_t k = sizeof tmp;
    for (int i = 0; i < digits; ++i) {
      tmp[--k] = (char)('0' + (int)(frac % 10));
      frac /= 10;
    }
    tmp[--k] = '.';
    do {
      tmp[--k] = (char)('0' + (int)(whole % 10));
      whole /= 10;
    } while (whole);
    if (signbit(v)) tmp[--k] = '-';
    put_n(o, tmp + k, sizeof tmp - k);
    return;
  }
#endif
  n = datamunge_text_snprintf(tmp, sizeof tmp, "%.*f", digits, v);
  if (n < 0) {
    o->failed = 1;
    return;
  }
  put_n(o, tmp, (size_t)n < sizeof tmp ? (size_t)n : sizeof tmp - 1);
}

static void put_f3(Out* o, double v) { put_fixed(o, v, 3); }

static double clamp01(double v) {
  const double t = v < 0.0 ? 0.0 : v;
  return 1.0 < t ? 1.0 : t;
}

static int clamp_channel(int v) {
  const int t = v < 0 ? 0 : v;
  return 255 < t ? 255 : t;
}

/** @brief CSS rgb() with clamped channels. */
static void put_css(Out* o, datamunge_plot_RGB c) {
  put(o, "rgb(");
  put_i(o, clamp_channel(c.r));
  put_c(o, ',');
  put_i(o, clamp_channel(c.g));
  put_c(o, ',');
  put_i(o, clamp_channel(c.b));
  put_c(o, ')');
}

/** @brief XML-escaped text. */
static void put_escaped(Out* o, const char* s, size_t n) {
  size_t run = 0;
  for (size_t i = 0; i < n; ++i) {
    const char* rep = NULL;
    switch (s[i]) {
      case '&': rep = "&amp;"; break;
      case '<': rep = "&lt;"; break;
      case '>': rep = "&gt;"; break;
      case '"': rep = "&quot;"; break;
      case '\'': rep = "&apos;"; break;
      default: break;
    }
    if (rep) {
      put_n(o, s + run, i - run);
      put(o, rep);
      run = i + 1;
    }
  }
  put_n(o, s + run, n - run);
}

/** @brief Reusable SVG path of glyph @p index from the font's outlines. */
static void put_glyph_path(Out* o, size_t index) {
  const datamunge_plot_CmuSerifGlyph* glyph = &datamunge_plot_cmu_serif_glyphs[index];
  const int16_t* points = datamunge_plot_cmu_serif_points + 2U * glyph->point_begin;
  size_t next = 0;
  put(o, "<path id=\"dm-g-");
  put_u(o, index);
  put(o, "\" d=\"");
  for (uint32_t i = 0; i < glyph->op_count; ++i) {
    const unsigned op = datamunge_plot_cmu_serif_ops[glyph->op_begin + i];
    const char command = op == DATAMUNGE_PLOT_CMU_SERIF_MOVE    ? 'M'
                         : op == DATAMUNGE_PLOT_CMU_SERIF_LINE  ? 'L'
                         : op == DATAMUNGE_PLOT_CMU_SERIF_QUAD  ? 'Q'
                         : op == DATAMUNGE_PLOT_CMU_SERIF_CUBIC ? 'C'
                                                                : 'Z';
    const int count = op == DATAMUNGE_PLOT_CMU_SERIF_CLOSE   ? 0
                      : op == DATAMUNGE_PLOT_CMU_SERIF_CUBIC ? 3
                      : op == DATAMUNGE_PLOT_CMU_SERIF_QUAD  ? 2
                                                             : 1;
    put_c(o, command);
    for (int j = 0; j < count; ++j, ++next) {
      put_i(o, points[2 * next]);
      put_c(o, ' ');
      put_i(o, points[2 * next + 1]);
      put_c(o, ' ');
    }
  }
  put(o, "\"/>\n");
}

/** @brief Fitted frame: x offset, y flip. */
typedef struct Frame {
  double left; /**< Pixel x of the left edge. */
  double top;  /**< Pixel y of the top edge. */
} Frame;

static double px(const Frame* f, double x) { return x - f->left; }
static double py(const Frame* f, double y) { return f->top - y; }

/** @brief Fill and stroke attributes. */
static void put_paint(Out* o, const Item* item) {
  put(o, " fill=\"");
  put_css(o, item->fill);
  put(o, "\" fill-opacity=\"");
  put_f3(o, clamp01(item->fill.alpha));
  put(o, "\" stroke=\"");
  put_css(o, item->stroke.color);
  put(o, "\" stroke-opacity=\"");
  put_f3(o, clamp01(item->stroke.color.alpha));
  put(o, "\" stroke-width=\"");
  put_f3(o, item->stroke.width);
  put(o, "\" stroke-linejoin=\"round\"");
  if (item->stroke.dashed) put(o, " stroke-dasharray=\"6 4\"");
}

/** @brief One colour's run rectangles of a raster, in first-seen order. */
typedef struct Run {
  int key;                    /**< (r << 16) | (g << 8) | b. */
  datamunge_text_buffer data; /**< Path data. */
} Run;

static int write_raster(Out* o, const Frame* f, const Item* item) {
  const double x0 = px(f, item->points[0].x), y0 = py(f, item->points[0].y);
  const size_t cols = item->columns, rows = item->n_cells / cols;
  const double cw = (item->points[1].x - item->points[0].x) / (double)cols,
               ch = (item->points[0].y - item->points[1].y) / (double)rows;
  /* Rectangles overlap their right and lower neighbours by a fraction of a pixel so
   * anti-aliasing leaves no hairline seams between cells. */
  const double overlap = 0.35;
  Run* runs = NULL;
  size_t n_runs = 0, cap_runs = 0, last = 0;
  int ok = 1;
  for (size_t r = 0; r < rows && ok; ++r)
    for (size_t c = 0; c < cols && ok;) {
      const datamunge_plot_RGB* a = &item->cells[r * cols + c];
      size_t e = c + 1, it;
      int key;
      while (e < cols) {
        const datamunge_plot_RGB* b = &item->cells[r * cols + e];
        if (b->r != a->r || b->g != a->g || b->b != a->b) break;
        ++e;
      }
      key = (int)(((unsigned)a->r << 16) | ((unsigned)a->g << 8) | (unsigned)a->b);
      if (n_runs && runs[last].key == key) {
        it = last;
      } else {
        for (it = 0; it < n_runs && runs[it].key != key; ++it) {
        }
        if (it == n_runs) {
          if (n_runs == cap_runs) {
            const size_t grown = cap_runs ? 2 * cap_runs : 16;
            Run* more = (Run*)datamunge_realloc(runs, grown * sizeof *runs);
            if (!more) {
              ok = 0;
              break;
            }
            runs = more;
            cap_runs = grown;
          }
          runs[n_runs].key = key;
          memset(&runs[n_runs].data, 0, sizeof runs[n_runs].data);
          ++n_runs;
        }
      }
      last = it;
      {
        datamunge_text_buffer* dd = &runs[it].data;
        const double w = (double)(e - c) * cw + overlap;
        put_c(dd, 'M');
        put_fixed(dd, x0 + (double)c * cw, 2);
        put_c(dd, ' ');
        put_fixed(dd, y0 + (double)r * ch, 2);
        put_c(dd, 'h');
        put_fixed(dd, w, 2);
        put_c(dd, 'v');
        put_fixed(dd, ch + overlap, 2);
        put_c(dd, 'h');
        put_fixed(dd, -w, 2);
        put_c(dd, 'z');
        if (dd->failed) ok = 0;
      }
      c = e;
    }
  for (size_t k = 0; k < n_runs; ++k) {
    if (ok) {
      const int key = runs[k].key;
      put(o, "<path d=\"");
      put_n(o, runs[k].data.data ? runs[k].data.data : "", runs[k].data.size);
      put(o, "\" fill=\"rgb(");
      put_i(o, key >> 16);
      put_c(o, ',');
      put_i(o, (key >> 8) & 255);
      put_c(o, ',');
      put_i(o, key & 255);
      put(o, ")\"/>\n");
    }
    datamunge_text_buffer_free(&runs[k].data);
  }
  datamunge_free(runs);
  return ok;
}

static void write_poly(Out* o, const Frame* f, const Item* item) {
  put(o, item->kind == KIND_PATH ? "<polyline points=\"" : "<polygon points=\"");
  for (size_t i = 0; i < item->n_points; ++i) {
    put_f3(o, px(f, item->points[i].x));
    put_c(o, ',');
    put_f3(o, py(f, item->points[i].y));
    put_c(o, ' ');
  }
  put_c(o, '"');
  put_paint(o, item);
  put(o, "/>\n");
  if (item->kind == KIND_PATH && item->stroke.arrow) {
    const datamunge_plot_DiagramPoint tip = item->points[item->n_points - 1],
                                      previous = item->points[item->n_points - 2];
    const double length = hypot(tip.x - previous.x, tip.y - previous.y);
    const double dx = (tip.x - previous.x) / length, dy = (tip.y - previous.y) / length;
    const double a = 10.0 + item->stroke.width, b = length * .7;
    const double size = b < a ? b : a;
    put(o, "<polygon points=\"");
    put_f3(o, px(f, tip.x));
    put_c(o, ',');
    put_f3(o, py(f, tip.y));
    put_c(o, ' ');
    put_f3(o, px(f, tip.x - size * dx - size * .42 * dy));
    put_c(o, ',');
    put_f3(o, py(f, tip.y - size * dy + size * .42 * dx));
    put_c(o, ' ');
    put_f3(o, px(f, tip.x - size * dx + size * .42 * dy));
    put_c(o, ',');
    put_f3(o, py(f, tip.y - size * dy - size * .42 * dx));
    put(o, "\" fill=\"");
    put_css(o, item->stroke.color);
    put(o, "\" fill-opacity=\"");
    put_f3(o, clamp01(item->stroke.color.alpha));
    put(o, "\"/>\n");
  }
}

/** @brief Selectable invisible text plus glyph outlines for every line of @p item. */
static void write_lines(Out* o, const Frame* f, const Item* item) {
  const double fs = item->style.font_size;
  for (size_t i = 0; i < item->n_lines; ++i) {
    size_t n;
    const char* s = line_at(item, i, &n);
    const double baseline =
        py(f, item->centre.y) + ((double)i - (double)(item->n_lines - 1) / 2.0) * fs * 1.3 + fs * .32;
    double pen, last_scale = NAN;
    char scale_text[1024]; /* two %.6f of any double */
    size_t scale_size = 0;
    /* Keep selectable source text; visible outlines use the exact measured font. */
    put(o, "<text aria-hidden=\"true\" opacity=\"0\" x=\"");
    put_f3(o, px(f, item->centre.x));
    put(o, "\" y=\"");
    put_f3(o, baseline);
    put(o, "\" text-anchor=\"middle\" font-size=\"");
    put_f3(o, fs);
    put(o, "\" fill=\"");
    put_css(o, item->style.ink);
    put(o, "\" fill-opacity=\"");
    put_f3(o, clamp01(item->style.ink.alpha));
    put(o, "\">");
    put_escaped(o, s, n);
    put(o, "</text>\n");
    put(o, "<g role=\"img\" aria-label=\"");
    put_escaped(o, s, n);
    put(o, "\" fill=\"");
    put_css(o, item->style.ink);
    put(o, "\" fill-opacity=\"");
    put_f3(o, clamp01(item->style.ink.alpha));
    put(o, "\"><title>");
    put_escaped(o, s, n);
    put(o, "</title>\n");
    pen = px(f, item->centre.x) - text_width(s, n, fs) / 2;
    for (size_t k = 0; k < n;) {
      const LabelGlyph g = next_glyph(s, n, &k);
      const double scale = fs * g.scale / 1000;
      put(o, "<use href=\"#dm-g-");
      put_u(o, g.index);
      put(o, "\" transform=\"translate(");
      put_f3(o, pen);
      put_c(o, ' ');
      put_f3(o, baseline + g.shift * fs);
      put(o, ") scale(");
      /* Scales repeat within a line: format "s -s" once per distinct value. */
      if (!(scale == last_scale) || scale_size == 0) {
        const int m = datamunge_text_snprintf(scale_text, sizeof scale_text, "%.6f %.6f", scale, -scale);
        scale_size = m > 0 && (size_t)m < sizeof scale_text ? (size_t)m : 0;
        last_scale = scale;
        if (scale_size == 0) o->failed = 1;
      }
      put_n(o, scale_text, scale_size);
      put(o, ")\"/>\n");
      pen += datamunge_plot_cmu_serif_glyphs[g.index].advance * scale;
    }
    put(o, "</g>\n");
  }
}

datamunge_status datamunge_plot_Diagram_to_svg(const datamunge_plot_Diagram* d, char** out, size_t* size) {
  double left = INFINITY, right = -INFINITY, bottom = INFINITY, top = -INFINITY;
  double width, height, scale;
  unsigned char used[DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT];
  Frame frame;
  Out o = {0};
  datamunge_status st;
  if (d->n == 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Diagram: cannot render an empty diagram");
  for (size_t i = 0; i < d->n; ++i) {
    const Item* item = &d->items[i];
    const double margin = item->stroke.width + (item->stroke.arrow ? 12 : 4);
    datamunge_plot_DiagramPoint corners[2];
    const datamunge_plot_DiagramPoint* pts = item->points;
    size_t np = item->n_points;
    if (np == 0) {
      corners[0].x = item->centre.x - item->width / 2;
      corners[0].y = item->centre.y - item->height / 2;
      corners[1].x = item->centre.x + item->width / 2;
      corners[1].y = item->centre.y + item->height / 2;
      pts = corners;
      np = 2;
    }
    for (size_t k = 0; k < np; ++k) {
      const double l = pts[k].x - margin, r = pts[k].x + margin, b = pts[k].y - margin, t = pts[k].y + margin;
      left = l < left ? l : left;
      right = right < r ? r : right;
      bottom = b < bottom ? b : bottom;
      top = top < t ? t : top;
    }
  }
  left -= 24;
  bottom -= 24;
  right += 24;
  top += 24;
  width = right - left;
  height = top - bottom;
  scale = d->max_width / width < 1.0 ? d->max_width / width : 1.0;
  frame.left = left;
  frame.top = top;
  put(&o, "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"");
  put_f3(&o, width * scale);
  put(&o, "\" height=\"");
  put_f3(&o, height * scale);
  put(&o, "\" viewBox=\"0 0 ");
  put_f3(&o, width);
  put_c(&o, ' ');
  put_f3(&o, height);
  put(&o, "\" role=\"img\"><title>Method diagram</title>\n");
  put(&o, "<defs>\n");
  memset(used, 0, sizeof used);
  for (size_t i = 0; i < d->n; ++i) {
    const Item* item = &d->items[i];
    /* Line by line: a truncated sequence at a line end must not swallow the next line. */
    for (size_t l = 0; l < item->n_lines; ++l) {
      size_t n;
      const char* s = line_at(item, l, &n);
      for (size_t k = 0; k < n;) used[next_glyph(s, n, &k).index] = 1;
    }
  }
  for (size_t g = 0; g < DATAMUNGE_PLOT_CMU_SERIF_GLYPH_COUNT; ++g)
    if (used[g]) put_glyph_path(&o, g);
  put(&o, "</defs>\n");
  put(&o, "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n");
  for (size_t i = 0; i < d->n; ++i) {
    const Item* item = &d->items[i];
    if (item->kind == KIND_RASTER) {
      if (!write_raster(&o, &frame, item)) o.failed = 1;
    } else if (item->kind == KIND_PATH || item->kind == KIND_POLYGON) {
      write_poly(&o, &frame, item);
    } else if (item->kind == KIND_ELLIPSE || (item->kind == KIND_NODE && item->style.circle)) {
      put(&o, "<ellipse cx=\"");
      put_f3(&o, px(&frame, item->centre.x));
      put(&o, "\" cy=\"");
      put_f3(&o, py(&frame, item->centre.y));
      put(&o, "\" rx=\"");
      put_f3(&o, item->width / 2);
      put(&o, "\" ry=\"");
      put_f3(&o, item->height / 2);
      put_c(&o, '"');
      put_paint(&o, item);
      put(&o, "/>\n");
    } else if (item->kind == KIND_NODE) {
      put(&o, "<rect x=\"");
      put_f3(&o, px(&frame, item->centre.x - item->width / 2));
      put(&o, "\" y=\"");
      put_f3(&o, py(&frame, item->centre.y + item->height / 2));
      put(&o, "\" width=\"");
      put_f3(&o, item->width);
      put(&o, "\" height=\"");
      put_f3(&o, item->height);
      put(&o, "\" rx=\"");
      put_f3(&o, item->style.corner_radius);
      put_c(&o, '"');
      put_paint(&o, item);
      put(&o, "/>\n");
    } else if (item->fill.alpha != 0) {
      put(&o, "<rect x=\"");
      put_f3(&o, px(&frame, item->centre.x - item->width / 2 - 4));
      put(&o, "\" y=\"");
      put_f3(&o, py(&frame, item->centre.y + item->height / 2 + 3));
      put(&o, "\" width=\"");
      put_f3(&o, item->width + 8);
      put(&o, "\" height=\"");
      put_f3(&o, item->height + 6);
      put(&o, "\" fill=\"white\"/>\n");
    }
    write_lines(&o, &frame, item);
  }
  put(&o, "</svg>\n");
  {
    const size_t n = o.size;
    st = datamunge_text_take(&o, out);
    if (st != DATAMUNGE_OK) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    if (size) *size = n;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_Diagram_save_svg(const datamunge_plot_Diagram* d, datamunge_text path) {
  char* svg = NULL;
  char* name;
  size_t n = 0, name_size;
  FILE* file;
  int ok;
  DATAMUNGE_TRY(datamunge_plot_Diagram_to_svg(d, &svg, &n));
  /* The C++ API opened path.c_str(): the name ends at the first NUL. */
  name_size = path.size;
  if (path.size) {
    const char* nul = (const char*)memchr(path.data, '\0', path.size);
    if (nul) name_size = (size_t)(nul - path.data);
  }
  name = (char*)datamunge_alloc(name_size + 1);
  if (!name) {
    datamunge_free(svg);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (name_size) memcpy(name, path.data, name_size);
  name[name_size] = '\0';
  file = fopen(name, "wb");
  ok = file != NULL;
  if (file) {
    ok = fwrite(svg, 1, n, file) == n;
    if (fclose(file) != 0) ok = 0;
  }
  datamunge_free(name);
  datamunge_free(svg);
  if (!ok)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Diagram: cannot write %.*s", (int)path.size,
                           path.size ? path.data : "");
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ rooted trees */

/** @brief Decimal text of @p v (std::to_string). */
static size_t index_text(size_t v, char* buffer) {
  char tmp[24];
  size_t k = sizeof tmp, n;
  do {
    tmp[--k] = (char)('0' + (int)(v % 10));
    v /= 10;
  } while (v);
  n = sizeof tmp - k;
  memcpy(buffer, tmp + k, n);
  return n;
}

static datamunge_status rooted_tree_build(datamunge_plot_Diagram* d, const size_t* parents, size_t n,
                                          const datamunge_text* labels, datamunge_text title, const size_t* order,
                                          const size_t* child_begin, const size_t* child_list, const size_t* depth,
                                          double* left, double* right) {
  datamunge_plot_DiagramNodeStyle style = kDefaultStyle;
  double width = 0, height = 0;
  size_t leaves = 0;
  static const datamunge_text no_label = {"", 0};
  style.width = 160;
  style.height = 65;
  style.font_size = 20;
  style.padding = 8;
  for (size_t i = 0; i < n; ++i) {
    char id[24];
    const datamunge_plot_DiagramPoint origin = {0, 0};
    const datamunge_text id_text = {id, index_text(i, id)};
    const Item* last;
    DATAMUNGE_TRY(append_node(d, id_text, origin, labels[i], &style));
    last = &d->items[d->n - 1];
    width = width < last->width ? last->width : width;
    height = height < last->height ? last->height : height;
  }
  for (size_t k = 0; k < n; ++k) {
    const size_t id = order[k];
    if (child_begin[id] == child_begin[id + 1]) left[id] = right[id] = (double)(leaves++) * (width + 40);
  }
  for (size_t k = n; k-- > 0;) {
    const size_t id = order[k];
    if (child_begin[id] != child_begin[id + 1]) {
      left[id] = left[child_list[child_begin[id]]];
      right[id] = right[child_list[child_begin[id + 1] - 1]];
    }
    d->items[id].centre.x = (left[id] + right[id]) / 2;
    d->items[id].centre.y = -(double)depth[id] * (height + 50);
  }
  for (size_t i = 1; i < n; ++i) DATAMUNGE_TRY(connect_nodes(d, parents[i], i, no_label, &kDefaultStroke, true));
  if (title.size != 0) {
    datamunge_plot_DiagramPoint at;
    at.x = d->items[0].centre.x;
    at.y = height / 2 + 60;
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(d, at, title, 28, kDefaultInk));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_Diagram_rooted_tree(const size_t* parents, size_t n, const datamunge_text* labels,
                                                   size_t n_labels, datamunge_text title, size_t max_nodes,
                                                   datamunge_plot_Diagram** out) {
  const size_t none = SIZE_MAX;
  size_t *scratch = NULL, *child_begin, *child_list, *order, *depth, *stack, n_order = 0, n_stack = 0;
  double* bounds = NULL;
  datamunge_plot_Diagram* d = NULL;
  datamunge_status st;
  if (n_labels != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram tree: parent/label sizes differ");
  if (n && parents[0] != none) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram tree: index0 must be the root");
  for (size_t i = 1; i < n; ++i)
    if (parents[i] >= n || parents[i] == i)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram tree: invalid parent");
  /* The C++ capacity guards (vector max_size of the items and child lists); unreachable for
   * arrays that fit in memory. */
  if (n > (none - 2) / 2 || 2 * n + 2 > (size_t)PTRDIFF_MAX / sizeof(Item) || n > (size_t)PTRDIFF_MAX / 24)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Diagram tree: primitive capacity");
  if (n) {
    /* child_begin (n + 1), child_list (n), order (n), depth (n), stack (n). */
    scratch = (size_t*)datamunge_alloc((5 * n + 1) * sizeof(size_t));
    if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  child_begin = scratch;
  child_list = scratch + n + 1;
  order = child_list + n;
  depth = order + n;
  stack = depth + n;
  if (n) {
    /* Children in increasing index order (push_back order). */
    memset(child_begin, 0, (n + 1) * sizeof(size_t));
    for (size_t i = 1; i < n; ++i) ++child_begin[parents[i] + 1];
    for (size_t i = 0; i < n; ++i) child_begin[i + 1] += child_begin[i];
    for (size_t i = 0; i < n; ++i) depth[i] = child_begin[i]; /* fill cursor */
    for (size_t i = 1; i < n; ++i) child_list[depth[parents[i]]++] = i;
    for (size_t i = 0; i < n; ++i) depth[i] = 0;
    stack[n_stack++] = 0;
  }
  while (n_stack) {
    const size_t id = stack[--n_stack];
    order[n_order++] = id;
    for (size_t k = child_begin[id + 1]; k-- > child_begin[id];) {
      const size_t c = child_list[k];
      depth[c] = depth[id] + 1;
      stack[n_stack++] = c;
    }
  }
  if (n_order != n) {
    datamunge_free(scratch);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Diagram tree: disconnected cycle");
  }
  if (max_nodes && n > max_nodes) {
    datamunge_free(scratch);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Diagram tree: node cap");
  }
  st = datamunge_plot_Diagram_create(1, 1100, &d);
  if (st == DATAMUNGE_OK && !n) {
    static const datamunge_text empty = {"Empty tree", 10};
    const datamunge_plot_DiagramPoint origin = {0, 0}, above = {0, 60};
    st = datamunge_plot_Diagram_text(d, origin, empty, 24, kDefaultInk);
    if (st == DATAMUNGE_OK && title.size != 0) st = datamunge_plot_Diagram_text(d, above, title, 28, kDefaultInk);
  } else if (st == DATAMUNGE_OK) {
    bounds = (double*)datamunge_alloc(2 * n * sizeof(double));
    st = bounds ? rooted_tree_build(d, parents, n, labels, title, order, child_begin, child_list, depth, bounds,
                                    bounds + n)
                : datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  datamunge_free(bounds);
  datamunge_free(scratch);
  if (st != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}
