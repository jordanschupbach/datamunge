/** @file plot.c
 *  @brief Plot scenes in C: settings, colour parsing, the C-owned plot and its builder/view,
 *         the R-style verbs and the palettes (plot.h).
 */
#include <datamunge/plot/plot.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* ================================================================== value types, settings */

datamunge_plot_DataSeriesView datamunge_plot_DataSeriesView_default(void) {
  datamunge_plot_DataSeriesView s;
  memset(&s, 0, sizeof s);
  s.kind = DATAMUNGE_PLOT_KIND_LINE;
  s.x = NULL;
  s.y = NULL;
  s.label = datamunge_text_n(NULL, 0);
  s.color.r = 31;
  s.color.g = 41;
  s.color.b = 55;
  s.color.alpha = 1.0;
  s.stroke_width = 2.0;
  s.marker_size = 4.0;
  s.bar_width = 0.8;
  s.filled = false;
  s.text_hjust = 0.5;
  s.point_colors = NULL;
  s.n_point_colors = 0;
  s.marker_shape = DATAMUNGE_PLOT_MARKER_CIRCLE;
  return s;
}

void datamunge_plot_PlotSettings_set_size(datamunge_plot_PlotSettings* s, size_t width, size_t height) {
  s->width = width;
  s->height = height;
}

datamunge_status datamunge_plot_PlotSettings_set_dpi(datamunge_plot_PlotSettings* s, double dpi) {
  if (!(isfinite(dpi) && dpi > 0.0)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dpi: resolution must be finite and positive");
  }
  s->dpi = dpi;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_PlotSettings_set_aspect(datamunge_plot_PlotSettings* s, double ratio) {
  if (!(ratio >= 0.0) || !isfinite(ratio)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::aspect: ratio must be finite and nonnegative");
  }
  s->aspect = ratio;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_PlotSettings* s, double min_x,
                                                          double max_x) {
  if (!(max_x > min_x)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::x_limits: require max_x > min_x");
  }
  s->has_x_limits = true;
  s->x_min = min_x;
  s->x_max = max_x;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_PlotSettings* s, double min_y,
                                                          double max_y) {
  if (!(max_y > min_y)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::y_limits: require max_y > min_y");
  }
  s->has_y_limits = true;
  s->y_min = min_y;
  s->y_max = max_y;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_PlotSettings_set_margins(datamunge_plot_PlotSettings* s, double left, double right,
                                                         double top, double bottom) {
  const double margins[4] = {left, right, top, bottom};
  for (size_t i = 0; i < 4; ++i) {
    if (!isfinite(margins[i]) || margins[i] < 0.0) {
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::margins: margins must be finite and non-negative");
    }
  }
  s->has_margins = true;
  s->margin_left = left;
  s->margin_right = right;
  s->margin_top = top;
  s->margin_bottom = bottom;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_PlotSettings_set_tick_font_size(datamunge_plot_PlotSettings* s, double pixels) {
  if (!isfinite(pixels) || pixels <= 0.0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::tick_font_size: size must be positive and finite");
  }
  s->tick_font_size = pixels;
  return DATAMUNGE_OK;
}

/* ================================================================== colours */

static datamunge_plot_RGB rgb(int r, int g, int b, double alpha) {
  datamunge_plot_RGB c;
  c.r = r;
  c.g = g;
  c.b = b;
  c.alpha = alpha;
  return c;
}

static int hex_digit(unsigned char ch) {
  if (ch >= '0' && ch <= '9') return ch - '0';
  if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
  if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
  return -1;
}

datamunge_status datamunge_plot_RGB_parse(datamunge_text text, datamunge_plot_RGB* out) {
  static const struct {
    const char* name;
    int r, g, b;
    double alpha;
  } named[11] = {{"black", 0, 0, 0, 1.0},       {"white", 255, 255, 255, 1.0}, {"red", 255, 0, 0, 1.0},
                 {"green", 0, 128, 0, 1.0},     {"blue", 0, 0, 255, 1.0},      {"yellow", 255, 255, 0, 1.0},
                 {"cyan", 0, 255, 255, 1.0},    {"magenta", 255, 0, 255, 1.0}, {"gray", 128, 128, 128, 1.0},
                 {"grey", 128, 128, 128, 1.0},  {"transparent", 0, 0, 0, 0.0}};
  char* color = (char*)datamunge_alloc(text.size + 1);
  if (!color) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < text.size; ++i) color[i] = (char)tolower((unsigned char)text.data[i]);
  color[text.size] = '\0';
  const size_t n = text.size;
  for (size_t k = 0; k < 11; ++k) {
    if (strlen(named[k].name) == n && memcmp(named[k].name, color, n) == 0) {
      *out = rgb(named[k].r, named[k].g, named[k].b, named[k].alpha);
      datamunge_free(color);
      return DATAMUNGE_OK;
    }
  }
  if ((n == 7 || n == 9) && color[0] == '#') {
    /* Every character after '#' must be a hex digit (6 or 8 digits fit 32 bits). */
    uint32_t value = 0;
    bool ok = true;
    for (size_t i = 1; i < n; ++i) {
      const int d = hex_digit((unsigned char)color[i]);
      if (d < 0) {
        ok = false;
        break;
      }
      value = value * 16u + (uint32_t)d;
    }
    if (ok) {
      const double alpha = n == 9 ? (double)(value & 0xffu) / 255.0 : 1.0;
      if (n == 9) value >>= 8;
      *out = rgb((int)((value >> 16) & 0xffu), (int)((value >> 8) & 0xffu), (int)(value & 0xffu), alpha);
      datamunge_free(color);
      return DATAMUNGE_OK;
    }
  }
  const datamunge_status st =
      datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RGBA: unknown or malformed color %s", color);
  datamunge_free(color);
  return st;
}

static const datamunge_plot_RGB kDefaultPalette[8] = {
    {37, 99, 235, 1.0}, {220, 38, 38, 1.0},  {22, 163, 74, 1.0}, {217, 119, 6, 1.0},
    {124, 58, 237, 1.0}, {219, 39, 119, 1.0}, {8, 145, 178, 1.0}, {161, 98, 7, 1.0},
};

size_t datamunge_plot_default_palette(const datamunge_plot_RGB** out) {
  *out = kDefaultPalette;
  return 8;
}

/* ================================================================== owned plot */

typedef struct owned_text {
  char* data;
  size_t size;
} owned_text;

typedef struct text_list {
  datamunge_text* items; /* each item's data is owned (allocated, NUL-terminated) */
  size_t n;
} text_list;

typedef struct double_list {
  double* items;
  size_t n;
} double_list;

struct datamunge_plot_RPlot {
  datamunge_plot_PlotSettings settings;
  owned_text texts[4];
  datamunge_plot_DataSeriesView* series; /* x, y, label, point_colors owned */
  size_t n_series, cap_series;
  datamunge_plot_ABLine* ablines;
  size_t n_ablines, cap_ablines;
  datamunge_text* legend_labels; /* data owned */
  datamunge_plot_RGB* legend_colors;
  size_t n_legend, cap_legend;
  text_list tick_labels[2];
  double_list tick_positions[2];
};

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* Copies n elements of size `size` (NULL for n == 0). */
static datamunge_status dup_bytes(const void* src, size_t n, size_t size, void** out) {
  *out = NULL;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / size) return no_memory();
  void* p = datamunge_alloc(n * size);
  if (!p) return no_memory();
  memcpy(p, src, n * size);
  *out = p;
  return DATAMUNGE_OK;
}

static datamunge_status dup_text(datamunge_text t, datamunge_text* out) {
  char* s = (char*)datamunge_alloc(t.size + 1);
  if (!s) return no_memory();
  if (t.size) memcpy(s, t.data, t.size);
  s[t.size] = '\0';
  out->data = s;
  out->size = t.size;
  return DATAMUNGE_OK;
}

static void free_text_items(datamunge_text* items, size_t n) {
  if (!items) return;
  for (size_t i = 0; i < n; ++i) datamunge_free((void*)items[i].data);
  datamunge_free(items);
}

static datamunge_status dup_text_list(const datamunge_text* src, size_t n, text_list* out) {
  out->items = NULL;
  out->n = 0;
  if (n == 0) return DATAMUNGE_OK;
  if (n > SIZE_MAX / sizeof(datamunge_text)) return no_memory();
  datamunge_text* items = (datamunge_text*)datamunge_alloc(n * sizeof(datamunge_text));
  if (!items) return no_memory();
  for (size_t i = 0; i < n; ++i) {
    if (dup_text(src[i], &items[i]) != DATAMUNGE_OK) {
      free_text_items(items, i);
      return DATAMUNGE_NO_MEMORY;
    }
  }
  out->items = items;
  out->n = n;
  return DATAMUNGE_OK;
}

static void free_series(datamunge_plot_DataSeriesView* s) {
  datamunge_free((void*)s->x);
  datamunge_free((void*)s->y);
  datamunge_free((void*)s->label.data);
  datamunge_free((void*)s->point_colors);
}

/* Deep copy of a layer: every array and the label are owned by the result. */
static datamunge_status dup_series(const datamunge_plot_DataSeriesView* src, datamunge_plot_DataSeriesView* out) {
  datamunge_plot_DataSeriesView s = *src;
  void *x = NULL, *y = NULL, *pc = NULL;
  datamunge_text label = {NULL, 0};
  if (dup_bytes(src->x, src->nx, sizeof(double), &x) != DATAMUNGE_OK ||
      dup_bytes(src->y, src->ny, sizeof(double), &y) != DATAMUNGE_OK ||
      dup_bytes(src->point_colors, src->n_point_colors, sizeof(datamunge_plot_RGB), &pc) != DATAMUNGE_OK ||
      dup_text(src->label, &label) != DATAMUNGE_OK) {
    datamunge_free(x);
    datamunge_free(y);
    datamunge_free(pc);
    return DATAMUNGE_NO_MEMORY;
  }
  s.x = (const double*)x;
  s.y = (const double*)y;
  s.point_colors = (const datamunge_plot_RGB*)pc;
  s.label = label;
  *out = s;
  return DATAMUNGE_OK;
}

/* Grows `items` (element size `size`) to hold at least n + 1 elements; *out receives the
   (possibly moved) array, which is unchanged on failure. */
static datamunge_status reserve_one(void* items, size_t* cap, size_t n, size_t size, void** out) {
  *out = items;
  if (n < *cap) return DATAMUNGE_OK;
  size_t next = *cap ? *cap * 2 : 4;
  if (next > SIZE_MAX / size) return no_memory();
  void* p = datamunge_realloc(items, next * size);
  if (!p) return no_memory();
  *out = p;
  *cap = next;
  return DATAMUNGE_OK;
}

static datamunge_status set_owned_text(owned_text* t, datamunge_text value) {
  datamunge_text copy = {NULL, 0};
  DATAMUNGE_TRY(dup_text(value, &copy));
  datamunge_free(t->data);
  t->data = (char*)copy.data;
  t->size = copy.size;
  return DATAMUNGE_OK;
}

void datamunge_plot_RPlot_free(datamunge_plot_RPlot* p) {
  if (!p) return;
  for (int i = 0; i < 4; ++i) datamunge_free(p->texts[i].data);
  for (size_t i = 0; i < p->n_series; ++i) free_series(&p->series[i]);
  datamunge_free(p->series);
  datamunge_free(p->ablines);
  free_text_items(p->legend_labels, p->n_legend);
  datamunge_free(p->legend_colors);
  for (int a = 0; a < 2; ++a) {
    free_text_items(p->tick_labels[a].items, p->tick_labels[a].n);
    datamunge_free(p->tick_positions[a].items);
  }
  datamunge_free(p);
}

datamunge_status datamunge_plot_RPlot_create(datamunge_plot_RPlot** out) {
  static const datamunge_plot_PlotSettings defaults = DATAMUNGE_PLOT_PLOT_SETTINGS_INIT;
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)datamunge_alloc(sizeof *p);
  if (!p) return no_memory();
  memset(p, 0, sizeof *p);
  p->settings = defaults;
  if (set_owned_text(&p->texts[DATAMUNGE_PLOT_TITLE], datamunge_text_of("datamunge plot")) != DATAMUNGE_OK ||
      set_owned_text(&p->texts[DATAMUNGE_PLOT_SUBTITLE], datamunge_text_of("")) != DATAMUNGE_OK ||
      set_owned_text(&p->texts[DATAMUNGE_PLOT_X_LABEL], datamunge_text_of("x")) != DATAMUNGE_OK ||
      set_owned_text(&p->texts[DATAMUNGE_PLOT_Y_LABEL], datamunge_text_of("y")) != DATAMUNGE_OK) {
    datamunge_plot_RPlot_free(p);
    return DATAMUNGE_NO_MEMORY;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_RPlot_clone(const datamunge_plot_RPlot* src, datamunge_plot_RPlot** out) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)datamunge_alloc(sizeof *p);
  if (!p) return no_memory();
  memset(p, 0, sizeof *p);
  p->settings = src->settings;
  for (int i = 0; i < 4; ++i) {
    if (set_owned_text(&p->texts[i], datamunge_text_n(src->texts[i].data, src->texts[i].size)) != DATAMUNGE_OK)
      goto fail;
  }
  if (src->n_series) {
    p->series = (datamunge_plot_DataSeriesView*)datamunge_alloc(src->n_series * sizeof *p->series);
    if (!p->series) goto fail;
    p->cap_series = src->n_series;
    for (size_t i = 0; i < src->n_series; ++i) {
      if (dup_series(&src->series[i], &p->series[i]) != DATAMUNGE_OK) goto fail;
      p->n_series = i + 1;
    }
  }
  {
    void* a = NULL;
    if (dup_bytes(src->ablines, src->n_ablines, sizeof(datamunge_plot_ABLine), &a) != DATAMUNGE_OK) goto fail;
    p->ablines = (datamunge_plot_ABLine*)a;
    p->n_ablines = p->cap_ablines = src->n_ablines;
  }
  {
    text_list labels;
    void* colors = NULL;
    if (dup_text_list(src->legend_labels, src->n_legend, &labels) != DATAMUNGE_OK) goto fail;
    if (dup_bytes(src->legend_colors, src->n_legend, sizeof(datamunge_plot_RGB), &colors) != DATAMUNGE_OK) {
      free_text_items(labels.items, labels.n);
      goto fail;
    }
    p->legend_labels = labels.items;
    p->legend_colors = (datamunge_plot_RGB*)colors;
    p->n_legend = p->cap_legend = src->n_legend;
  }
  for (int a = 0; a < 2; ++a) {
    void* pos = NULL;
    if (dup_text_list(src->tick_labels[a].items, src->tick_labels[a].n, &p->tick_labels[a]) != DATAMUNGE_OK)
      goto fail;
    if (dup_bytes(src->tick_positions[a].items, src->tick_positions[a].n, sizeof(double), &pos) != DATAMUNGE_OK)
      goto fail;
    p->tick_positions[a].items = (double*)pos;
    p->tick_positions[a].n = src->tick_positions[a].n;
  }
  *out = p;
  return DATAMUNGE_OK;
fail:
  datamunge_plot_RPlot_free(p);
  return no_memory();
}

static datamunge_plot_PlotSettings* owned_settings(void* self) { return &((datamunge_plot_RPlot*)self)->settings; }

static datamunge_status owned_set_text(void* self, datamunge_plot_TextField which, datamunge_text text) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)self;
  if ((unsigned)which > 3u) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot: unknown text field");
  return set_owned_text(&p->texts[which], text);
}

static datamunge_status owned_set_ticks(void* self, datamunge_plot_Axis axis, const double* pos, size_t npos,
                                        const datamunge_text* labels, size_t nlabels) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)self;
  if ((unsigned)axis > 1u) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot: unknown axis");
  text_list l;
  void* positions = NULL;
  DATAMUNGE_TRY(dup_text_list(labels, nlabels, &l));
  if (dup_bytes(pos, npos, sizeof(double), &positions) != DATAMUNGE_OK) {
    free_text_items(l.items, l.n);
    return DATAMUNGE_NO_MEMORY;
  }
  free_text_items(p->tick_labels[axis].items, p->tick_labels[axis].n);
  datamunge_free(p->tick_positions[axis].items);
  p->tick_labels[axis] = l;
  p->tick_positions[axis].items = (double*)positions;
  p->tick_positions[axis].n = npos;
  return DATAMUNGE_OK;
}

static datamunge_status owned_add_series(void* self, const datamunge_plot_DataSeriesView* s) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)self;
  void* grown = NULL;
  DATAMUNGE_TRY(reserve_one(p->series, &p->cap_series, p->n_series, sizeof *p->series, &grown));
  p->series = (datamunge_plot_DataSeriesView*)grown;
  DATAMUNGE_TRY(dup_series(s, &p->series[p->n_series]));
  ++p->n_series;
  return DATAMUNGE_OK;
}

static size_t owned_series_count(void* self) { return ((datamunge_plot_RPlot*)self)->n_series; }

static void owned_series_at(void* self, size_t i, datamunge_plot_DataSeriesView* out) {
  *out = ((datamunge_plot_RPlot*)self)->series[i];
}

static datamunge_status owned_edit_series(void* self, size_t i, const datamunge_plot_SeriesEdit* e) {
  datamunge_plot_DataSeriesView* s = &((datamunge_plot_RPlot*)self)->series[i];
  if (e->fields & DATAMUNGE_PLOT_EDIT_COLOR) s->color = e->color;
  if (e->fields & DATAMUNGE_PLOT_EDIT_CLEAR_POINT_COLORS) {
    datamunge_free((void*)s->point_colors);
    s->point_colors = NULL;
    s->n_point_colors = 0;
  }
  if (e->fields & DATAMUNGE_PLOT_EDIT_MARKER_SHAPE) s->marker_shape = e->marker_shape;
  return DATAMUNGE_OK;
}

static datamunge_status owned_add_abline(void* self, datamunge_plot_ABLine line) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)self;
  void* grown = NULL;
  DATAMUNGE_TRY(reserve_one(p->ablines, &p->cap_ablines, p->n_ablines, sizeof *p->ablines, &grown));
  p->ablines = (datamunge_plot_ABLine*)grown;
  p->ablines[p->n_ablines++] = line;
  return DATAMUNGE_OK;
}

static datamunge_status owned_add_legend_entry(void* self, datamunge_text label, datamunge_plot_RGB color) {
  datamunge_plot_RPlot* p = (datamunge_plot_RPlot*)self;
  if (p->n_legend == p->cap_legend) {
    const size_t next = p->cap_legend ? p->cap_legend * 2 : 4;
    datamunge_text* labels = (datamunge_text*)datamunge_realloc(p->legend_labels, next * sizeof *labels);
    if (!labels) return no_memory();
    p->legend_labels = labels;
    datamunge_plot_RGB* colors = (datamunge_plot_RGB*)datamunge_realloc(p->legend_colors, next * sizeof *colors);
    if (!colors) return no_memory();
    p->legend_colors = colors;
    p->cap_legend = next;
  }
  datamunge_text copy = {NULL, 0};
  DATAMUNGE_TRY(dup_text(label, &copy));
  p->legend_labels[p->n_legend] = copy;
  p->legend_colors[p->n_legend] = color;
  ++p->n_legend;
  return DATAMUNGE_OK;
}

/* The owned store grows geometrically already; the hint is not needed. */
static void owned_reserve_series(void* self, size_t additional) {
  (void)self;
  (void)additional;
}

static const datamunge_plot_PlotBuilderVtable owned_vtable = {
    owned_settings,     owned_set_text,    owned_set_ticks,  owned_add_series,      owned_series_count,
    owned_series_at,    owned_edit_series, owned_add_abline, owned_add_legend_entry, owned_reserve_series,
};

datamunge_plot_PlotBuilder datamunge_plot_RPlot_builder(datamunge_plot_RPlot* p) {
  datamunge_plot_PlotBuilder b;
  b.self = p;
  b.vt = &owned_vtable;
  return b;
}

void datamunge_plot_RPlot_view(const datamunge_plot_RPlot* p, datamunge_plot_PlotView* out) {
  memset(out, 0, sizeof *out);
  out->settings = &p->settings;
  out->title = datamunge_text_n(p->texts[DATAMUNGE_PLOT_TITLE].data, p->texts[DATAMUNGE_PLOT_TITLE].size);
  out->subtitle = datamunge_text_n(p->texts[DATAMUNGE_PLOT_SUBTITLE].data, p->texts[DATAMUNGE_PLOT_SUBTITLE].size);
  out->x_label = datamunge_text_n(p->texts[DATAMUNGE_PLOT_X_LABEL].data, p->texts[DATAMUNGE_PLOT_X_LABEL].size);
  out->y_label = datamunge_text_n(p->texts[DATAMUNGE_PLOT_Y_LABEL].data, p->texts[DATAMUNGE_PLOT_Y_LABEL].size);
  out->series = p->series;
  out->n_series = p->n_series;
  out->ablines = p->ablines;
  out->n_ablines = p->n_ablines;
  out->legend_labels = p->legend_labels;
  out->legend_colors = p->legend_colors;
  out->n_legend = p->n_legend;
  out->x_tick_labels = p->tick_labels[0].items;
  out->n_x_tick_labels = p->tick_labels[0].n;
  out->x_tick_positions = p->tick_positions[0].items;
  out->n_x_tick_positions = p->tick_positions[0].n;
  out->y_tick_labels = p->tick_labels[1].items;
  out->n_y_tick_labels = p->tick_labels[1].n;
  out->y_tick_positions = p->tick_positions[1].items;
  out->n_y_tick_positions = p->tick_positions[1].n;
}

/* ================================================================== texts, ticks */

datamunge_plot_PlotSettings* datamunge_plot_settings(datamunge_plot_PlotBuilder* p) { return p->vt->settings(p->self); }

datamunge_status datamunge_plot_set_text(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which,
                                         datamunge_text text) {
  return p->vt->set_text(p->self, which, text);
}

datamunge_status datamunge_plot_x_tick_labels(datamunge_plot_PlotBuilder* p, const datamunge_text* labels, size_t n) {
  return p->vt->set_ticks(p->self, DATAMUNGE_PLOT_AXIS_X, NULL, 0, labels, n);
}

datamunge_status datamunge_plot_y_tick_labels(datamunge_plot_PlotBuilder* p, const datamunge_text* labels, size_t n) {
  return p->vt->set_ticks(p->self, DATAMUNGE_PLOT_AXIS_Y, NULL, 0, labels, n);
}

datamunge_status datamunge_plot_x_ticks(datamunge_plot_PlotBuilder* p, const double* positions, size_t npositions,
                                        const datamunge_text* labels, size_t nlabels) {
  if (npositions != nlabels) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::x_ticks: positions and labels must have the same length");
  }
  return p->vt->set_ticks(p->self, DATAMUNGE_PLOT_AXIS_X, positions, npositions, labels, nlabels);
}

datamunge_status datamunge_plot_y_ticks(datamunge_plot_PlotBuilder* p, const double* positions, size_t npositions,
                                        const datamunge_text* labels, size_t nlabels) {
  if (npositions != nlabels) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Plot::y_ticks: positions and labels must have the same length");
  }
  return p->vt->set_ticks(p->self, DATAMUNGE_PLOT_AXIS_Y, positions, npositions, labels, nlabels);
}

/* ================================================================== verbs (stage 1b) */

/* std::min / std::max / std::clamp as libstdc++ defines their results. */
static double min_d(double a, double b) { return b < a ? b : a; }
static double max_d(double a, double b) { return a < b ? b : a; }
static double clamp_d(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

static void* alloc_n(size_t n, size_t size) {
  if (n == 0) n = 1;
  if (n > SIZE_MAX / size) return NULL;
  return datamunge_alloc(n * size);
}

/* Ascending stable merge sort of doubles by `<` (ties keep their order). */
static void merge_sort_rec(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const double v = a[i];
      size_t j = i;
      while (j > 0 && v < a[j - 1]) {
        a[j] = a[j - 1];
        --j;
      }
      a[j] = v;
    }
    return;
  }
  const size_t h = n / 2;
  merge_sort_rec(a, tmp, h);
  merge_sort_rec(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = a[j] < a[i] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

static datamunge_status sorted_copy(const double* data, ptrdiff_t stride, size_t n, double** out) {
  double* a = (double*)alloc_n(n, sizeof *a);
  double* tmp = (double*)alloc_n(n, sizeof *tmp);
  if (!a || !tmp) {
    datamunge_free(a);
    datamunge_free(tmp);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) a[i] = data[(ptrdiff_t)i * stride];
  merge_sort_rec(a, tmp, n);
  datamunge_free(tmp);
  *out = a;
  return DATAMUNGE_OK;
}

/* R's "type 7" sample quantile (quantile() and boxplot.stats()) of a sorted sample. */
static double quantile_type7(const double* sorted, size_t n, double p) {
  if (n == 1) return sorted[0];
  const double h = ((double)n - 1.0) * p;
  const size_t lo = (size_t)floor(h);
  const size_t hi = (size_t)ceil(h);
  return sorted[lo] + (h - (double)lo) * (sorted[hi] - sorted[lo]);
}

static double std_normal_quantile(double p) {
  double q = 0.0;
  (void)datamunge_random_normal_quantile(p, 0.0, 1.0, &q);
  return q;
}

datamunge_status datamunge_plot_require_xy(size_t nx, size_t ny, const char* fn) {
  if (nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: x and y must have the same size", fn);
  if (nx == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: series must not be empty", fn);
  return DATAMUNGE_OK;
}

static datamunge_status add(datamunge_plot_PlotBuilder* p, const datamunge_plot_DataSeriesView* s) {
  return p->vt->add_series(p->self, s);
}

static datamunge_status add_points(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                   size_t ny, datamunge_text label, datamunge_plot_RGB color, double marker_size) {
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_SCATTER;
  s.x = x;
  s.nx = nx;
  s.y = y;
  s.ny = ny;
  s.label = label;
  s.color = color;
  s.marker_size = marker_size;
  return add(p, &s);
}

datamunge_status datamunge_plot_points(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                       size_t ny, datamunge_text label, datamunge_plot_RGB color, double marker_size) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::points"));
  return add_points(p, x, nx, y, ny, label, color, marker_size);
}

datamunge_status datamunge_plot_marker(datamunge_plot_PlotBuilder* p, datamunge_plot_MarkerShape shape) {
  const size_t n = p->vt->series_count(p->self);
  datamunge_plot_DataSeriesView last;
  if (n > 0) p->vt->series_at(p->self, n - 1, &last);
  if (n == 0 || last.kind != DATAMUNGE_PLOT_KIND_SCATTER) {
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "RPlot::marker: the last layer is not a scatter layer");
  }
  datamunge_plot_SeriesEdit e;
  memset(&e, 0, sizeof e);
  e.fields = DATAMUNGE_PLOT_EDIT_MARKER_SHAPE;
  e.marker_shape = shape;
  return p->vt->edit_series(p->self, n - 1, &e);
}

datamunge_status datamunge_plot_points_colored(datamunge_plot_PlotBuilder* p, const double* x, size_t nx,
                                               const double* y, size_t ny, const datamunge_plot_RGB* colors,
                                               size_t ncolors, double marker_size) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::points_colored"));
  if (ncolors == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::points_colored: empty palette");
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_SCATTER;
  s.x = x;
  s.nx = nx;
  s.y = y;
  s.ny = ny;
  s.color = colors[0];
  s.point_colors = colors;
  s.n_point_colors = ncolors;
  s.marker_size = marker_size;
  return add(p, &s);
}

static datamunge_status add_line(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                 size_t ny, datamunge_text label, datamunge_plot_RGB color, double stroke_width) {
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_LINE;
  s.x = x;
  s.nx = nx;
  s.y = y;
  s.ny = ny;
  s.label = label;
  s.color = color;
  s.stroke_width = stroke_width;
  return add(p, &s);
}

datamunge_status datamunge_plot_line(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                     size_t ny, datamunge_text label, datamunge_plot_RGB color, double stroke_width) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::line"));
  return add_line(p, x, nx, y, ny, label, color, stroke_width);
}

datamunge_status datamunge_plot_bars(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                     size_t ny, datamunge_text label, datamunge_plot_RGB color, double bar_width) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::bars"));
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_BAR;
  s.x = x;
  s.nx = nx;
  s.y = y;
  s.ny = ny;
  s.label = label;
  s.color = color;
  s.bar_width = bar_width;
  return add(p, &s);
}

/* Box layer at `position` with y = {lo, q1, median, q3, hi, outliers...}. */
static datamunge_status add_box(datamunge_plot_PlotBuilder* p, double position, const double stats[5],
                                const double* outliers, ptrdiff_t stride, size_t noutliers,
                                datamunge_plot_RGB color, double width) {
  double* y = (double*)alloc_n(5 + noutliers, sizeof *y);
  if (!y || noutliers > SIZE_MAX - 5) {
    datamunge_free(y);
    return no_memory();
  }
  memcpy(y, stats, 5 * sizeof *y);
  for (size_t i = 0; i < noutliers; ++i) y[5 + i] = outliers[(ptrdiff_t)i * stride];
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_BOX;
  s.x = &position;
  s.nx = 1;
  s.y = y;
  s.ny = 5 + noutliers;
  s.color = color;
  s.bar_width = width;
  const datamunge_status st = add(p, &s);
  datamunge_free(y);
  return st;
}

datamunge_status datamunge_plot_box(datamunge_plot_PlotBuilder* p, double position, double whisker_lo, double q1,
                                    double median, double q3, double whisker_hi, const double* outliers,
                                    size_t noutliers, datamunge_plot_RGB color, double width) {
  const double stats[5] = {whisker_lo, q1, median, q3, whisker_hi};
  return add_box(p, position, stats, outliers, 1, noutliers, color, width);
}

datamunge_status datamunge_plot_abline(datamunge_plot_PlotBuilder* p, double intercept, double slope,
                                       datamunge_plot_RGB color, double stroke_width) {
  datamunge_plot_ABLine line;
  memset(&line, 0, sizeof line);
  line.vertical = false;
  line.value = intercept;
  line.slope = slope;
  line.color = color;
  line.stroke_width = stroke_width;
  return p->vt->add_abline(p->self, line);
}

datamunge_status datamunge_plot_abline_v(datamunge_plot_PlotBuilder* p, double x_value, datamunge_plot_RGB color,
                                         double stroke_width) {
  datamunge_plot_ABLine line;
  memset(&line, 0, sizeof line);
  line.vertical = true;
  line.value = x_value;
  line.slope = 0.0;
  line.color = color;
  line.stroke_width = stroke_width;
  return p->vt->add_abline(p->self, line);
}

datamunge_status datamunge_plot_qqline(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                       datamunge_plot_RGB color, double stroke_width) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::qqline: data must have at least two values");
  double* sorted = NULL;
  DATAMUNGE_TRY(sorted_copy(data, 1, n, &sorted));
  const double q1_sample = quantile_type7(sorted, n, 0.25);
  const double q3_sample = quantile_type7(sorted, n, 0.75);
  datamunge_free(sorted);
  const double q1_theoretical = std_normal_quantile(0.25);
  const double q3_theoretical = std_normal_quantile(0.75);
  const double slope = (q3_sample - q1_sample) / (q3_theoretical - q1_theoretical);
  const double intercept = q1_sample - slope * q1_theoretical;
  return datamunge_plot_abline(p, intercept, slope, color, stroke_width);
}

datamunge_status datamunge_plot_legend(datamunge_plot_PlotBuilder* p, const datamunge_text* labels, size_t nlabels,
                                       const datamunge_plot_RGB* colors, size_t ncolors) {
  if (nlabels != ncolors) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::legend: labels and colors must have the same size");
  }
  for (size_t i = 0; i < nlabels; ++i) DATAMUNGE_TRY(p->vt->add_legend_entry(p->self, labels[i], colors[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_text(datamunge_plot_PlotBuilder* p, double x, double y, datamunge_text label,
                                     datamunge_plot_RGB color, double font_size, double hjust) {
  if (!(hjust >= 0.0 && hjust <= 1.0)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::text: hjust must lie in [0, 1]");
  }
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.text_hjust = hjust;
  s.kind = DATAMUNGE_PLOT_KIND_TEXT;
  s.x = &x;
  s.nx = 1;
  s.y = &y;
  s.ny = 1;
  s.label = label;
  s.color = color;
  s.marker_size = font_size;
  return add(p, &s);
}

datamunge_status datamunge_plot_polygon(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                        size_t ny, datamunge_plot_RGB color, bool filled) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::polygon"));
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_POLYGON;
  s.x = x;
  s.nx = nx;
  s.y = y;
  s.ny = ny;
  s.color = color;
  s.filled = filled;
  return add(p, &s);
}

/* Cell edges of increasing centres: midpoints, a half step beyond the ends (n >= 2). */
static void cell_edges(const double* c, size_t n, double* e) {
  e[0] = c[0] - (c[1] - c[0]) / 2.0;
  e[n] = c[n - 1] + (c[n - 1] - c[n - 2]) / 2.0;
  for (size_t k = 1; k < n; ++k) e[k] = (c[k - 1] + c[k]) / 2.0;
}

/* Palette index of a value, or npalette for NaN. */
static size_t image_band(double v, double lo, double span, size_t npalette) {
  if (isnan(v)) return npalette;
  const double t = clamp_d((v - lo) / span, 0.0, 1.0);
  const size_t idx = (size_t)(t * (double)npalette);
  return idx < npalette - 1 ? idx : npalette - 1;
}

static double zat(const datamunge_cvec_f64* row, size_t j) { return row->data[(ptrdiff_t)j * row->stride]; }

datamunge_status datamunge_plot_image(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                      size_t ny, const datamunge_cvec_f64* z, size_t nz,
                                      const datamunge_plot_RGB* palette, size_t npalette, double z_min,
                                      double z_max) {
  if (nx < 2 || ny < 2 || nz != nx) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "RPlot::image: need at least 2 x and y centres and one row of z per x");
  }
  for (size_t i = 0; i < nz; ++i) {
    if (z[i].size != ny) {
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::image: each row of z needs one value per y");
    }
  }
  for (size_t i = 1; i < nx; ++i) {
    if (!(x[i] > x[i - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::image: x must be increasing");
  }
  for (size_t j = 1; j < ny; ++j) {
    if (!(y[j] > y[j - 1])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::image: y must be increasing");
  }
  datamunge_plot_RGB terrain[12];
  if (npalette == 0) {
    (void)datamunge_plot_terrain_colors(12, terrain);
    palette = terrain;
    npalette = 12;
  }
  double lo = INFINITY, hi = -lo;
  for (size_t i = 0; i < nz; ++i) {
    for (size_t j = 0; j < ny; ++j) {
      const double v = zat(&z[i], j);
      if (isnan(v)) continue;
      lo = min_d(lo, v);
      hi = max_d(hi, v);
    }
  }
  if (!isnan(z_min)) lo = z_min;
  if (!isnan(z_max)) hi = z_max;
  double* ex = (double*)alloc_n(nx + 1, sizeof *ex);
  double* ey = (double*)alloc_n(ny + 1, sizeof *ey);
  if (!ex || !ey) {
    datamunge_free(ex);
    datamunge_free(ey);
    return no_memory();
  }
  cell_edges(x, nx, ex);
  cell_edges(y, ny, ey);
  const double span = hi > lo ? hi - lo : 1.0;
  /* Within each column, vertically adjacent cells of the same colour are one rectangle. */
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = 0; i < nx && st == DATAMUNGE_OK; ++i) {
    for (size_t j = 0; j < ny;) {
      const size_t k = image_band(zat(&z[i], j), lo, span, npalette);
      size_t end = j + 1;
      while (end < ny && image_band(zat(&z[i], end), lo, span, npalette) == k) ++end;
      if (k < npalette) {
        const double cx[4] = {ex[i], ex[i + 1], ex[i + 1], ex[i]};
        const double cy[4] = {ey[j], ey[j], ey[end], ey[end]};
        datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
        s.kind = DATAMUNGE_PLOT_KIND_POLYGON;
        s.filled = true;
        s.color = palette[k];
        s.x = cx;
        s.nx = 4;
        s.y = cy;
        s.ny = 4;
        st = add(p, &s);
        if (st != DATAMUNGE_OK) break;
      }
      j = end;
    }
  }
  datamunge_free(ex);
  datamunge_free(ey);
  return st;
}

datamunge_status datamunge_plot_segments(datamunge_plot_PlotBuilder* p, const double* x0, size_t nx0, const double* y0,
                                         size_t ny0, const double* x1, size_t nx1, const double* y1, size_t ny1,
                                         datamunge_plot_RGB color, double stroke_width) {
  if (nx0 != ny0 || nx0 != nx1 || nx0 != ny1) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::segments: x0, y0, x1, y1 must have the same size");
  }
  if (nx0 == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::segments: must not be empty");
  if (nx0 > SIZE_MAX / 2) return no_memory();
  double* xs = (double*)alloc_n(nx0 * 2, sizeof *xs);
  double* ys = (double*)alloc_n(nx0 * 2, sizeof *ys);
  if (!xs || !ys) {
    datamunge_free(xs);
    datamunge_free(ys);
    return no_memory();
  }
  for (size_t i = 0; i < nx0; ++i) {
    xs[2 * i] = x0[i];
    xs[2 * i + 1] = x1[i];
    ys[2 * i] = y0[i];
    ys[2 * i + 1] = y1[i];
  }
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_SEGMENT;
  s.color = color;
  s.stroke_width = stroke_width;
  s.x = xs;
  s.nx = nx0 * 2;
  s.y = ys;
  s.ny = nx0 * 2;
  const datamunge_status st = add(p, &s);
  datamunge_free(xs);
  datamunge_free(ys);
  return st;
}

datamunge_status datamunge_plot_set_col(datamunge_plot_PlotBuilder* p, datamunge_plot_RGB color) {
  datamunge_plot_SeriesEdit e;
  memset(&e, 0, sizeof e);
  e.fields = DATAMUNGE_PLOT_EDIT_COLOR | DATAMUNGE_PLOT_EDIT_CLEAR_POINT_COLORS;
  e.color = color;
  const size_t n = p->vt->series_count(p->self);
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(p->vt->edit_series(p->self, i, &e));
  return DATAMUNGE_OK;
}

/* ================================================================== static constructors */

static bool text_is(datamunge_text t, const char* s) {
  const size_t n = strlen(s);
  return t.size == n && (n == 0 || memcmp(t.data, s, n) == 0);
}

datamunge_status datamunge_plot_plot(datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y,
                                     size_t ny, datamunge_text type, datamunge_text label, datamunge_plot_RGB color) {
  DATAMUNGE_TRY(datamunge_plot_require_xy(nx, ny, "RPlot::plot"));
  if (text_is(type, "p")) return add_points(p, x, nx, y, ny, label, color, 4.0);
  if (text_is(type, "l")) return add_line(p, x, nx, y, ny, label, color, 2.0);
  if (text_is(type, "b")) {
    DATAMUNGE_TRY(add_line(p, x, nx, y, ny, label, color, 2.0));
    return add_points(p, x, nx, y, ny, datamunge_text_n(NULL, 0), color, 4.0);
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::plot: type must be one of \"p\", \"l\", \"b\"");
}

datamunge_status datamunge_plot_hist(datamunge_plot_PlotBuilder* p, const double* data, size_t n, size_t bins,
                                     datamunge_text label, datamunge_plot_RGB color) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::hist: data must not be empty");
  if (bins == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::hist: bins must be positive");
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(data[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::hist: data must be finite");
  }
  /* std::min_element / std::max_element: the first extreme element. */
  double lo = data[0], hi = data[0];
  for (size_t i = 1; i < n; ++i) {
    if (data[i] < lo) lo = data[i];
    if (hi < data[i]) hi = data[i];
  }
  if (hi <= lo) hi = lo + 1.0;
  const double bin_width = (hi - lo) / (double)bins;
  if (!isfinite(hi - lo) || !isfinite(bin_width) || bin_width <= 0.0) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::hist: bin range must have finite positive width");
  }
  double* counts = (double*)alloc_n(bins, sizeof *counts);
  double* centers = (double*)alloc_n(bins, sizeof *centers);
  if (!counts || !centers) {
    datamunge_free(counts);
    datamunge_free(centers);
    return no_memory();
  }
  for (size_t i = 0; i < bins; ++i) counts[i] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double position = (data[i] - lo) / bin_width;
    const size_t idx = position >= (double)(bins - 1) ? bins - 1 : (size_t)position;
    counts[idx] += 1.0;
  }
  for (size_t i = 0; i < bins; ++i) centers[i] = lo + ((double)i + 0.5) * bin_width;
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_BAR;
  s.x = centers;
  s.nx = bins;
  s.y = counts;
  s.ny = bins;
  s.label = label;
  s.color = color;
  s.bar_width = bin_width;
  datamunge_status st = add(p, &s);
  datamunge_free(counts);
  datamunge_free(centers);
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Histogram"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Frequency"));
  return st;
}

datamunge_status datamunge_plot_barplot(datamunge_plot_PlotBuilder* p, const double* heights, size_t n,
                                        const datamunge_text* names, size_t nnames, datamunge_text label,
                                        datamunge_plot_RGB color) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::barplot: heights must not be empty");
  if (nnames != 0 && nnames != n) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::barplot: names must match heights in size");
  }
  double* positions = (double*)alloc_n(n, sizeof *positions);
  if (!positions) return no_memory();
  for (size_t i = 0; i < n; ++i) positions[i] = (double)i;
  datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
  s.kind = DATAMUNGE_PLOT_KIND_BAR;
  s.x = positions;
  s.nx = n;
  s.y = heights;
  s.ny = n;
  s.label = label;
  s.color = color;
  s.bar_width = 0.8;
  datamunge_status st = add(p, &s);
  datamunge_free(positions);
  if (st == DATAMUNGE_OK && nnames != 0) st = datamunge_plot_x_tick_labels(p, names, nnames);
  return st;
}

/* One Tukey box per group at 0, 1, 2, ...; layers are appended from series index `first`. */
static datamunge_status boxplot_groups(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* groups,
                                       size_t ngroups, datamunge_plot_RGB color) {
  for (size_t g = 0; g < ngroups; ++g) {
    const size_t n = groups[g].size;
    double* sorted = NULL;
    DATAMUNGE_TRY(sorted_copy(groups[g].data, groups[g].stride, n, &sorted));
    const double q1 = quantile_type7(sorted, n, 0.25);
    const double median = quantile_type7(sorted, n, 0.5);
    const double q3 = quantile_type7(sorted, n, 0.75);
    const double iqr = q3 - q1;
    const double lower_fence = q1 - 1.5 * iqr;
    const double upper_fence = q3 + 1.5 * iqr;
    double whisker_lo = sorted[0];
    double whisker_hi = sorted[n - 1];
    /* Outliers, in sorted order, compacted to the front of a scratch array. */
    double* outliers = (double*)alloc_n(n, sizeof *outliers);
    if (!outliers) {
      datamunge_free(sorted);
      return no_memory();
    }
    size_t noutliers = 0;
    for (size_t i = 0; i < n; ++i) {
      if (sorted[i] < lower_fence || sorted[i] > upper_fence) outliers[noutliers++] = sorted[i];
    }
    for (size_t i = 0; i < n; ++i) {
      if (sorted[i] >= lower_fence) {
        whisker_lo = sorted[i];
        break;
      }
    }
    for (size_t i = n; i-- > 0;) {
      if (sorted[i] <= upper_fence) {
        whisker_hi = sorted[i];
        break;
      }
    }
    const double stats[5] = {whisker_lo, q1, median, q3, whisker_hi};
    const datamunge_status st = add_box(p, (double)g, stats, outliers, 1, noutliers, color, 0.6);
    datamunge_free(outliers);
    datamunge_free(sorted);
    DATAMUNGE_TRY(st);
  }
  return DATAMUNGE_OK;
}

static datamunge_status boxplot_validate(const datamunge_cvec_f64* groups, size_t ngroups, size_t nnames) {
  if (ngroups == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::boxplot: groups must not be empty");
  if (nnames != 0 && nnames != ngroups) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::boxplot: names must match groups in size");
  }
  for (size_t g = 0; g < ngroups; ++g) {
    if (groups[g].size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::boxplot: group must not be empty");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_boxplot(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* groups,
                                        size_t ngroups, const datamunge_text* names, size_t nnames,
                                        datamunge_plot_RGB color) {
  DATAMUNGE_TRY(boxplot_validate(groups, ngroups, nnames));
  DATAMUNGE_TRY(boxplot_groups(p, groups, ngroups, color));
  if (nnames != 0) return datamunge_plot_x_tick_labels(p, names, nnames);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_boxplot_colors(datamunge_plot_PlotBuilder* p, const datamunge_cvec_f64* groups,
                                               size_t ngroups, const datamunge_text* names, size_t nnames,
                                               const datamunge_plot_RGB* colors, size_t ncolors) {
  if (ncolors == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::boxplot: colors must not be empty");
  const size_t first = p->vt->series_count(p->self);
  DATAMUNGE_TRY(datamunge_plot_boxplot(p, groups, ngroups, names, nnames, colors[0]));
  datamunge_plot_SeriesEdit e;
  memset(&e, 0, sizeof e);
  e.fields = DATAMUNGE_PLOT_EDIT_COLOR;
  for (size_t g = 0; g < ngroups; ++g) {
    e.color = colors[g % ncolors];
    DATAMUNGE_TRY(p->vt->edit_series(p->self, first + g, &e));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_pie(datamunge_plot_PlotBuilder* p, const double* values, size_t n,
                                    const datamunge_text* names, size_t nnames, const datamunge_plot_RGB* colors,
                                    size_t ncolors) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::pie: values must not be empty");
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    if (values[i] < 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::pie: values must be non-negative");
    total += values[i];
  }
  if (total <= 0.0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::pie: values must sum to a positive total");
  if (nnames != 0 && nnames != n) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::pie: names must match values in size");
  }
  const double kPi = 3.14159265358979323846;
  enum { kArcSegments = 24 };
  const datamunge_plot_RGB label_color = {17, 24, 39, 1.0};
  double angle = kPi / 2.0; /* start at 12 o'clock */
  for (size_t i = 0; i < n; ++i) {
    const double sweep = (values[i] / total) * 2.0 * kPi;
    const double end_angle = angle - sweep; /* sweep clockwise */
    double xs[kArcSegments + 2], ys[kArcSegments + 2];
    xs[0] = 0.0;
    ys[0] = 0.0;
    for (int s = 0; s <= kArcSegments; ++s) {
      const double t = angle + (end_angle - angle) * (double)s / (double)kArcSegments;
      xs[s + 1] = cos(t);
      ys[s + 1] = sin(t);
    }
    datamunge_plot_DataSeriesView s = datamunge_plot_DataSeriesView_default();
    s.kind = DATAMUNGE_PLOT_KIND_POLYGON;
    s.filled = true;
    s.color = ncolors == 0 ? kDefaultPalette[i % 8] : colors[i % ncolors];
    s.x = xs;
    s.nx = kArcSegments + 2;
    s.y = ys;
    s.ny = kArcSegments + 2;
    if (nnames != 0) s.label = names[i];
    DATAMUNGE_TRY(add(p, &s));
    const double mid = (angle + end_angle) / 2.0;
    if (nnames != 0) DATAMUNGE_TRY(datamunge_plot_text(p, 1.15 * cos(mid), 1.15 * sin(mid), names[i], label_color, 13.0, 0.5));
    angle = end_angle;
  }
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(p);
  settings->hide_axes = true;
  settings->show_grid = false;
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -1.4, 1.4));
  return datamunge_plot_PlotSettings_set_y_limits(settings, -1.4, 1.4);
}

datamunge_status datamunge_plot_qqnorm(datamunge_plot_PlotBuilder* p, const double* data, size_t n,
                                       datamunge_text label, datamunge_plot_RGB color) {
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RPlot::qqnorm: data must have at least two values");
  double* sorted = NULL;
  DATAMUNGE_TRY(sorted_copy(data, 1, n, &sorted));
  double* theoretical = (double*)alloc_n(n, sizeof *theoretical);
  if (!theoretical) {
    datamunge_free(sorted);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) theoretical[i] = std_normal_quantile(((double)i + 0.5) / (double)n);
  datamunge_status st = add_points(p, theoretical, n, sorted, n, label, color, 4.0);
  datamunge_free(theoretical);
  datamunge_free(sorted);
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Normal Q-Q"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("Theoretical Quantiles"));
  if (st == DATAMUNGE_OK) st = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Sample Quantiles"));
  return st;
}

/* ================================================================== palettes */

static int to8(double u) { return (int)(uint8_t)lround(255.0 * u); }

static datamunge_plot_RGB hsv(double h, double s, double v) {
  const double c = v * s, hp = h * 6.0, xx = c * (1.0 - fabs(fmod(hp, 2.0) - 1.0)), m = v - c;
  double r = 0, g = 0, b = 0;
  if (hp < 1) r = c, g = xx;
  else if (hp < 2) r = xx, g = c;
  else if (hp < 3) g = c, b = xx;
  else if (hp < 4) g = xx, b = c;
  else if (hp < 5) r = xx, b = c;
  else r = c, b = xx;
  return rgb(to8(r + m), to8(g + m), to8(b + m), 1.0);
}

static double seq(double a, double b, size_t len, size_t i) {
  return len <= 1 ? a : a + (b - a) * (double)i / (double)(len - 1);
}

datamunge_status datamunge_plot_terrain_colors(size_t n, datamunge_plot_RGB* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "terrain_colors: n must be at least 1");
  /* R: k = n %/% 2; hue 4/12 -> 2/12 -> 0, saturation 1 -> 1 -> 0, value 0.65 -> 0.9 -> 0.95. */
  const size_t k = n / 2;
  size_t o = 0;
  for (size_t i = 0; i < k; ++i) out[o++] = hsv(seq(4.0 / 12, 2.0 / 12, k, i), 1.0, seq(0.65, 0.9, k, i));
  const size_t rest = n - k;
  for (size_t i = 1; i <= rest; ++i)
    out[o++] = hsv(seq(2.0 / 12, 0.0, rest + 1, i), seq(1.0, 0.0, rest + 1, i), seq(0.9, 0.95, rest + 1, i));
  return DATAMUNGE_OK;
}

static datamunge_plot_RGB anchor_mix(const double (*anchors)[3], size_t k, double w) {
  int c[3];
  for (int j = 0; j < 3; ++j) c[j] = (int)lround((1.0 - w) * anchors[k][j] + w * anchors[k + 1][j]);
  return rgb(c[0], c[1], c[2], 1.0);
}

datamunge_status datamunge_plot_diverging_colors(size_t n, datamunge_plot_RGB* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "diverging_colors: n must be at least 1");
  static const double anchors[7][3] = {{33, 102, 172},  {103, 169, 207}, {209, 229, 240}, {247, 247, 247},
                                       {253, 219, 199}, {239, 138, 98},  {178, 24, 43}};
  for (size_t i = 0; i < n; ++i) {
    const double t = n == 1 ? 0.5 : (double)i / (double)(n - 1);
    const double u = t * 6.0;
    const size_t uk = (size_t)u;
    const size_t k = uk < 5 ? uk : 5;
    const double w = u - (double)k;
    out[i] = anchor_mix(anchors, k, w);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_viridis_colors(size_t n, datamunge_plot_RGB* out) {
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "viridis_colors: n must be at least 1");
  /* viridisLite::viridis(10), interpolated linearly. */
  static const double anchors[10][3] = {{68, 1, 84},    {72, 40, 120},  {62, 74, 137},  {49, 104, 142},
                                        {38, 130, 142}, {31, 158, 137}, {53, 183, 121}, {109, 205, 89},
                                        {180, 222, 44}, {253, 231, 37}};
  for (size_t i = 0; i < n; ++i) {
    const double t = n == 1 ? 0.0 : (double)i / (double)(n - 1);
    const double u = t * 9.0;
    const size_t uk = (size_t)u;
    const size_t k = uk < 8 ? uk : 8;
    const double w = u - (double)k;
    out[i] = anchor_mix(anchors, k, w);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_value_colors(const double* values, size_t n, const datamunge_plot_RGB* palette,
                                             size_t n_palette, double z_min, double z_max, datamunge_plot_RGB* out) {
  datamunge_plot_RGB viridis[256];
  if (n_palette == 0) {
    (void)datamunge_plot_viridis_colors(256, viridis);
    palette = viridis;
    n_palette = 256;
  }
  double lo = z_min, hi = z_max;
  if (isnan(lo) || isnan(hi)) {
    double data_lo = INFINITY, data_hi = -data_lo;
    for (size_t i = 0; i < n; ++i) {
      if (isnan(values[i])) continue;
      data_lo = min_d(data_lo, values[i]);
      data_hi = max_d(data_hi, values[i]);
    }
    if (isnan(lo)) lo = data_lo;
    if (isnan(hi)) hi = data_hi;
  }
  const double span = hi - lo;
  const double last = (double)(n_palette - 1);
  for (size_t i = 0; i < n; ++i) {
    const double v = values[i];
    if (isnan(v)) {
      out[i] = rgb(190, 190, 190, 1.0);
      continue;
    }
    const double t = (span > 0.0 && isfinite(span)) ? clamp_d((v - lo) / span, 0.0, 1.0) : 0.5;
    out[i] = palette[(size_t)lround(t * last)];
  }
  return DATAMUNGE_OK;
}
