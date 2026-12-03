/** @file image_sheet.c
 *  @brief Labelled image sheets drawn as diagrams (see image_sheet.h).
 */
#include <datamunge/plot/image_sheet.h>

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/plot.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

datamunge_plot_ImageSheetOptions datamunge_plot_ImageSheetOptions_default(void) {
  datamunge_plot_ImageSheetOptions o;
  o.title.data = "";
  o.title.size = 0;
  o.columns = 8;
  o.tile = 1.0;
  o.max_side = 32;
  o.label_width = 2.6;
  o.levels = 32;
  return o;
}

static datamunge_status validate(const datamunge_plot_SheetImage* im) {
  if (im->height == 0 || im->width == 0 || (im->channels != 1 && im->channels != 3) ||
      im->n_values != im->height * im->width * im->channels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "image_sheet: image values must be height \xC3\x97 width \xC3\x97 channels (1 or 3)");
  for (size_t i = 0; i < im->n_values; ++i)
    if (!isfinite(im->values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_sheet: values must be finite");
  return DATAMUNGE_OK;
}

/** @brief Pooling factor: the larger of ceil(height / max_side) and ceil(width / max_side). */
static size_t pool_factor(const datamunge_plot_SheetImage* im, size_t max_side) {
  const size_t a = (im->height + max_side - 1) / max_side, b = (im->width + max_side - 1) / max_side;
  return a < b ? b : a;
}

/** @brief Pools a validated image with factor @p f > 1 into a new array. */
static datamunge_status pool(const datamunge_plot_SheetImage* im, size_t f, size_t* height, size_t* width,
                             double** values) {
  const size_t h = (im->height + f - 1) / f, w = (im->width + f - 1) / f, ch = im->channels;
  double* out;
  if (h * w > SIZE_MAX / sizeof(double) / ch) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  out = (double*)datamunge_alloc(h * w * ch * sizeof(double));
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t r = 0; r < h; ++r)
    for (size_t c = 0; c < w; ++c)
      for (size_t k = 0; k < ch; ++k) {
        const size_t i_end = im->height < (r + 1) * f ? im->height : (r + 1) * f;
        const size_t j_end = im->width < (c + 1) * f ? im->width : (c + 1) * f;
        double s = 0;
        size_t n = 0;
        for (size_t i = r * f; i < i_end; ++i)
          for (size_t j = c * f; j < j_end; ++j) {
            s += im->values[(i * im->width + j) * ch + k];
            ++n;
          }
        out[(r * w + c) * ch + k] = s / (double)n;
      }
  *height = h;
  *width = w;
  *values = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_pool_image(const datamunge_plot_SheetImage* image, size_t max_side, size_t* height,
                                          size_t* width, double** values) {
  size_t f;
  if (max_side == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pool_image: max_side must be positive");
  DATAMUNGE_TRY(validate(image));
  f = pool_factor(image, max_side);
  if (f <= 1) {
    double* copy;
    if (image->n_values > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    copy = (double*)datamunge_alloc(image->n_values * sizeof(double));
    if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    memcpy(copy, image->values, image->n_values * sizeof(double));
    *height = image->height;
    *width = image->width;
    *values = copy;
    return DATAMUNGE_OK;
  }
  return pool(image, f, height, width, values);
}

/** @brief Position in [0, 1] on the scale, rounded to one of @p levels steps (0 or 1: continuous). */
static double level(double v, double lo, double hi, size_t levels) {
  double t = (v - lo) / (hi - lo);
  t = t < 0.0 ? 0.0 : t; /* std::clamp(t, 0, 1) as libstdc++ evaluates it */
  t = 1.0 < t ? 1.0 : t;
  return levels > 1 ? round(t * (double)(levels - 1)) / (double)(levels - 1) : t;
}

static int byte_of(double t) { return (int)lround(255.0 * t); }

/** @brief Shared state of one sheet. */
typedef struct Sheet {
  datamunge_plot_RGB viridis[DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE];  /**< Heat palette. */
  datamunge_plot_RGB diverging[DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE]; /**< Signed palette. */
  datamunge_plot_RGB* cells;                                           /**< Cell buffer. */
  size_t n_cells;                                                      /**< Its capacity. */
} Sheet;

static datamunge_status draw_tile(datamunge_plot_Diagram* d, Sheet* S, const datamunge_plot_SheetRow* row,
                                  const datamunge_plot_SheetImage* source, const datamunge_plot_ImageSheetOptions* o,
                                  double left, double top, double m, const datamunge_plot_ColorScale* signed_scale,
                                  const datamunge_plot_ColorScale* heat) {
  const double T = o->tile, caption = 0.34;
  datamunge_plot_SheetImage im = *source;
  double* pooled = NULL;
  const size_t f = pool_factor(source, o->max_side);
  size_t cells;
  datamunge_status st = DATAMUNGE_OK;
  double cw, ch;
  datamunge_plot_DiagramStroke frame = DATAMUNGE_PLOT_DIAGRAM_STROKE_INIT;
  datamunge_plot_DiagramPoint corner, outline[5];
  if (f > 1) {
    DATAMUNGE_TRY(pool(source, f, &im.height, &im.width, &pooled));
    im.values = pooled;
    im.n_values = im.height * im.width * im.channels;
  }
  cw = T / (double)im.width;
  ch = T / (double)im.height;
  cells = im.height * im.width;
  if (cells > S->n_cells) {
    datamunge_plot_RGB* grown;
    if (cells > SIZE_MAX / sizeof *grown) {
      datamunge_free(pooled);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    grown = (datamunge_plot_RGB*)datamunge_realloc(S->cells, cells * sizeof *grown);
    if (!grown) {
      datamunge_free(pooled);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
    S->cells = grown;
    S->n_cells = cells;
  }
  for (size_t i = 0; i < im.height && st == DATAMUNGE_OK; ++i)
    for (size_t j = 0; j < im.width; ++j) {
      const double* v = &im.values[(i * im.width + j) * im.channels];
      const size_t L = o->levels;
      datamunge_plot_RGB* c = &S->cells[i * im.width + j];
      if (im.channels == 3) {
        c->r = byte_of(level(v[0], row->low, row->high, L));
        c->g = byte_of(level(v[1], row->low, row->high, L));
        c->b = byte_of(level(v[2], row->low, row->high, L));
        c->alpha = 1.0;
      } else if (row->scale == DATAMUNGE_PLOT_SHEET_SCALE_SIGNED) {
        st = datamunge_plot_ColorScale_color(signed_scale, -m + 2 * m * level(v[0], -m, m, L), c);
      } else if (row->scale == DATAMUNGE_PLOT_SHEET_SCALE_HEAT) {
        st = datamunge_plot_ColorScale_color(heat, row->low + (row->high - row->low) * level(v[0], row->low, row->high, L),
                                             c);
      } else {
        const int g = byte_of(level(v[0], row->low, row->high, L));
        c->r = c->g = c->b = g;
        c->alpha = 1.0;
      }
      if (st != DATAMUNGE_OK) break;
    }
  corner.x = left;
  corner.y = top;
  if (st == DATAMUNGE_OK) st = datamunge_plot_Diagram_raster(d, corner, cw, ch, im.width, S->cells, cells);
  datamunge_free(pooled);
  DATAMUNGE_TRY(st);
  frame.color.r = 148;
  frame.color.g = 163;
  frame.color.b = 184;
  frame.width = 0.6;
  outline[0].x = left;
  outline[0].y = top;
  outline[1].x = left + T;
  outline[1].y = top;
  outline[2].x = left + T;
  outline[2].y = top - T;
  outline[3].x = left;
  outline[3].y = top - T;
  outline[4].x = left;
  outline[4].y = top;
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(d, outline, 5, &frame));
  if (source->label.size) {
    const datamunge_plot_RGB grey = {71, 85, 105, 1.0};
    datamunge_plot_DiagramPoint at;
    at.x = left + T / 2;
    at.y = top - T - caption * 0.55;
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, at, source->label, 11, grey));
  }
  return DATAMUNGE_OK;
}

static datamunge_status draw(const datamunge_plot_SheetRow* rows, size_t n, const datamunge_plot_ImageSheetOptions* o,
                             Sheet* S, datamunge_plot_Diagram* d) {
  const double T = o->tile, gap = 0.12 * T, caption = 0.34, x0 = o->label_width;
  const datamunge_plot_RGB ink = {15, 23, 42, 1.0};
  double y = 0;
  DATAMUNGE_TRY(datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, S->viridis));
  DATAMUNGE_TRY(datamunge_plot_diverging_colors(DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE, S->diverging));
  if (o->title.size) {
    datamunge_plot_DiagramPoint at;
    at.x = x0 + 0.5 * (double)o->columns * (T + gap);
    at.y = y + 0.35;
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, at, o->title, 20, ink));
    y -= 0.25;
  }
  for (size_t r = 0; r < n; ++r) {
    const datamunge_plot_SheetRow* row = &rows[r];
    const size_t wrapped = (row->n_images + o->columns - 1) / o->columns;
    const size_t lines = 1 < wrapped ? wrapped : 1;
    const double row_top = y;
    const double a = fabs(row->low), b = fabs(row->high), m = a < b ? b : a;
    datamunge_plot_ColorScale signed_scale, heat;
    DATAMUNGE_TRY(datamunge_plot_ColorScale_diverging(-m, m, 0.0, S->diverging, DATAMUNGE_PLOT_DIVERGING_PALETTE_SIZE,
                                                      &signed_scale));
    DATAMUNGE_TRY(
        datamunge_plot_ColorScale_sequential(row->low, row->high, S->viridis, DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, &heat));
    for (size_t q = 0; q < row->n_images; ++q) {
      const double left = x0 + (double)(q % o->columns) * (T + gap);
      const double top = row_top - (double)(q / o->columns) * (T + gap + caption);
      DATAMUNGE_TRY(draw_tile(d, S, row, &row->images[q], o, left, top, m, &signed_scale, &heat));
    }
    if (row->label.size) {
      datamunge_plot_DiagramPoint at;
      at.x = x0 / 2 - 0.05;
      at.y = row_top - T * 0.35;
      DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, at, row->label, 14, ink));
    }
    if (row->note.size) {
      const datamunge_plot_RGB grey = {100, 116, 139, 1.0};
      datamunge_plot_DiagramPoint at;
      at.x = x0 / 2 - 0.05;
      at.y = row_top - T * 0.35 - 0.3;
      DATAMUNGE_TRY(datamunge_plot_Diagram_label(d, at, row->note, 10, grey));
    }
    y = row_top - (double)lines * (T + gap + caption) - 0.15;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_image_sheet(const datamunge_plot_SheetRow* rows, size_t n,
                                           const datamunge_plot_ImageSheetOptions* options,
                                           datamunge_plot_Diagram** out) {
  datamunge_plot_ImageSheetOptions defaults;
  datamunge_plot_Diagram* d = NULL;
  Sheet* S;
  size_t total = 0;
  datamunge_status st;
  if (!options) {
    defaults = datamunge_plot_ImageSheetOptions_default();
    options = &defaults;
  }
  if (options->columns == 0 || options->max_side == 0 || !(options->tile > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_sheet: columns, max_side and tile must be positive");
  for (size_t r = 0; r < n; ++r) {
    if (!(rows[r].high > rows[r].low) || !isfinite(rows[r].low) || !isfinite(rows[r].high))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_sheet: each row needs finite low < high");
    for (size_t q = 0; q < rows[r].n_images; ++q) DATAMUNGE_TRY(validate(&rows[r].images[q]));
    total += rows[r].n_images;
  }
  if (total == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "image_sheet: no images");
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1400, &d));
  S = (Sheet*)datamunge_alloc(sizeof *S);
  if (!S) {
    datamunge_plot_Diagram_free(d);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  S->cells = NULL;
  S->n_cells = 0;
  st = draw(rows, n, options, S, d);
  datamunge_free(S->cells);
  datamunge_free(S);
  if (st != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(d);
    return st;
  }
  *out = d;
  return DATAMUNGE_OK;
}
