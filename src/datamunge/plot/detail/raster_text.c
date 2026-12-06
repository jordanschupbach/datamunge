/** @file raster_text.c
 *  @brief Flattens embedded Computer Modern glyphs and integrates their pixel coverage.
 */
#include "raster_text.h"

#include "../cmu_serif_font_data.h"
#include "text.h"

#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <string.h>

/** @brief A point in device pixels. */
typedef struct Point {
  double x; /**< Column coordinate. */
  double y; /**< Row coordinate. */
} Point;

/** @brief An oriented straight edge of a flattened glyph contour. */
typedef struct Edge {
  Point from; /**< Initial point. */
  Point to;   /**< Final point. */
} Edge;

/** @brief Grows from caller-provided scratch for use by short runs. */
typedef struct Outline {
  Edge* edges;     /**< Active scratch storage. */
  size_t count;    /**< Number of written edges. */
  size_t capacity; /**< Number of available edges. */
  Edge* local;     /**< Initial scratch storage, owned by the caller. */
} Outline;

/** @brief A glyph's transform from font units to device pixels. */
typedef struct GlyphPosition {
  Point anchor;  /**< Text anchor in device pixels. */
  double origin; /**< Glyph's baseline offset, before anchoring. */
  double shift;  /**< Start, middle, or end adjustment in device pixels. */
  double scale;  /**< Device pixels per font unit. */
  bool vertical; /**< Rotate around the anchor if true. */
} GlyphPosition;

/** @brief Returns the lesser value while retaining the first value on ties. */
static inline double min_double(double a, double b) { return b < a ? b : a; }

/** @brief Returns the greater value while retaining the first value on ties. */
static inline double max_double(double a, double b) { return a < b ? b : a; }

/** @brief Appends one signed edge, growing the scratch buffer when needed. */
static inline datamunge_status add_edge(Outline* outline, Point from, Point to) {
  if (outline->count == outline->capacity) {
    if (outline->capacity > SIZE_MAX / sizeof(Edge) / 2)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot text outline is too large");
    const size_t capacity = outline->capacity * 2;
    Edge* edges;
    if (outline->edges == outline->local) {
      edges = datamunge_alloc(capacity * sizeof(*edges));
      if (edges) memcpy(edges, outline->local, outline->count * sizeof(*edges));
    } else {
      edges = datamunge_realloc(outline->edges, capacity * sizeof(*edges));
    }
    if (!edges) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot text outline");
    outline->edges = edges;
    outline->capacity = capacity;
  }
  outline->edges[outline->count++] = (Edge){from, to};
  return DATAMUNGE_OK;
}

/** @brief Maps the next outline coordinate to the anchored and possibly rotated device position. */
static inline Point glyph_point(const int16_t* points, size_t* next, GlyphPosition position) {
  const double u = position.origin + points[*next] * position.scale + position.shift;
  const double v = -points[*next + 1] * position.scale;
  *next += 2;
  return position.vertical ? (Point){position.anchor.x + v, position.anchor.y - u}
                           : (Point){position.anchor.x + u, position.anchor.y + v};
}

/** @brief Appends the flattened outline of one positioned glyph. */
static datamunge_status glyph_edges(Outline* outline, size_t index, GlyphPosition position) {
  const datamunge_plot_CmuSerifGlyph* glyph = &datamunge_plot_cmu_serif_glyphs[index];
  const int16_t* points = datamunge_plot_cmu_serif_points + 2U * glyph->point_begin;
  Point start = {0}, pen = {0};
  size_t next = 0;
  for (uint32_t i = 0; i < glyph->op_count; ++i) {
    const uint8_t op = datamunge_plot_cmu_serif_ops[glyph->op_begin + i];
    switch (op) {
      case DATAMUNGE_PLOT_CMU_SERIF_MOVE:
        start = pen = glyph_point(points, &next, position);
        break;
      case DATAMUNGE_PLOT_CMU_SERIF_LINE: {
        const Point p = glyph_point(points, &next, position);
        DATAMUNGE_TRY(add_edge(outline, pen, p));
        pen = p;
        break;
      }
      case DATAMUNGE_PLOT_CMU_SERIF_QUAD:
      case DATAMUNGE_PLOT_CMU_SERIF_CUBIC: {
        const bool cubic = op == DATAMUNGE_PLOT_CMU_SERIF_CUBIC;
        const Point c1 = glyph_point(points, &next, position);
        const Point c2 = glyph_point(points, &next, position);
        const Point end = cubic ? glyph_point(points, &next, position) : c2;
        const double hull = hypot(c1.x - pen.x, c1.y - pen.y) + hypot(c2.x - c1.x, c2.y - c1.y) +
                            (cubic ? hypot(end.x - c2.x, end.y - c2.y) : 0.0);
        const int steps = (int)min_double(max_double(ceil(sqrt(hull) * 1.5), 1.0), 24.0);
        Point prev = pen;
        for (int s = 1; s <= steps; ++s) {
          const double t = (double)s / steps;
          const double m = 1.0 - t;
          Point p;
          if (cubic) {
            const double a = m * m * m, b = 3 * m * m * t, c = 3 * m * t * t, d = t * t * t;
            p = (Point){a * pen.x + b * c1.x + c * c2.x + d * end.x,
                        a * pen.y + b * c1.y + c * c2.y + d * end.y};
          } else {
            const double a = m * m, b = 2 * m * t, c = t * t;
            p = (Point){a * pen.x + b * c1.x + c * c2.x, a * pen.y + b * c1.y + c * c2.y};
          }
          DATAMUNGE_TRY(add_edge(outline, prev, p));
          prev = p;
        }
        pen = end;
        break;
      }
      case DATAMUNGE_PLOT_CMU_SERIF_CLOSE:
        if (pen.x != start.x || pen.y != start.y) DATAMUNGE_TRY(add_edge(outline, pen, start));
        pen = start;
        break;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Converts a rounded coordinate, clipping to the raster before integer conversion. */
static inline int clip_pixel(double coord, int limit) {
  return (int)min_double(max_double(0.0, coord), (double)limit);
}

/** @brief Adds the edge's signed coverage to rows with three columns of padding each. */
static void accumulate_edge(float* acc, int width, int height, Point from, Point to) {
  if (from.y == to.y) return;
  const float dir = from.y < to.y ? 1.0f : -1.0f;
  if (from.y > to.y) {
    const Point tmp = from;
    from = to;
    to = tmp;
  }
  const double dxdy = (to.x - from.x) / (to.y - from.y);
  const int row_begin = clip_pixel(floor(from.y), height);
  const int row_end = clip_pixel(ceil(to.y), height);
  const size_t stride = (size_t)width + 3;
  double x = from.x + (max_double(from.y, (double)row_begin) - from.y) * dxdy;
  for (int row = row_begin; row < row_end; ++row) {
    const double dy = min_double((double)row + 1.0, to.y) - max_double((double)row, from.y);
    const double x_next = x + dxdy * dy;
    const float d = (float)dy * dir;
    const double lo = min_double(max_double(min_double(x, x_next), 0.0), (double)width);
    const double hi = min_double(max_double(max_double(x, x_next), 0.0), (double)width);
    float* cells = acc + (size_t)row * stride;
    const size_t lo_i = (size_t)floor(lo);
    const size_t hi_i = (size_t)ceil(hi);
    if (hi_i <= lo_i + 1) {
      const double mid = 0.5 * (lo + hi) - (double)lo_i;
      cells[lo_i] += d * (float)(1.0 - mid);
      cells[lo_i + 1] += d * (float)mid;
    } else {
      const double s = 1.0 / (hi - lo);
      const double lo_f = lo - (double)lo_i;
      const double a0 = 0.5 * s * (1.0 - lo_f) * (1.0 - lo_f);
      const double hi_f = hi - (double)hi_i + 1.0;
      const double am = 0.5 * s * hi_f * hi_f;
      cells[lo_i] += d * (float)a0;
      if (hi_i == lo_i + 2) {
        cells[lo_i + 1] += d * (float)(1.0 - a0 - am);
      } else {
        const double a1 = s * (1.5 - lo_f);
        cells[lo_i + 1] += d * (float)(a1 - a0);
        for (size_t c = lo_i + 2; c < hi_i - 1; ++c) cells[c] += d * (float)s;
        const double a2 = a1 + (double)(hi_i - lo_i - 3) * s;
        cells[hi_i - 1] += d * (float)(1.0 - a2 - am);
      }
      cells[hi_i] += d * (float)am;
    }
    x = x_next;
  }
}

/** @brief Composites a complete shape using signed horizontal coverage sums and serif gamma. */
static datamunge_status composite(datamunge_plot_Raster image, const Outline* outline,
    datamunge_plot_RGB color) {
  if (!outline->count) return DATAMUNGE_OK;
  double min_x = outline->edges[0].from.x, max_x = min_x;
  double min_y = outline->edges[0].from.y, max_y = min_y;
  for (size_t i = 0; i < outline->count; ++i) {
    const Edge e = outline->edges[i];
    min_x = min_double(min_double(min_x, e.from.x), e.to.x);
    max_x = max_double(max_double(max_x, e.from.x), e.to.x);
    min_y = min_double(min_double(min_y, e.from.y), e.to.y);
    max_y = max_double(max_double(max_y, e.from.y), e.to.y);
  }

  const int ox = clip_pixel(floor(min_x), (int)image.width);
  const int oy = clip_pixel(floor(min_y), (int)image.height);
  const int width = clip_pixel(ceil(max_x) + 1.0, (int)image.width) - ox;
  const int height = clip_pixel(ceil(max_y) + 1.0, (int)image.height) - oy;
  if (width <= 0 || height <= 0) return DATAMUNGE_OK;

  const size_t stride = (size_t)width + 3;
  if ((size_t)height > SIZE_MAX / sizeof(float) / stride)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot text coverage is too large");
  const size_t count = stride * (size_t)height;
  float local[1024];
  float* acc = local;
  if (count <= sizeof(local) / sizeof(*local)) {
    memset(local, 0, count * sizeof(*local));
  } else {
    acc = datamunge_calloc(count, sizeof(*acc));
    if (!acc) return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot text coverage");
  }

  for (size_t i = 0; i < outline->count; ++i) {
    const Edge e = outline->edges[i];
    accumulate_edge(acc, width, height,
        (Point){e.from.x - ox, e.from.y - oy}, (Point){e.to.x - ox, e.to.y - oy});
  }
  const double opacity = min_double(max_double(color.alpha, 0.0), 1.0);
  for (int row = 0; row < height; ++row) {
    float sum = 0.0f;
    const float* cells = acc + (size_t)row * stride;
    for (int col = 0; col < width; ++col) {
      sum += cells[col];
      const double coverage = min_double(1.0, (double)fabsf(sum));
      if (coverage > 1.0 / 255.0) {
        datamunge_plot_raster_blend_pixel(image, ox + col, oy + row, color, opacity * pow(coverage, 0.8));
      }
    }
  }
  if (acc != local) datamunge_free(acc);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_raster_text(datamunge_plot_Raster raster,
    double x, double y, const char* text, size_t size, datamunge_plot_RGB color, double px,
    datamunge_plot_TextAnchor anchor, bool vertical) {
  if (size == 0 || px <= 0.0 || !raster.width || !raster.height) return DATAMUNGE_OK;
  if (!text || !isfinite(x) || !isfinite(y) || !isfinite(px) || isnan(color.alpha))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot text requires bytes, finite geometry, and a numeric opacity");
  if (color.alpha <= 0.0) return DATAMUNGE_OK;
  x *= raster.scale;
  y *= raster.scale;
  px *= raster.scale;
  if (!(fabs(x) <= INT_MAX && fabs(y) <= INT_MAX && px <= INT_MAX))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot text device geometry is too large");

  size_t local_indices[64];
  double local_offsets[64];
  size_t* indices = local_indices;
  double* offsets = local_offsets;
  if (size > sizeof(local_indices) / sizeof(*local_indices)) {
    if (size > SIZE_MAX / sizeof(*offsets) || size > SIZE_MAX / sizeof(*indices))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "plot text layout is too large");
    indices = datamunge_alloc(size * sizeof(*indices));
    offsets = datamunge_alloc(size * sizeof(*offsets));
    if (!indices || !offsets) {
      datamunge_free(indices);
      datamunge_free(offsets);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate plot text layout");
    }
  }
  double advance;
  const size_t glyphs = datamunge_plot_detail_layout_glyphs(text, size, indices, offsets, &advance);
  const double scale = px / DATAMUNGE_PLOT_CMU_SERIF_UNITS_PER_EM;
  const double width = advance * scale;
  const double shift = anchor == DATAMUNGE_PLOT_TEXT_MIDDLE ? -width / 2.0
                     : anchor == DATAMUNGE_PLOT_TEXT_END ? -width : 0.0;

  Edge local_edges[128];
  Outline outline = {local_edges, 0, sizeof(local_edges) / sizeof(*local_edges), local_edges};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < glyphs && status == DATAMUNGE_OK; ++i) {
    const GlyphPosition position = {{x, y}, offsets[i] * scale, shift, scale, vertical};
    status = glyph_edges(&outline, indices[i], position);
  }
  if (status == DATAMUNGE_OK) status = composite(raster, &outline, color);
  if (indices != local_indices) {
    datamunge_free(indices);
    datamunge_free(offsets);
  }
  if (outline.edges != local_edges) datamunge_free(outline.edges);
  return status;
}
