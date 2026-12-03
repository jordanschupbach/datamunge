/** @file clipped_voronoi.c
 *  @brief Bounded nearest-site half-plane clipping and equal-scale native plots. */
#include <datamunge/geometry/clipped_voronoi.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Growable point array. */
typedef struct Points {
  datamunge_geometry_Point2D* data; /**< Storage. */
  size_t size;                      /**< Used. */
  size_t capacity;                  /**< Allocated. */
} Points;

/** @brief Ensures room for @p extra more points. */
static datamunge_status reserve(Points* v, size_t extra) {
  if (extra <= v->capacity - v->size) return DATAMUNGE_OK;
  if (extra > SIZE_MAX / 2 - v->size) return DATAMUNGE_NO_MEMORY;
  size_t cap = v->capacity ? v->capacity : 8;
  while (cap - v->size < extra) cap *= 2;
  if (cap > SIZE_MAX / sizeof *v->data) return DATAMUNGE_NO_MEMORY;
  datamunge_geometry_Point2D* d = (datamunge_geometry_Point2D*)datamunge_realloc(v->data, cap * sizeof *d);
  if (!d) return DATAMUNGE_NO_MEMORY;
  v->data = d;
  v->capacity = cap;
  return DATAMUNGE_OK;
}

/** @brief Appends one point. */
static datamunge_status push(Points* v, datamunge_geometry_Point2D p) {
  DATAMUNGE_TRY(reserve(v, 1));
  v->data[v->size++] = p;
  return DATAMUNGE_OK;
}

void datamunge_geometry_ClippedVoronoi_free(datamunge_geometry_ClippedVoronoi* v) {
  if (!v) return;
  datamunge_free(v->cell_points);
  datamunge_free(v->cell_offsets);
  datamunge_free(v->steps);
  datamunge_free(v->step_points);
  memset(v, 0, sizeof *v);
}

/** @brief The clipping loop (outputs allocated as it goes). */
static datamunge_status run(const datamunge_geometry_Point2D* sites, size_t n, datamunge_geometry_VoronoiBox box,
                            size_t max_records, datamunge_geometry_ClippedVoronoi* r, Points* poly, Points* out,
                            Points* cells, Points* snaps) {
  size_t captured = 0, step_capacity = 0;
  r->cell_offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!r->cell_offsets) return DATAMUNGE_NO_MEMORY;
  r->cell_offsets[0] = 0;
  for (size_t i = 0; i < n; ++i) {
    poly->size = 0;
    const datamunge_geometry_Point2D corners[4] = {
        {box.xmin, box.ymin}, {box.xmax, box.ymin}, {box.xmax, box.ymax}, {box.xmin, box.ymax}};
    for (int k = 0; k < 4; ++k) DATAMUNGE_TRY(push(poly, corners[k]));
    for (size_t j = 0; j < n; ++j) {
      if (j == i) continue;
      ++r->halfplanes;
      const long double ax = 2 * ((long double)sites[j].x - sites[i].x),
                        ay = 2 * ((long double)sites[j].y - sites[i].y);
      const long double c = ((long double)sites[j].x - sites[i].x) * ((long double)sites[j].x + sites[i].x) +
                            ((long double)sites[j].y - sites[i].y) * ((long double)sites[j].y + sites[i].y);
      out->size = 0;
      if (poly->size) {
        datamunge_geometry_Point2D p = poly->data[poly->size - 1];
        long double fp = ax * p.x + ay * p.y - c;
        for (size_t k = 0; k < poly->size; ++k) {
          const datamunge_geometry_Point2D q = poly->data[k];
          if (++r->edge_tests > 20000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Voronoi edge tests");
          const long double fq = ax * q.x + ay * q.y - c;
          if ((fp <= 0) != (fq <= 0)) {
            const long double t = fp / (fp - fq);
            const datamunge_geometry_Point2D v = {(double)((long double)p.x + t * ((long double)q.x - p.x)),
                                                  (double)((long double)p.y + t * ((long double)q.y - p.y))};
            if (!isfinite(v.x) || !isfinite(v.y)) return datamunge_error(DATAMUNGE_OVERFLOW, "Voronoi intersection");
            DATAMUNGE_TRY(push(out, v));
          }
          if (fq <= 0) DATAMUNGE_TRY(push(out, q));
          p = q;
          fp = fq;
        }
      }
      Points t = *poly;
      *poly = *out;
      *out = t;
      if (r->nsteps < max_records) {
        if (poly->size > 1000000 - captured) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Voronoi capture vertices");
        captured += poly->size;
        if (r->nsteps == step_capacity) {
          size_t cap = step_capacity ? 2 * step_capacity : 16;
          datamunge_geometry_VoronoiClipStep* s =
              (datamunge_geometry_VoronoiClipStep*)datamunge_realloc(r->steps, cap * sizeof *s);
          if (!s) return DATAMUNGE_NO_MEMORY;
          r->steps = s;
          step_capacity = cap;
        }
        datamunge_geometry_VoronoiClipStep st = {i, j, snaps->size, poly->size};
        DATAMUNGE_TRY(reserve(snaps, poly->size));
        if (poly->size) memcpy(snaps->data + snaps->size, poly->data, poly->size * sizeof *poly->data);
        snaps->size += poly->size;
        r->steps[r->nsteps++] = st;
      }
    }
    DATAMUNGE_TRY(reserve(cells, poly->size));
    if (poly->size) memcpy(cells->data + cells->size, poly->data, poly->size * sizeof *poly->data);
    cells->size += poly->size;
    r->cell_offsets[i + 1] = cells->size;
    r->ncells = i + 1;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_clipped_voronoi(const datamunge_geometry_Point2D* sites, size_t n,
                                                    datamunge_geometry_VoronoiBox box, size_t max_records,
                                                    datamunge_geometry_ClippedVoronoi* out) {
  memset(out, 0, sizeof *out);
  const double bounds[4] = {box.xmin, box.xmax, box.ymin, box.ymax};
  for (int k = 0; k < 4; ++k)
    if (!isfinite(bounds[k]) || fabs(bounds[k]) > 1e100) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Voronoi bounds");
  if (box.xmin >= box.xmax || box.ymin >= box.ymax) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Voronoi viewport");
  if (n > 1000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Voronoi sites");
  for (size_t i = 0; i < n; ++i) {
    const datamunge_geometry_Point2D p = sites[i];
    if (!isfinite(p.x) || !isfinite(p.y) || fabs(p.x) > 1e100 || fabs(p.y) > 1e100)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Voronoi point");
    for (size_t j = 0; j < i; ++j)
      if (p.x == sites[j].x && p.y == sites[j].y) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Voronoi duplicate");
  }
  Points poly = {NULL, 0, 0}, scratch = {NULL, 0, 0}, cells = {NULL, 0, 0}, snaps = {NULL, 0, 0};
  const datamunge_status st = run(sites, n, box, max_records, out, &poly, &scratch, &cells, &snaps);
  datamunge_free(poly.data);
  datamunge_free(scratch.data);
  out->cell_points = cells.data;
  out->step_points = snaps.data;
  if (st != DATAMUNGE_OK) datamunge_geometry_ClippedVoronoi_free(out);
  return st;
}

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c = {r, g, b, 1.0};
  return c;
}

datamunge_status datamunge_geometry_clipped_voronoi_plot(datamunge_plot_PlotBuilder* p,
                                                         const datamunge_geometry_Point2D* sites, size_t nsites,
                                                         datamunge_geometry_VoronoiBox box,
                                                         const datamunge_geometry_Point2D* cell_points,
                                                         const size_t* cell_offsets, size_t ncells) {
  size_t most = nsites;
  for (size_t c = 0; c < ncells; ++c) {
    const size_t k = cell_offsets[c + 1] - cell_offsets[c];
    if (most < k) most = k;
  }
  double* buf = (double*)datamunge_alloc((2 * most + 1) * sizeof(double));
  if (!buf) return DATAMUNGE_NO_MEMORY;
  double* x = buf;
  double* y = buf + most;
  datamunge_status st = DATAMUNGE_OK;
  for (size_t c = 0; c < ncells && st == DATAMUNGE_OK; ++c) {
    const size_t a = cell_offsets[c], k = cell_offsets[c + 1] - a;
    for (size_t i = 0; i < k; ++i) {
      x[i] = cell_points[a + i].x;
      y[i] = cell_points[a + i].y;
    }
    if (k) st = datamunge_plot_polygon(p, x, k, y, k, rgb(129, 140, 248), false);
  }
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < nsites; ++i) {
      x[i] = sites[i].x;
      y[i] = sites[i].y;
    }
    st = datamunge_plot_points(p, x, nsites, y, nsites, datamunge_text_of("actual sites"), rgb(220, 38, 38), 6);
  }
  datamunge_free(buf);
  DATAMUNGE_TRY(st);
  const double wx = box.xmax - box.xmin, wy = box.ymax - box.ymin;
  const double span = wx < wy ? wy : wx, cx = (box.xmin + box.xmax) / 2, cy = (box.ymin + box.ymax) / 2;
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
  datamunge_plot_PlotSettings_set_size(s, 760, 800);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(s, 80, 40, 72, 88));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, cx - span / 2, cx + span / 2));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(s, cy - span / 2, cy + span / 2));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Actual clipped nearest-site cells")));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}

datamunge_status datamunge_geometry_voronoi_example_sites(datamunge_geometry_Point2D out[24]) {
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, 1234567);
  datamunge_random_Source src = datamunge_random_MersenneTwister32_source(&engine);
  for (int i = 0; i < 24; ++i) {
    DATAMUNGE_TRY(datamunge_random_uniform(&src, 1, 9, &out[i].x));
    DATAMUNGE_TRY(datamunge_random_uniform(&src, 1, 9, &out[i].y));
  }
  return DATAMUNGE_OK;
}
