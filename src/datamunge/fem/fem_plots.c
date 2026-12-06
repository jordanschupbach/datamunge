/** @file fem_plots.c
 *  @brief Finite-element figures: element L2 errors, mesh, field and error panels.
 */
#include <datamunge/fem/fem_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/chart_layers.h>
#include <datamunge/plot/heatmap.h>
#include <datamunge/plot/palette.h>

#include <math.h>
#include <stdarg.h>
#include <stdint.h>

/** @brief Pi used to convert triangle angles from radians to degrees. */
#define FP_PI 3.141592653589793

/** @brief "%.2e" for very small or large magnitudes, else format_value(v, 3). */
static void fp_compact(double v, char* buf) {
  const double a = fabs(v);
  if (a != 0 && (a < 1e-3 || a >= 1e6))
    datamunge_text_snprintf(buf, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE, "%.2e", v);
  else
    datamunge_plot_format_value(v, 3, buf, DATAMUNGE_PLOT_FORMAT_VALUE_SIZE);
}

/** @brief Sets a plot text from a printf format (numbers as in the C locale). */
static datamunge_status fp_textf(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField which, const char* format,
                                 ...) {
  datamunge_text_buffer buffer = {0};
  char* s = NULL;
  datamunge_status st;
  va_list args;
  va_start(args, format);
  datamunge_text_vappendf(&buffer, format, args);
  va_end(args);
  DATAMUNGE_TRY(datamunge_text_take(&buffer, &s));
  st = datamunge_plot_set_text(p, which, datamunge_text_of(s));
  datamunge_free(s);
  return st;
}

/** @brief Return the unsigned area of a triangle with validated node indices. */
static double fp_area(const datamunge_geometry_Point2D* n, datamunge_geometry_Triangle t) {
  const datamunge_geometry_Point2D a = n[t.a], b = n[t.b], c = n[t.c];
  return 0.5 * fabs((b.x - a.x) * (c.y - a.y) - (c.x - a.x) * (b.y - a.y));
}

/** @brief Check that mesh and solution counts agree and all triangle indices are valid. */
static datamunge_status fp_check(size_t n_nodes, const datamunge_geometry_Triangle* tris, size_t n_tris, size_t n_u,
                                 const char* who) {
  size_t k;
  if (n_nodes == 0 || n_tris == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: empty mesh", who);
  if (n_u != n_nodes) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: one value per mesh node", who);
  for (k = 0; k < n_tris; ++k)
    if (tris[k].a >= n_nodes || tris[k].b >= n_nodes || tris[k].c >= n_nodes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: triangle refers to a missing node", who);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fem_element_l2_errors(const datamunge_geometry_Point2D* nodes, size_t n_nodes,
                                                const datamunge_geometry_Triangle* triangles, size_t n_triangles,
                                                const double* u, size_t n_u, datamunge_fem_ExactSolution exact,
                                                void* user, double* out) {
  size_t k;
  DATAMUNGE_TRY(fp_check(n_nodes, triangles, n_triangles, n_u, "element_l2_errors"));
  for (k = 0; k < n_triangles; ++k) {
    const datamunge_geometry_Triangle t = triangles[k];
    const size_t v[3] = {t.a, t.b, t.c};
    double s = 0;
    int e;
    for (e = 0; e < 3; ++e) {
      const size_t i = v[e], j = v[(e + 1) % 3];
      const double x = 0.5 * (nodes[i].x + nodes[j].x), y = 0.5 * (nodes[i].y + nodes[j].y);
      double ex = 0, d;
      DATAMUNGE_TRY(exact(user, x, y, &ex));
      d = 0.5 * (u[i] + u[j]) - ex;
      s += d * d;
    }
    out[k] = sqrt(fp_area(nodes, t) / 3 * s);
  }
  return DATAMUNGE_OK;
}

/** @brief Fills one triangle with @p color. */
static datamunge_status fp_triangle(datamunge_plot_PlotBuilder* p, const datamunge_geometry_Point2D* n,
                                    datamunge_geometry_Triangle t, const datamunge_plot_ColorScale* scale,
                                    double value) {
  const double x[3] = {n[t.a].x, n[t.b].x, n[t.c].x}, y[3] = {n[t.a].y, n[t.b].y, n[t.c].y};
  datamunge_plot_RGB color;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_color(scale, value, &color));
  return datamunge_plot_polygon(p, x, 3, y, 3, color, true);
}

/** @brief First smallest and last largest of @p v (std::ranges::minmax on NaN-free data). */
static void fp_minmax(const double* v, size_t n, double* lo, double* hi) {
  size_t i;
  *lo = *hi = v[0];
  for (i = 1; i < n; ++i) {
    if (v[i] < *lo) *lo = v[i];
    if (!(v[i] < *hi)) *hi = v[i];
  }
}

/** @brief Set both axis intervals after the caller computes the padded mesh bounds. */
static datamunge_status fp_limits(datamunge_plot_PlotBuilder* p, double x0, double x1, double y0, double y1) {
  datamunge_plot_PlotSettings* s = datamunge_plot_settings(p);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(s, x0, x1));
  return datamunge_plot_PlotSettings_set_y_limits(s, y0, y1);
}

/** @brief Label the spatial axes of one FEM panel. */
static datamunge_status fp_labels(datamunge_plot_PlotBuilder* p) {
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}

/** @brief Draw element edges, nodes and boundary markers with the observed angle range. */
static datamunge_status fp_mesh_panel(datamunge_plot_PlotBuilder* p, const datamunge_geometry_Point2D* nodes,
                                      size_t n_nodes, const datamunge_geometry_Triangle* tris, size_t n_tris,
                                      const int* boundary, size_t n_boundary, const double box[4], double* work) {
  static const datamunge_plot_RGB slate = {71, 85, 105, 1.0};
  const double xlo = box[0], xhi = box[1], ylo = box[2], yhi = box[3];
  const double sx = xhi - xlo < 1e-12 ? 1e-12 : xhi - xlo, sy = yhi - ylo < 1e-12 ? 1e-12 : yhi - ylo;
  double *x0 = work, *y0 = x0 + 3 * n_tris, *x1 = y0 + 3 * n_tris, *y1 = x1 + 3 * n_tris;
  double amin = 180, amax = 0;
  char a0[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], a1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t k, m = 0;
  for (k = 0; k < n_tris; ++k) {
    const datamunge_geometry_Triangle t = tris[k];
    const size_t v[3] = {t.a, t.b, t.c};
    int e;
    if (!(fp_area(nodes, t) > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fem_2d: degenerate triangle");
    for (e = 0; e < 3; ++e) {
      const datamunge_geometry_Point2D pp = nodes[v[e]], q = nodes[v[(e + 1) % 3]], r = nodes[v[(e + 2) % 3]];
      const double ax = q.x - pp.x, ay = q.y - pp.y, bx = r.x - pp.x, by = r.y - pp.y;
      double c = (ax * bx + ay * by) / (hypot(ax, ay) * hypot(bx, by)), ang;
      c = c < -1.0 ? -1.0 : c;
      c = 1.0 < c ? 1.0 : c;
      ang = acos(c) * 180 / FP_PI;
      x0[m] = pp.x, y0[m] = pp.y, x1[m] = q.x, y1[m] = q.y, ++m;
      amin = ang < amin ? ang : amin;
      amax = amax < ang ? ang : amax;
    }
  }
  DATAMUNGE_TRY(datamunge_plot_segments(p, x0, m, y0, m, x1, m, y1, m, slate, 0.8));
  {
    double *nx = work, *ny = work + n_nodes;
    for (k = 0; k < n_nodes; ++k) nx[k] = nodes[k].x, ny[k] = nodes[k].y;
    DATAMUNGE_TRY(datamunge_plot_points(p, nx, n_nodes, ny, n_nodes, datamunge_text_of(""), slate, 2.0));
  }
  if (n_boundary) {
    double *bx = work, *by = work + n_boundary;
    for (k = 0; k < n_boundary; ++k) bx[k] = nodes[boundary[k]].x, by[k] = nodes[boundary[k]].y;
    DATAMUNGE_TRY(datamunge_plot_points(p, bx, n_boundary, by, n_boundary, datamunge_text_of("boundary nodes"),
                                        datamunge_plot_class_color(1), 4.0));
  }
  DATAMUNGE_TRY(fp_limits(p, xlo - 0.03 * sx, xhi + 0.03 * sx, ylo - 0.03 * sy,
                          yhi + (n_boundary == 0 ? 0.03 : 0.2) * sy));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Mesh")));
  DATAMUNGE_TRY(fp_labels(p));
  datamunge_plot_format_value(amin, 1, a0, sizeof a0);
  datamunge_plot_format_value(amax, 1, a1, sizeof a1);
  return fp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%zu nodes, %zu triangles; angles %s\xC2\xB0 to %s\xC2\xB0", n_nodes,
                  n_tris, a0, a1);
}

/** @brief Color triangles by their mean nodal value and add a field scale. */
static datamunge_status fp_field_panel(datamunge_plot_PlotBuilder* p, const datamunge_geometry_Point2D* nodes,
                                       const datamunge_geometry_Triangle* tris, size_t n_tris, const double* u,
                                       size_t n_u, datamunge_text value_label, const double box[4],
                                       datamunge_plot_RGB* palette) {
  const double xlo = box[0], xhi = box[1], ylo = box[2], yhi = box[3];
  const double sx = xhi - xlo < 1e-12 ? 1e-12 : xhi - xlo, sy = yhi - ylo < 1e-12 ? 1e-12 : yhi - ylo;
  double ulo, uhi;
  datamunge_plot_ColorScale scale;
  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  char lo_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], hi_text[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  size_t k;
  fp_minmax(u, n_u, &ulo, &uhi);
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(ulo, uhi > ulo ? uhi : ulo + 1, NULL, 0, &scale));
  scale.palette = palette, scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  for (k = 0; k < n_tris; ++k) {
    const datamunge_geometry_Triangle t = tris[k];
    DATAMUNGE_TRY(fp_triangle(p, nodes, t, &scale, (u[t.a] + u[t.b] + u[t.c]) / 3));
  }
  DATAMUNGE_TRY(fp_limits(p, xlo - 0.03 * sx, xhi + 0.03 * sx, ylo - 0.03 * sy, yhi + 0.03 * sy));
  bar.label = value_label;
  DATAMUNGE_TRY(datamunge_plot_add_color_bar(p, &scale, &bar));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, value_label));
  DATAMUNGE_TRY(fp_labels(p));
  fp_compact(ulo, lo_text);
  fp_compact(uhi, hi_text);
  return fp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "%.*s from %s to %s", (int)value_label.size,
                  value_label.data ? value_label.data : "", lo_text, hi_text);
}

/** @brief Compute the error per element and draw it on the logarithmic color scale. */
static datamunge_status fp_error_panel(datamunge_plot_PlotBuilder* p, const datamunge_geometry_Point2D* nodes,
                                       size_t n_nodes, const datamunge_geometry_Triangle* tris, size_t n_tris,
                                       const double* u, size_t n_u, datamunge_fem_ExactSolution exact, void* user,
                                       const double box[4], datamunge_plot_RGB* palette, double* err, double* le) {
  const double xlo = box[0], xhi = box[1], ylo = box[2], yhi = box[3];
  const double sx = xhi - xlo < 1e-12 ? 1e-12 : xhi - xlo, sy = yhi - ylo < 1e-12 ? 1e-12 : yhi - ylo;
  double total = 0, elo, ehi;
  size_t k, worst = 0;
  datamunge_plot_ColorScale scale;
  datamunge_plot_ColorBarOptions bar = datamunge_plot_ColorBarOptions_default();
  char c0[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], c1[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], c2[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE],
      c3[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  DATAMUNGE_TRY(datamunge_fem_element_l2_errors(nodes, n_nodes, tris, n_tris, u, n_u, exact, user, err));
  for (k = 0; k < n_tris; ++k) total += err[k] * err[k];
  for (k = 1; k < n_tris; ++k)
    if (err[worst] < err[k]) worst = k;
  for (k = 0; k < n_tris; ++k) le[k] = log10(err[k] < 1e-16 ? 1e-16 : err[k]);
  fp_minmax(le, n_tris, &elo, &ehi);
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(elo, ehi > elo ? ehi : elo + 1, NULL, 0, &scale));
  scale.palette = palette, scale.n_palette = DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE;
  for (k = 0; k < n_tris; ++k) DATAMUNGE_TRY(fp_triangle(p, nodes, tris[k], &scale, le[k]));
  DATAMUNGE_TRY(fp_limits(p, xlo - 0.03 * sx, xhi + 0.03 * sx, ylo - 0.03 * sy, yhi + 0.03 * sy));
  bar.label = datamunge_text_of("log10 error");
  DATAMUNGE_TRY(datamunge_plot_add_color_bar(p, &scale, &bar));
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, datamunge_text_of("L2 error by element")));
  DATAMUNGE_TRY(fp_labels(p));
  {
    const datamunge_geometry_Triangle wt = tris[worst];
    fp_compact(sqrt(total), c0);
    fp_compact(err[worst], c1);
    fp_compact((nodes[wt.a].x + nodes[wt.b].x + nodes[wt.c].x) / 3, c2);
    fp_compact((nodes[wt.a].y + nodes[wt.b].y + nodes[wt.c].y) / 3, c3);
  }
  return fp_textf(p, DATAMUNGE_PLOT_SUBTITLE, "total %s; largest %s near (%s, %s)", c0, c1, c2, c3);
}

datamunge_fem_PlotLayout2D datamunge_fem_plot_fem_2d_layout(int with_error) {
  return with_error ? (datamunge_fem_PlotLayout2D){3, 1600, 560} : (datamunge_fem_PlotLayout2D){2, 1100, 560};
}

datamunge_status datamunge_fem_plot_fem_2d(datamunge_plot_PlotBuilder* mesh, datamunge_plot_PlotBuilder* field,
                                          datamunge_plot_PlotBuilder* error, const datamunge_geometry_Point2D* nodes,
                                          size_t n_nodes, const datamunge_geometry_Triangle* triangles,
                                          size_t n_triangles, const double* u, size_t n_u, const int* boundary,
                                          size_t n_boundary, datamunge_text value_label,
                                          datamunge_fem_ExactSolution exact, void* user) {
  double box[4] = {INFINITY, -INFINITY, INFINITY, -INFINITY};
  double* work = NULL;
  datamunge_plot_RGB* palette = NULL;
  size_t k, need;
  datamunge_status st;
  DATAMUNGE_TRY(fp_check(n_nodes, triangles, n_triangles, n_u, "plot_fem_2d"));
  for (k = 0; k < n_boundary; ++k)
    if (boundary[k] < 0 || (size_t)boundary[k] >= n_nodes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_fem_2d: boundary node out of range");
  for (k = 0; k < n_nodes; ++k) {
    const datamunge_geometry_Point2D q = nodes[k];
    box[0] = q.x < box[0] ? q.x : box[0], box[1] = box[1] < q.x ? q.x : box[1];
    box[2] = q.y < box[2] ? q.y : box[2], box[3] = box[3] < q.y ? q.y : box[3];
  }
  /* Scratch: 12 per triangle for the edges (also 2 per triangle for the errors), 2 per node, 2 per
   * boundary node. */
  need = 12 * n_triangles;
  if (2 * n_nodes > need) need = 2 * n_nodes;
  if (2 * n_boundary > need) need = 2 * n_boundary;
  if (n_triangles > SIZE_MAX / 12 / sizeof(double) || n_nodes > SIZE_MAX / 2 / sizeof(double) ||
      n_boundary > SIZE_MAX / 2 / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fem_2d: out of memory");
  work = (double*)datamunge_alloc(need * sizeof(double));
  palette = (datamunge_plot_RGB*)datamunge_alloc(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE * sizeof(datamunge_plot_RGB));
  if (!work || !palette) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "plot_fem_2d: out of memory");
    goto done;
  }
  if ((st = datamunge_plot_viridis_colors(DATAMUNGE_PLOT_SEQUENTIAL_PALETTE_SIZE, palette)) != DATAMUNGE_OK) goto done;
  if ((st = fp_mesh_panel(mesh, nodes, n_nodes, triangles, n_triangles, boundary, n_boundary, box, work)) !=
      DATAMUNGE_OK)
    goto done;
  if ((st = fp_field_panel(field, nodes, triangles, n_triangles, u, n_u, value_label, box, palette)) != DATAMUNGE_OK)
    goto done;
  if (exact)
    st = fp_error_panel(error, nodes, n_nodes, triangles, n_triangles, u, n_u, exact, user, box, palette, work,
                        work + n_triangles);
done:
  datamunge_free(work);
  datamunge_free(palette);
  return st;
}
