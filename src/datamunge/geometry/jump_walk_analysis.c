/** @file jump_walk_analysis.c
 *  @brief Checked point-location fixtures and graphics of actual recorded work. */
#include <datamunge/geometry/jump_walk_analysis.h>

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/closest_pair.h>

#include <float.h>
#include <string.h>

datamunge_status datamunge_geometry_jump_walk_demo_points(datamunge_geometry_Point2D** out) {
  return datamunge_geometry_uniform_rectangle_points(
      DATAMUNGE_GEOMETRY_JUMP_WALK_DEMO_POINTS, 7, 0, 100, 0, 100, out);
}

datamunge_status datamunge_geometry_jump_walk_grid(
    size_t side, size_t max_records, datamunge_geometry_LocateMesh* out) {
  if (!out || !side) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator grid needs cells");
  if (side > (UINT32_C(1) << 26) ||
      side + 1 > SIZE_MAX / (side + 1) || side > SIZE_MAX / side / 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator grid shape");
  const size_t width = side + 1, np = width * width, nt = 2 * side * side;
  if (nt > SIZE_MAX - np || (max_records && np + nt > max_records))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator complete grid ceiling");
  datamunge_geometry_LocateMesh mesh = {0};
  if (np > (size_t)PTRDIFF_MAX / sizeof *mesh.points || nt > (size_t)PTRDIFF_MAX / sizeof *mesh.triangles)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator grid capacity");
  mesh.points = datamunge_alloc(np * sizeof *mesh.points);
  mesh.triangles = datamunge_alloc(nt * sizeof *mesh.triangles);
  if (!mesh.points || !mesh.triangles) {
    datamunge_geometry_LocateMesh_free(&mesh);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "locator grid allocation");
  }
  for (size_t y = 0; y < width; ++y)
    for (size_t x = 0; x < width; ++x)
      mesh.points[y * width + x] = (datamunge_geometry_Point2D){(double)x, (double)y};
  size_t index = 0;
  for (size_t y = 0; y < side; ++y)
    for (size_t x = 0; x < side; ++x) {
      const size_t a = y * width + x, b = a + 1, c = a + width, d = c + 1;
      mesh.triangles[index++] = (datamunge_geometry_Triangle){a, b, d};
      mesh.triangles[index++] = (datamunge_geometry_Triangle){a, d, c};
    }
  mesh.point_count = np;
  mesh.triangle_count = nt;
  *out = mesh;
  return DATAMUNGE_OK;
}

void datamunge_geometry_LocateMesh_free(datamunge_geometry_LocateMesh* mesh) {
  if (!mesh) return;
  datamunge_free(mesh->points);
  datamunge_free(mesh->triangles);
  *mesh = (datamunge_geometry_LocateMesh){0};
}

/** @brief Load one coordinate record by bytes to support layout-compatible C++ records. */
static datamunge_geometry_Point2D walk_point(const datamunge_geometry_LocateDisplay* trace, size_t index) {
  datamunge_geometry_Point2D point;
  memcpy(&point, (const unsigned char*)trace->points + index * sizeof point, sizeof point);
  return point;
}

/** @brief Load one triangle record by bytes. */
static datamunge_geometry_Triangle walk_triangle(const datamunge_geometry_LocateDisplay* trace, size_t index) {
  datamunge_geometry_Triangle triangle;
  memcpy(&triangle, (const unsigned char*)trace->triangles + index * sizeof triangle, sizeof triangle);
  return triangle;
}

/** @brief Load one entered face record by bytes. */
static int walk_step_face(const datamunge_geometry_LocateDisplay* trace, size_t index) {
  datamunge_geometry_LocateStep step;
  memcpy(&step, (const unsigned char*)trace->steps + index * sizeof step, sizeof step);
  return step.triangle;
}

/** @brief Return whether a displayed coordinate is finite. */
static bool finite_point(datamunge_geometry_Point2D point) {
  return isfinite(point.x) && isfinite(point.y);
}

/** @brief Draw the actual tested edge, query and resulting boundary or next-face decision. */
static datamunge_status draw_decision(
    datamunge_plot_Diagram* diagram, const datamunge_geometry_LocateTest* test,
    datamunge_geometry_Point2D a, datamunge_geometry_Point2D b, datamunge_geometry_Point2D query) {
  const char* ids[] = {"face", "edge", "test", "next"};
  const double x[] = {0, 6.3, 12.6, 18.9};
  char face[96], edge[160], operand[128], next[64];
  datamunge_text_snprintf(face, sizeof face, "Actual face %d\nstep %zu", test->triangle, test->step);
  datamunge_text_snprintf(edge, sizeof edge, "Edge %zu -> %zu\n(%.4g,%.4g) -> (%.4g,%.4g)",
                          test->u, test->v, a.x, a.y, b.x, b.y);
  datamunge_text_snprintf(operand, sizeof operand, "Query (%.4g,%.4g)\nexact sign %d", query.x, query.y, test->sign);
  if (test->neighbor >= 0)
    datamunge_text_snprintf(next, sizeof next, "Cross to\nface %d", test->neighbor);
  const char* labels[] = {face, edge, operand, test->neighbor < 0 ? "Boundary reached" : next};
  datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
  style.width = 4.5;
  for (size_t i = 0; i < 4; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of(ids[i]),
        (datamunge_plot_DiagramPoint){x[i], 0}, datamunge_text_of(labels[i]), &style));
  for (size_t i = 0; i < 3; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, datamunge_text_of(ids[i]),
        datamunge_text_of(ids[i + 1]), (datamunge_text){0}, NULL));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_jump_walk_diagram(
    const datamunge_geometry_LocateDisplay* trace, datamunge_plot_Diagram** out) {
  datamunge_geometry_LocateTest test = {0};
  if (!trace || !out || !trace->tests || !trace->points ||
      trace->test_count > SIZE_MAX / sizeof test || trace->point_count > SIZE_MAX / sizeof(datamunge_geometry_Point2D))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator diagram actual fields");
  for (size_t i = 0; i < trace->test_count; ++i) {
    memcpy(&test, (const unsigned char*)trace->tests + i * sizeof test, sizeof test);
    if (test.sign < 0) break;
  }
  if (test.sign >= 0 || test.triangle < 0 || (size_t)test.triangle >= trace->triangle_count ||
      test.u >= trace->point_count || test.v >= trace->point_count || test.neighbor < -1 ||
      (test.neighbor >= 0 && (size_t)test.neighbor >= trace->triangle_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator diagram actual fields");
  const datamunge_geometry_Point2D a = walk_point(trace, test.u), b = walk_point(trace, test.v);
  if (!finite_point(a) || !finite_point(b) || !finite_point(trace->query))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator diagram finite fields");
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_decision(diagram, &test, a, b, trace->query);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Finite padded limits with equal spans for both coordinates. */
typedef struct WalkLimits {
  double xmin; /**< Lower horizontal limit. */
  double xmax; /**< Upper horizontal limit. */
  double ymin; /**< Lower vertical limit. */
  double ymax; /**< Upper vertical limit. */
} WalkLimits;

/** @brief Floating-point midpoint using the same rounding and overflow branches as C++ std::midpoint. */
static double walk_midpoint(double a, double b) {
  const double low = DBL_MIN * 2, high = DBL_MAX / 2;
  const double abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= high && abs_b <= high) return (a + b) / 2;
  if (abs_a < low) return a + b / 2;
  if (abs_b < low) return a / 2 + b;
  return a / 2 + b / 2;
}

/** @brief Admit complete display counts, validate indices and compute equal padded spans. */
static datamunge_status validate_plot(
    const datamunge_geometry_LocateDisplay* trace, size_t max_records, WalkLimits* limits) {
  const size_t np = trace->point_count, nt = trace->triangle_count, ns = trace->step_count;
  if (nt > SIZE_MAX - np || ns > SIZE_MAX - np - nt ||
      np > SIZE_MAX / sizeof(datamunge_geometry_Point2D) ||
      nt > SIZE_MAX / sizeof(datamunge_geometry_Triangle) || ns > SIZE_MAX / sizeof(datamunge_geometry_LocateStep))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator display shape");
  if (max_records && np + nt + ns > max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator complete display ceiling");
  if (!np || !nt || !trace->points || !trace->triangles)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator empty display");
  if (!finite_point(trace->query))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display query");
  double xmin = trace->query.x, xmax = xmin, ymin = trace->query.y, ymax = ymin;
  for (size_t i = 0; i < np; ++i) {
    const datamunge_geometry_Point2D p = walk_point(trace, i);
    if (!finite_point(p)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display finite points");
    if (p.x < xmin) xmin = p.x;
    if (p.x > xmax) xmax = p.x;
    if (p.y < ymin) ymin = p.y;
    if (p.y > ymax) ymax = p.y;
  }
  for (size_t i = 0; i < nt; ++i) {
    const datamunge_geometry_Triangle face = walk_triangle(trace, i);
    if (face.a >= np || face.b >= np || face.c >= np)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display face indices");
  }
  if (ns && !trace->steps)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display step");
  for (size_t i = 0; i < ns; ++i) {
    const int face = walk_step_face(trace, i);
    if (face < 0 || (size_t)face >= nt)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display step");
  }
  const double cx = walk_midpoint(xmin, xmax), cy = walk_midpoint(ymin, ymax);
  const long double xspan = (long double)xmax - xmin, yspan = (long double)ymax - ymin;
  const long double span = xspan < yspan ? yspan : xspan;
  const long double half = span > 0 ? span * .62L : 1;
  const double pad = (double)half;
  *limits = (WalkLimits){cx - pad, cx + pad, cy - pad, cy + pad};
  if (!isfinite(half) || half > DBL_MAX ||
      !isfinite(limits->xmin) || !isfinite(limits->xmax) || !isfinite(limits->ymin) || !isfinite(limits->ymax) ||
      limits->xmin >= limits->xmax || limits->ymin >= limits->ymax)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display padded spans");
  if (trace->stop == DATAMUNGE_GEOMETRY_LOCATE_LOCATED &&
      (trace->triangle < 0 || (size_t)trace->triangle >= nt))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator display result");
  return DATAMUNGE_OK;
}

/** @brief Append the selected triangle, when location succeeded. */
static datamunge_status plot_selected_face(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_LocateDisplay* trace) {
  const datamunge_geometry_Triangle face = walk_triangle(trace, (size_t)trace->triangle);
  const datamunge_geometry_Point2D a = walk_point(trace, face.a), b = walk_point(trace, face.b), c = walk_point(trace, face.c);
  const double x[] = {a.x, b.x, c.x}, y[] = {a.y, b.y, c.y};
  return datamunge_plot_polygon(plot, x, 3, y, 3, (datamunge_plot_RGB){191, 219, 254, 1}, true);
}

/** @brief Draw the three directed segments of each face in original order. */
static datamunge_status plot_mesh(datamunge_plot_PlotBuilder* plot, const datamunge_geometry_LocateDisplay* trace) {
  const size_t segments = 3 * trace->triangle_count;
  double* storage = datamunge_alloc(4 * segments * sizeof *storage);
  if (!storage) return datamunge_error(DATAMUNGE_NO_MEMORY, "locator display mesh");
  double* x0 = storage;
  double* y0 = x0 + segments;
  double* x1 = y0 + segments;
  double* y1 = x1 + segments;
  for (size_t i = 0, k = 0; i < trace->triangle_count; ++i) {
    const datamunge_geometry_Triangle t = walk_triangle(trace, i);
    const datamunge_geometry_Point2D points[] = {
        walk_point(trace, t.a), walk_point(trace, t.b), walk_point(trace, t.c)};
    for (size_t j = 0; j < 3; ++j, ++k) {
      const datamunge_geometry_Point2D a = points[j], b = points[(j + 1) % 3];
      x0[k] = a.x;
      y0[k] = a.y;
      x1[k] = b.x;
      y1[k] = b.y;
    }
  }
  const datamunge_status status = datamunge_plot_segments(plot, x0, segments, y0, segments,
      x1, segments, y1, segments, (datamunge_plot_RGB){180, 190, 205, 1}, 1);
  datamunge_free(storage);
  return status;
}

/** @brief Connect and mark the centroids of the actual entered faces. */
static datamunge_status plot_route(datamunge_plot_PlotBuilder* plot, const datamunge_geometry_LocateDisplay* trace) {
  const size_t count = trace->step_count;
  if (!count) return DATAMUNGE_OK;
  double* x = datamunge_alloc(2 * count * sizeof *x);
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "locator display route");
  double* y = x + count;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_geometry_Triangle t = walk_triangle(trace, (size_t)walk_step_face(trace, i));
    const datamunge_geometry_Point2D a = walk_point(trace, t.a), b = walk_point(trace, t.b), c = walk_point(trace, t.c);
    x[i] = a.x / 3 + b.x / 3 + c.x / 3;
    y[i] = a.y / 3 + b.y / 3 + c.y / 3;
  }
  const datamunge_plot_RGB color = {37, 99, 235, 1};
  datamunge_status status = DATAMUNGE_OK;
  if (count > 1)
    status = datamunge_plot_line(plot, x, count, y, count, datamunge_text_of("route"), color, 3);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, x, count, y, count, datamunge_text_of("entries"), color, 4);
  datamunge_free(x);
  return status;
}

datamunge_status datamunge_geometry_jump_walk_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_LocateDisplay* trace, size_t max_records) {
  if (!plot || !trace) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "locator empty display");
  WalkLimits limits = {0};
  DATAMUNGE_TRY(validate_plot(trace, max_records, &limits));
  if (trace->triangle_count > SIZE_MAX / (12 * sizeof(double)) ||
      trace->step_count > SIZE_MAX / (2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "locator display shape");
  if (trace->stop == DATAMUNGE_GEOMETRY_LOCATE_LOCATED) DATAMUNGE_TRY(plot_selected_face(plot, trace));
  DATAMUNGE_TRY(plot_mesh(plot, trace));
  DATAMUNGE_TRY(plot_route(plot, trace));
  DATAMUNGE_TRY(datamunge_plot_points(plot, &trace->query.x, 1, &trace->query.y, 1,
      datamunge_text_of("query"), (datamunge_plot_RGB){220, 38, 38, 1}, 6));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  datamunge_plot_PlotSettings_set_size(settings, 850, 850);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_margins(settings, 95, 35, 60, 70));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, limits.xmin, limits.xmax));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, limits.ymin, limits.ymax));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, datamunge_text_of("Actual entered faces and located query"));
}
