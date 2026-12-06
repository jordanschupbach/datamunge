/** @file jarvis_analysis.c
 *  @brief Native Jarvis report fixtures and graphics of the original recorded operands. */
#include <datamunge/geometry/jarvis_analysis.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_geometry_jarvis_demo_points(datamunge_geometry_Point2D* out) {
  datamunge_geometry_graham_demo_points(out);
}

datamunge_status datamunge_geometry_jarvis_control_points(
    size_t count, bool all_on_hull, size_t max_points, datamunge_geometry_Point2D** out) {
  if (!out || count < 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis control needs at least four points");
  if (count > (UINT32_C(1) << 26) || count > SIZE_MAX / sizeof(datamunge_geometry_Point2D) ||
      (max_points && count > max_points))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis complete control count");
  datamunge_geometry_Point2D* points = datamunge_alloc(count * sizeof *points);
  if (!points) return datamunge_error(DATAMUNGE_NO_MEMORY, "Jarvis control points");
  if (all_on_hull) {
    for (size_t i = 0; i < count; ++i) {
      const double x = (double)i;
      points[i] = (datamunge_geometry_Point2D){x, x * x};
    }
  } else {
    const datamunge_geometry_Point2D box[] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    memcpy(points, box, sizeof box);
    for (size_t i = 0; i < count - 4; ++i)
      points[i + 4] = (datamunge_geometry_Point2D){(double)(i + 1) / (double)(count - 3), .5};
  }
  *out = points;
  return DATAMUNGE_OK;
}

/** @brief Draw the validated candidate operands and their recorded conclusion. */
static datamunge_status draw_test(
    datamunge_plot_Diagram* diagram, const datamunge_geometry_JarvisEvent* event,
    const datamunge_geometry_Point2D points[3], const size_t indices[3]) {
  const char* ids[] = {"origin", "before", "examined", "outcome"};
  const char* labels[] = {"Origin", "Incumbent", "Examine"};
  datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
  style.width = 4.8;
  char label[128];
  for (size_t i = 0; i < 3; ++i) {
    datamunge_text_snprintf(label, sizeof label, "%s #%zu\n(%.6g, %.6g)",
                            labels[i], indices[i], points[i].x, points[i].y);
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of(ids[i]),
        (datamunge_plot_DiagramPoint){6.5 * (double)i, 0}, datamunge_text_of(label), &style));
  }
  datamunge_text_snprintf(label, sizeof label, "Exact turn %d\nnext incumbent #%zu", event->turn, event->after);
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of(ids[3]),
      (datamunge_plot_DiagramPoint){19.5, 0}, datamunge_text_of(label), &style));
  for (size_t i = 0; i < 3; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, datamunge_text_of(ids[i]),
        datamunge_text_of(ids[i + 1]), (datamunge_text){0}, NULL));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_jarvis_candidate_diagram(
    const void* sorted, size_t count, const datamunge_geometry_JarvisEvent* event,
    datamunge_plot_Diagram** out) {
  if (!event) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Jarvis diagram event");
  if (!out || !sorted || count > SIZE_MAX / sizeof(datamunge_geometry_HullIndexedPoint) ||
      event->action != DATAMUNGE_GEOMETRY_JARVIS_TEST || event->origin >= count ||
      event->before >= count || event->examined >= count || event->after >= count ||
      event->turn < -1 || event->turn > 1 || event->after !=
          ((event->turn < 0 || (event->turn == 0 && event->farther)) ? event->examined : event->before))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis diagram actual fields");
  const size_t indices[] = {event->origin, event->before, event->examined};
  datamunge_geometry_Point2D points[3];
  for (size_t i = 0; i < 3; ++i) {
    memcpy(&points[i], (const unsigned char*)sorted + indices[i] * sizeof(datamunge_geometry_HullIndexedPoint),
           sizeof points[i]);
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis diagram finite coordinates");
  }
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_test(diagram, event, points, indices);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

datamunge_status datamunge_geometry_jarvis_hull_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_Point2D* points, size_t count,
    const datamunge_geometry_Point2D* hull, const size_t* indices, size_t hull_count,
    size_t index_count, size_t max_points) {
  if (max_points && count > max_points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis complete display cap");
  if (!plot || !points || !hull || !indices || !count || !hull_count ||
      hull_count > count || index_count != hull_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis plot complete shape");
  const size_t capacity = (SIZE_MAX / sizeof(double) - 1) / 2;
  if (count > capacity || hull_count > capacity - count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Jarvis plot extent overflow");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis plot finite input");
  for (size_t i = 0; i < hull_count; ++i)
    if (indices[i] >= count || !datamunge_geometry_Point2D_equal(hull[i], points[indices[i]]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Jarvis plot source binding");
  DATAMUNGE_TRY(datamunge_geometry_graham_hull_plot(plot, points, count, hull, hull_count));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE,
      datamunge_text_of("Jarvis march: actual strict hull on equal coordinate scales"));
}
