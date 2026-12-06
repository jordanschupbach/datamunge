/** @file icp_analysis.c
 *  @brief Original ICP fixtures and native displays of the actual alignment state. */
#include <datamunge/geometry/icp_analysis.h>
#include <datamunge/base/alloc.h>

void datamunge_geometry_icp_example_source(datamunge_geometry_Point2D* out) {
  for (int i = 0; i < 5; ++i)
    for (int j = 0; j < 5; ++j)
      *out++ = (datamunge_geometry_Point2D){i * 3. + .3 * sin(i + j), j * 3. + .2 * cos(i * j)};
}

/** @brief Return true for a finite borrowed point cloud, including an empty cloud. */
static bool finite_cloud(const datamunge_geometry_Point2D* points, size_t count) {
  if (count && !points) return false;
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(points[i].x) || !isfinite(points[i].y)) return false;
  return true;
}

datamunge_status datamunge_geometry_icp_transform_points(
    const datamunge_geometry_Point2D* points, size_t count, double angle,
    datamunge_geometry_Point2D translation, datamunge_geometry_Point2D** out) {
  if (!out || !isfinite(angle) || !finite_cloud(&translation, 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP finite pose required");
  if (count > SIZE_MAX / sizeof *points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP transform extent overflow");
  if (!finite_cloud(points, count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP finite points required");
  if (!count) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  datamunge_geometry_Point2D* moved = datamunge_alloc(count * sizeof *moved);
  if (!moved) return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP transform points");
  const double cs = cos(angle), sn = sin(angle);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_geometry_Point2D p = points[i];
    moved[i] = (datamunge_geometry_Point2D){
        cs * p.x - sn * p.y + translation.x, sn * p.x + cs * p.y + translation.y};
    if (!finite_cloud(moved + i, 1)) {
      datamunge_free(moved);
      return datamunge_error(DATAMUNGE_OVERFLOW, "ICP transformed coordinate range");
    }
  }
  *out = moved;
  return DATAMUNGE_OK;
}

/** @brief Add a scatter layer using the existing plot builder's copied XY storage. */
static datamunge_status plot_cloud(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_Point2D* points, size_t count,
    const char* label, datamunge_plot_RGB color, double radius) {
  if (count > SIZE_MAX / (2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP plot extent overflow");
  double* xy = count ? datamunge_alloc(2 * count * sizeof *xy) : NULL;
  if (count && !xy) return datamunge_error(DATAMUNGE_NO_MEMORY, "ICP plot coordinates");
  double* y = count ? xy + count : NULL;
  for (size_t i = 0; i < count; ++i) {
    xy[i] = points[i].x;
    y[i] = points[i].y;
  }
  const datamunge_status status =
      datamunge_plot_points(plot, xy, count, y, count, datamunge_text_of(label), color, radius);
  datamunge_free(xy);
  return status;
}

datamunge_status datamunge_geometry_icp_alignment_plot(
    datamunge_plot_PlotBuilder* plot, const datamunge_geometry_Point2D* source, size_t source_count,
    const datamunge_geometry_Point2D* target, size_t target_count, const datamunge_geometry_IcpRun* run) {
  if (!plot || !run || source_count != run->aligned_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP plot final size");
  if (!finite_cloud(source, source_count) || !finite_cloud(target, target_count) ||
      !finite_cloud(run->aligned, run->aligned_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP plot finite points");
  DATAMUNGE_TRY(plot_cloud(plot, source, source_count, "source", (datamunge_plot_RGB){148, 163, 184, 1}, 4));
  DATAMUNGE_TRY(plot_cloud(plot, target, target_count, "target", (datamunge_plot_RGB){22, 163, 74, 1}, 7));
  DATAMUNGE_TRY(plot_cloud(plot, run->aligned, run->aligned_count, "aligned",
                          (datamunge_plot_RGB){220, 38, 38, 1}, 4));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("y"));
}

/** @brief Check a captured step before creating label or graphics storage. */
static datamunge_status validate_step(const datamunge_geometry_IcpStepView* step, size_t max_points) {
  if (!step) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ICP absent diagram step");
  const size_t count = step->before_count;
  if (!count || count != step->source_count || count != step->after_count ||
      count != step->match_count || !step->target_indices)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP diagram dimensions");
  if (max_points && count > max_points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ICP complete display cap");
  for (size_t i = 0; i < count; ++i)
    if (step->target_indices[i] >= step->target_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP diagram target index");
  if (!isfinite(step->pre_rmse) || !isfinite(step->post_fixed_rmse) ||
      !isfinite(step->post_nearest_rmse) || !isfinite(step->incremental_angle) ||
      !finite_cloud(&step->incremental_translation, 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP diagram finite scalars");
  if (step->pre_rmse < 0 || step->post_fixed_rmse < 0 || step->post_nearest_rmse < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP diagram error domain");
  return DATAMUNGE_OK;
}

/** @brief Add the four validated step nodes and their consecutive edges. */
static datamunge_status draw_step(
    datamunge_plot_Diagram* diagram, const datamunge_geometry_IcpStepView* step, datamunge_text matches) {
  const char* ids[] = {"before", "match", "fit", "after"};
  char before[128], fit[128], after[128];
  datamunge_text_snprintf(before, sizeof before, "Before update\nRMSE %.4g", step->pre_rmse);
  datamunge_text_snprintf(fit, sizeof fit, "Rigid update\nangle %.4g\nshift (%.4g, %.4g)",
      step->incremental_angle, step->incremental_translation.x, step->incremental_translation.y);
  datamunge_text_snprintf(after, sizeof after, "After update\nfixed %.4g\nnearest %.4g",
      step->post_fixed_rmse, step->post_nearest_rmse);
  const datamunge_text labels[] = {datamunge_text_of(before), matches, datamunge_text_of(fit), datamunge_text_of(after)};
  for (size_t i = 0; i < 4; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, datamunge_text_of(ids[i]),
        (datamunge_plot_DiagramPoint){6 * (double)i, 0}, labels[i], NULL));
  for (size_t i = 0; i < 3; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, datamunge_text_of(ids[i]),
        datamunge_text_of(ids[i + 1]), (datamunge_text){0}, NULL));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_icp_step_diagram(
    const datamunge_geometry_IcpStepView* step, size_t max_points, datamunge_plot_Diagram** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ICP diagram missing output");
  DATAMUNGE_TRY(validate_step(step, max_points));
  datamunge_text_buffer matches = {0};
  for (size_t i = 0; i < step->match_count && !matches.failed; ++i)
    datamunge_text_appendf(&matches, "%ssource %zu -> target %zu", i ? "\n" : "", i, step->target_indices[i]);
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status status = matches.failed
      ? datamunge_error(DATAMUNGE_NO_MEMORY, "ICP diagram match labels")
      : datamunge_plot_Diagram_create(64, 1100, &diagram);
  if (status == DATAMUNGE_OK) status = draw_step(diagram, step, datamunge_text_n(matches.data, matches.size));
  datamunge_text_buffer_free(&matches);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}
