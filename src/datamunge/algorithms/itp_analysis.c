/** @file itp_analysis.c
 *  @brief Actual interpolation, truncation, and projection snapshots and callback-axis plots. */
#include <datamunge/algorithms/itp_analysis.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>

typedef datamunge_algorithms_ItpStep           Step;
typedef datamunge_algorithms_ItpComparisonRead Reader;

/** @brief Check only the actual displayed fields and bracket membership. */
static datamunge_status validate_trial(const Step* s) {
  if (!s)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ITP diagram step");
  if (!s->projected || !isfinite(s->lower) || !isfinite(s->upper) || !(s->lower < s->upper) ||
      !(s->lower < s->x && s->x < s->upper) || !isfinite(s->midpoint) ||
      !isfinite(s->interpolated) || !isfinite(s->truncated) || !isfinite(s->delta) ||
      !isfinite(s->projection_radius) || !isfinite(s->f_x) || s->interpolated < s->lower ||
      s->interpolated > s->upper || s->truncated < s->lower || s->truncated > s->upper ||
      s->delta < 0 || s->projection_radius < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ITP diagram actual fields");
  return DATAMUNGE_OK;
}

/** @brief Render the three actual stages in order. */
static datamunge_status draw_trial(datamunge_plot_Diagram* diagram, const Step* s) {
  char interpolate[160], truncate[160], project[160];
  if (datamunge_text_snprintf(
          interpolate,
          sizeof interpolate,
          "Interpolate: %.6Lg\nactual bracket [%.6g, %.6g]",
          s->interpolated,
          s->lower,
          s->upper) < 0 ||
      datamunge_text_snprintf(
          truncate,
          sizeof truncate,
          "Truncate: %.6Lg\ndelta %.6Lg; centre %.6Lg",
          s->truncated,
          s->delta,
          s->midpoint) < 0 ||
      datamunge_text_snprintf(
          project,
          sizeof project,
          "Evaluate: %.6g\nprojection radius %.6Lg; f(x) %.6g",
          s->x,
          s->projection_radius,
          s->f_x) < 0)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "ITP diagram label");
  const datamunge_text a = datamunge_text_of("interpolate"), b = datamunge_text_of("truncate"),
                       c = datamunge_text_of("project"), empty = datamunge_text_n("", 0);
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 6;
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram, a, (datamunge_plot_DiagramPoint){0, 0}, datamunge_text_of(interpolate), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram, b, (datamunge_plot_DiagramPoint){8, 0}, datamunge_text_of(truncate), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram, c, (datamunge_plot_DiagramPoint){16, 0}, datamunge_text_of(project), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, a, b, empty, NULL));
  return datamunge_plot_Diagram_edge(diagram, b, c, empty, NULL);
}

datamunge_status datamunge_algorithms_itp_stage_diagram(
    const Step*              step,
    datamunge_plot_Diagram** out) {
  DATAMUNGE_TRY(validate_trial(step));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_trial(diagram, step);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Transform the requested history in the original widened accumulation domain. */
static datamunge_status points(
    size_t      count,
    bool        bisection,
    bool        residual,
    double      floor,
    Reader      read,
    const void* context,
    double*     out) {
  for (size_t i = 0; i < count; ++i) {
    const datamunge_algorithms_ItpComparisonPoint s = read(context, bisection, i);
    if (!(s.lower < s.upper) || !isfinite(s.value))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT,
          "%s",
          bisection ? "bisection comparison displayed fields" : "ITP comparison displayed fields");
    const long double value =
        residual ? fabsl((long double)s.value) : ((long double)s.upper - s.lower) / 2;
    const long double y = log10l(value < floor ? (long double)floor : value);
    if (!isfinite(y))
      return datamunge_error(DATAMUNGE_OVERFLOW, "ITP comparison display range");
    out[i] = (double)y;
  }
  return DATAMUNGE_OK;
}

/** @brief Draw both lines, markers, and their complete matched-callback labels. */
static datamunge_status draw_comparison(
    datamunge_plot_PlotBuilder* plot,
    const double*               x,
    const double*               itp,
    size_t                      n,
    const double*               bi,
    size_t                      m,
    bool                        residual) {
  const datamunge_plot_RGB palette[] = {{20, 145, 95, 1}, {210, 55, 45, 1}};
  const datamunge_text     il = datamunge_text_of("ITP"), bl = datamunge_text_of("bisection");
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, n, itp, n, il, palette[0], 2));
  DATAMUNGE_TRY(datamunge_plot_points(plot, x, n, itp, n, il, palette[0], 3));
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, m, bi, m, bl, palette[1], 2));
  DATAMUNGE_TRY(datamunge_plot_points(plot, x, m, bi, m, bl, palette[1], 3));
  const datamunge_text labels[] = {
      datamunge_text_of("ITP candidates"), datamunge_text_of("bisection midpoints")};
  DATAMUNGE_TRY(datamunge_plot_legend(plot, labels, 2, palette, 2));
  DATAMUNGE_TRY(datamunge_plot_set_text(
      plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("actual callback evaluations")));
  return datamunge_plot_set_text(
      plot,
      DATAMUNGE_PLOT_Y_LABEL,
      datamunge_text_of(
          residual ? "log10(max(actual residual, floor))"
                   : "log10(max(pre-evaluation half-width, floor))"));
}

datamunge_status datamunge_algorithms_itp_bisection_plot(
    size_t                      n,
    size_t                      itp_evaluations,
    size_t                      m,
    size_t                      bisection_evaluations,
    bool                        residual,
    double                      floor,
    size_t                      max_points,
    Reader                      read,
    const void*                 context,
    datamunge_plot_PlotBuilder* plot) {
  if (!n || !m || !isfinite(floor) || floor <= 0 || !read)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ITP comparison nonempty histories/floor");
  if (n > SIZE_MAX - m || n > SIZE_MAX - 2 || m > SIZE_MAX - 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP comparison complete size");
  if (max_points && n + m > max_points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP comparison complete point cap");
  if (itp_evaluations != n + 2 || bisection_evaluations != m + 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ITP comparison endpoint-call contract");
  const size_t widest = n > m ? n : m, limit = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n + m > limit || widest > limit - (n + m))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ITP comparison complete size");
  double* x = datamunge_alloc((widest + n + m) * sizeof *x);
  if (!x)
    return DATAMUNGE_NO_MEMORY;
  double*          itp    = x + widest;
  double*          bi     = itp + n;
  datamunge_status status = points(n, false, residual, floor, read, context, itp);
  if (status == DATAMUNGE_OK)
    status = points(m, true, residual, floor, read, context, bi);
  if (status == DATAMUNGE_OK) {
    for (size_t k = 0; k < widest; ++k)
      x[k] = (double)(k + 3);
    status = draw_comparison(plot, x, itp, n, bi, m, residual);
  }
  datamunge_free(x);
  return status;
}
