/** @file inverse_iteration_analysis.c
 *  @brief Native eigenvalue fixtures and graphics of actual inverse iterates. */
#include <datamunge/algorithms/inverse_iteration_analysis.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdarg.h>

typedef datamunge_algorithms_InverseTransitionState State;
typedef datamunge_algorithms_InverseResidualRead    Reader;

void datamunge_algorithms_inverse_iteration_fixture(bool rounded, double out[9]) {
  static const double rounded_q[3][3] = {
      {.6667, -.6667, .3333}, {.6667, .3333, -.6667}, {.3333, .6667, .6667}};
  static const double integer_q[3][3] = {{2, -2, 1}, {2, 1, -2}, {1, 2, 2}};
  static const double d[]             = {2, 5, 9};
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j) {
      double sum = 0;
      for (size_t k = 0; k < 3; ++k) {
        const double qi = rounded ? rounded_q[i][k] : integer_q[i][k] / 3;
        const double qj = rounded ? rounded_q[j][k] : integer_q[j][k] / 3;
        sum += qi * d[k] * qj;
      }
      out[3 * i + j] = sum;
    }
}

/** @brief Format a full numeric box label without truncating finite fixed-point values. */
static datamunge_status node(
    datamunge_plot_Diagram*                diagram,
    const char*                            id,
    double                                 x,
    const datamunge_plot_DiagramNodeStyle* style,
    const char*                            format,
    ...) {
  datamunge_text_buffer text = {0};
  va_list               args;
  va_start(args, format);
  datamunge_text_vappendf(&text, format, args);
  va_end(args);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (!text.failed)
    status = datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of(id),
        (datamunge_plot_DiagramPoint){x, 0},
        datamunge_text_n(text.data, text.size),
        style);
  else
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "inverse iteration diagram label");
  datamunge_text_buffer_free(&text);
  return status;
}

/** @brief Draw the three boxes and two arrows of a validated transition. */
static datamunge_status
draw_transition(datamunge_plot_Diagram* diagram, const State* before, const State* after) {
  const datamunge_text            empty = datamunge_text_n("", 0);
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 6;
  DATAMUNGE_TRY(node(
      diagram,
      "before",
      0,
      &style,
      "Actual x[%zu], dimension %zu\nfirst entries (%.4f, %.4f)",
      before->iteration,
      before->direction.size,
      datamunge_cvec_f64_get(before->direction, 0),
      datamunge_cvec_f64_get(before->direction, 1)));
  DATAMUNGE_TRY(
      node(diagram, "solve", 8, &style, "Solve using saved shifted LU\nnormalize the solution"));
  DATAMUNGE_TRY(node(
      diagram,
      "after",
      16,
      &style,
      "Actual x[%zu]: (%.4f, %.4f)\nRayleigh %.6f; residual %.3g",
      after->iteration,
      datamunge_cvec_f64_get(after->direction, 0),
      datamunge_cvec_f64_get(after->direction, 1),
      after->value,
      after->residual));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
      diagram, datamunge_text_of("before"), datamunge_text_of("solve"), empty, NULL));
  return datamunge_plot_Diagram_edge(
      diagram, datamunge_text_of("solve"), datamunge_text_of("after"), empty, NULL);
}

datamunge_status datamunge_algorithms_inverse_iteration_diagram(
    const State*             before,
    const State*             after,
    size_t                   step,
    datamunge_plot_Diagram** out) {
  if (!step || !before || !after)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "inverse iteration transition");
  if (before->iteration != step - 1 || after->iteration != step || before->direction.size < 2 ||
      before->direction.size != after->direction.size || !isfinite(after->value) ||
      !isfinite(after->residual) || after->residual < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration diagram metadata");
  for (size_t i = 0; i < 2; ++i)
    if (!isfinite(datamunge_cvec_f64_get(before->direction, i)) ||
        !isfinite(datamunge_cvec_f64_get(after->direction, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration diagram entries");
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_transition(diagram, before, after);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Computed plot geometry and reusable abscissae shared by every series. */
typedef struct {
  double*             y;
  double*             x;
  datamunge_plot_RGB* colors;
} PlotData;

/** @brief Validate the complete scalar chronology and store the log-transformed ordinates. */
static datamunge_status collect(
    const size_t* lengths,
    size_t        count,
    double        floor,
    Reader        read,
    const void*   context,
    PlotData      data) {
  size_t at = 0;
  for (size_t i = 0; i < count; ++i)
    for (size_t k = 0; k < lengths[i]; ++k) {
      const datamunge_algorithms_InverseResidualPoint s = read(context, i, k);
      if (s.iteration != k || !isfinite(s.residual) || s.residual < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration plot metadata");
      if ((long double)s.iteration > 9007199254740992.L)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration plot integer range");
      data.y[at++] = log10(s.residual < floor ? floor : s.residual);
    }
  return DATAMUNGE_OK;
}

/** @brief Draw each complete line/points pair, followed by the matching legend. */
static datamunge_status draw_plot(
    datamunge_plot_PlotBuilder* plot,
    const size_t*               lengths,
    size_t                      count,
    const datamunge_text*       labels,
    PlotData                    data) {
  static const datamunge_plot_RGB palette[] = {
      {35, 95, 210, 1}, {220, 65, 40, 1}, {25, 150, 100, 1}, {155, 65, 180, 1}};
  size_t at = 0;
  for (size_t i = 0; i < count; ++i) {
    const size_t             n     = lengths[i];
    const datamunge_plot_RGB color = palette[i % (sizeof palette / sizeof *palette)];
    data.colors[i]                 = color;
    DATAMUNGE_TRY(datamunge_plot_line(plot, data.x, n, data.y + at, n, labels[i], color, 2));
    DATAMUNGE_TRY(datamunge_plot_points(plot, data.x, n, data.y + at, n, labels[i], color, 3));
    at += n;
  }
  DATAMUNGE_TRY(datamunge_plot_legend(plot, labels, count, data.colors, count));
  DATAMUNGE_TRY(datamunge_plot_set_text(
      plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("completed inverse solves")));
  return datamunge_plot_set_text(
      plot,
      DATAMUNGE_PLOT_Y_LABEL,
      datamunge_text_of("log10(max(actual residual, display floor))"));
}

datamunge_status datamunge_algorithms_inverse_iteration_residual_plot(
    const size_t*               lengths,
    size_t                      count,
    const datamunge_text*       labels,
    size_t                      label_count,
    double                      floor,
    size_t                      max_points,
    Reader                      read,
    const void*                 context,
    datamunge_plot_PlotBuilder* plot) {
  if (!count || label_count != count || !isfinite(floor) || floor <= 0 || !read)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration residual plot inputs");
  size_t points = 0, widest = 0;
  for (size_t i = 0; i < count; ++i) {
    if (!lengths[i] || !labels[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "inverse iteration plot empty series");
    if (lengths[i] > SIZE_MAX - points)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration plot point count");
    points += lengths[i];
    if (widest < lengths[i])
      widest = lengths[i];
  }
  if (max_points && points > max_points)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration complete plot cap");
  const size_t max_doubles = (size_t)PTRDIFF_MAX / sizeof(double);
  if (points > max_doubles || widest > max_doubles - points ||
      count > (size_t)PTRDIFF_MAX / sizeof(datamunge_plot_RGB))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "inverse iteration plot point count");
  PlotData data = {
      .y      = datamunge_alloc((points + widest) * sizeof(double)),
      .colors = datamunge_alloc(count * sizeof(datamunge_plot_RGB))};
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (data.y && data.colors) {
    data.x = data.y + points;
    for (size_t i = 0; i < widest; ++i)
      data.x[i] = (double)i;
    status = collect(lengths, count, floor, read, context, data);
    if (status == DATAMUNGE_OK)
      status = draw_plot(plot, lengths, count, labels, data);
  }
  datamunge_free(data.colors);
  datamunge_free(data.y);
  return status;
}
