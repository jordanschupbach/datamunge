/** @file interpolation_search_analysis.c
 *  @brief Native interpolation search inputs and recorded probe graphics. */
#include <datamunge/algorithms/interpolation_search_analysis.h>
#include <datamunge/base/alloc.h>
#include <inttypes.h>
#include <limits.h>
#include <string.h>

typedef datamunge_algorithms_InterpolationSearchProbe Probe;

void datamunge_algorithms_interpolation_example_values(bool skew, int out[10]) {
  static const int odds[]   = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
  static const int skewed[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 1000};
  memcpy(out, skew ? skewed : odds, sizeof odds);
}

datamunge_status
datamunge_algorithms_interpolation_adversary(size_t n, size_t max_elements, int** out) {
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolation adversary length>=2");
  if (n > INT_MAX || (max_elements && n > max_elements) || n > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation complete adversary count");
  int* values = datamunge_calloc(n, sizeof *values);
  if (!values)
    return DATAMUNGE_NO_MEMORY;
  values[n - 1] = (int)n;
  *out          = values;
  return DATAMUNGE_OK;
}

/** @brief Apply the scalar checks shared by both visualizations. */
static datamunge_status validate(const Probe* p) {
  if (!p)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "interpolation absent diagram probe");
  if (p->lo < 0 || p->hi < p->lo || p->position < p->lo || p->position > p->hi ||
      p->offset != (size_t)(p->position - p->lo) || p->low_value > p->high_value ||
      p->flat != (p->low_value == p->high_value) ||
      (p->flat ? (p->numerator || p->denominator || p->offset)
               : (!p->denominator || p->numerator > p->denominator)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolation diagram bounds");
  return DATAMUNGE_OK;
}

/** @brief Render the actual interval, exact rational metadata, and inspected index. */
static datamunge_status draw_probe(datamunge_plot_Diagram* diagram, const Probe* p) {
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 5.4;
  enum { LABEL = 4 * sizeof(uintmax_t) * CHAR_BIT + 80 };
  char interval[LABEL], offset[LABEL], probe[LABEL];
  if (datamunge_text_snprintf(
          interval,
          sizeof interval,
          "Actual interval [%td, %td]\nvalues [%d, %d]",
          p->lo,
          p->hi,
          p->low_value,
          p->high_value) < 0 ||
      datamunge_text_snprintf(
          offset,
          sizeof offset,
          "Exact floor offset %zu\nnumerator %" PRIu64 "\ndenominator %" PRIu64,
          p->offset,
          p->numerator,
          p->denominator) < 0 ||
      datamunge_text_snprintf(
          probe, sizeof probe, "Actual index %td\nvalue %d", p->position, p->value) < 0)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "interpolation diagram label");
  const datamunge_text from = datamunge_text_of("interval"), via = datamunge_text_of("offset"),
                       to = datamunge_text_of("probe"), empty = datamunge_text_n("", 0);
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram, from, (datamunge_plot_DiagramPoint){0, 0}, datamunge_text_of(interval), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram,
      via,
      (datamunge_plot_DiagramPoint){8, 0},
      datamunge_text_of(p->flat ? "Flat: no division" : offset),
      &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(
      diagram, to, (datamunge_plot_DiagramPoint){16, 0}, datamunge_text_of(probe), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, from, via, empty, NULL));
  return datamunge_plot_Diagram_edge(diagram, via, to, empty, NULL);
}

datamunge_status datamunge_algorithms_interpolation_probe_diagram(
    const Probe*             probe,
    datamunge_plot_Diagram** out) {
  DATAMUNGE_TRY(validate(probe));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw_probe(diagram, probe);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Confirm sortedness of the entire original input. */
static bool sorted(const int* values, size_t n) {
  for (size_t i = 1; i < n; ++i)
    if (values[i] < values[i - 1])
      return false;
  return true;
}

/** @brief Draw the full data followed by the actual secant, candidate, and key. */
static datamunge_status draw_secant(
    datamunge_plot_PlotBuilder* plot,
    const double*               x,
    const double*               y,
    size_t                      n,
    int                         key,
    const Probe*                p) {
  DATAMUNGE_TRY(datamunge_plot_points(
      plot, x, n, y, n, datamunge_text_of("values"), (datamunge_plot_RGB){148, 163, 184, 1}, 6));
  const double sx[] = {(double)p->lo, (double)p->hi}, sy[] = {p->low_value, p->high_value};
  DATAMUNGE_TRY(datamunge_plot_line(
      plot, sx, 2, sy, 2, datamunge_text_of("secant"), (datamunge_plot_RGB){37, 99, 235, 1}, 2));
  const double px = (double)p->position, py = p->value;
  DATAMUNGE_TRY(datamunge_plot_points(
      plot,
      &px,
      1,
      &py,
      1,
      datamunge_text_of("actual probe"),
      (datamunge_plot_RGB){202, 138, 4, 1},
      12));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, key, 0, (datamunge_plot_RGB){100, 116, 139, 1}, 1));
  DATAMUNGE_TRY(
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("input index")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("value"));
}

datamunge_status datamunge_algorithms_interpolation_secant_plot(
    const int*                  values,
    size_t                      n,
    int                         key,
    const Probe*                probe,
    size_t                      max_elements,
    datamunge_plot_PlotBuilder* plot) {
  if (max_elements && n > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation complete display cap");
  DATAMUNGE_TRY(validate(probe));
  const Probe p = *probe;
  if ((size_t)p.hi >= n || !sorted(values, n) || values[p.lo] != p.low_value ||
      values[p.hi] != p.high_value || values[p.position] != p.value || key < p.low_value ||
      key > p.high_value)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interpolation plot source mismatch");
  if (n > (size_t)PTRDIFF_MAX / (2 * sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "interpolation plot capacity");
  double* x = datamunge_alloc(n * 2 * sizeof *x);
  if (!x)
    return DATAMUNGE_NO_MEMORY;
  double* y = x + n;
  for (size_t i = 0; i < n; ++i) {
    x[i] = (double)i;
    y[i] = values[i];
  }
  const datamunge_status status = draw_secant(plot, x, y, n, key, probe);
  datamunge_free(x);
  return status;
}
