/** @file hungarian_analysis.c
 *  @brief Native assignment control matrices, diagnostics, and matching geometry. */
#include <datamunge/algorithms/hungarian_analysis.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <math.h>

typedef datamunge_algorithms_AssignmentCandidate   Candidate;
typedef datamunge_algorithms_AssignmentDiagnostics Diagnostics;
#define GET datamunge_cvec_f64_get
#define SELECT(c, i) datamunge_cvec_sz_get((c).assignment, (i))

datamunge_cmat_f64 datamunge_algorithms_assignment_example_costs(void) {
  static const double values[] = {9, 2, 7, 6, 4, 3, 5, 8, 1};
  return datamunge_cmat_f64_of(values, 3, 3);
}

datamunge_status datamunge_algorithms_assignment_work_costs(
    size_t   n,
    bool     all_tied,
    size_t   max_cells,
    double** out) {
  if (!n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "assignment work positive size");
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) / n || (max_cells && n > max_cells / n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "assignment work complete cell cap");
  double* values = datamunge_alloc(n * n * sizeof *values);
  if (!values)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      values[i * n + j] = all_tied || i == j ? 0 : 1;
  *out = values;
  return DATAMUNGE_OK;
}

/** @brief Preserve the original row validation order, including repeated-column detection. */
static datamunge_status
validate_rows(const datamunge_cvec_f64* costs, size_t n, Candidate c, unsigned char* seen) {
  for (size_t i = 0; i < n; ++i) {
    const datamunge_cvec_f64 row = costs[i];
    if (row.size != n || !isfinite(GET(c.row_potentials, i)) ||
        !isfinite(GET(c.column_potentials, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "assignment diagnostic shape/domain");
    const size_t j = SELECT(c, i);
    if (j >= n || seen[j])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "assignment diagnostic permutation");
    seen[j] = 1;
    for (size_t col = 0; col < n; ++col)
      if (!isfinite(GET(row, col)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "assignment diagnostic finite costs");
  }
  return DATAMUNGE_OK;
}

/** @brief Accumulate actual reduced costs in row order, including the selected primal. */
static Diagnostics measure(const datamunge_cvec_f64* costs, size_t n, Candidate c) {
  long double primal = 0, dual = 0, minimum = INFINITY, residual = 0;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_cvec_f64 row      = costs[i];
    const size_t             selected = SELECT(c, i);
    const long double        u        = GET(c.row_potentials, i);
    primal += (long double)GET(row, selected);
    dual += u + GET(c.column_potentials, i);
    for (size_t j = 0; j < n; ++j) {
      const long double slack = (long double)GET(row, j) - u - GET(c.column_potentials, j);
      if (slack < minimum)
        minimum = slack;
      if (j == selected && fabsl(slack) > residual)
        residual = fabsl(slack);
    }
  }
  return (Diagnostics){
      (double)primal, (double)dual, (double)(primal - dual), (double)minimum, (double)residual};
}

datamunge_status datamunge_algorithms_assignment_diagnostics(
    const datamunge_cvec_f64* costs,
    size_t                    n,
    Candidate                 c,
    Diagnostics*              out) {
  if (!n || c.row_potentials.size != n || c.column_potentials.size != n || c.assignment.size != n ||
      !isfinite(c.cost))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "assignment diagnostic shape/domain");
  unsigned char* seen = datamunge_calloc(n, sizeof *seen);
  if (!seen)
    return DATAMUNGE_NO_MEMORY;
  const datamunge_status status = validate_rows(costs, n, c, seen);
  datamunge_free(seen);
  if (status != DATAMUNGE_OK)
    return status;
  const Diagnostics out_value = measure(costs, n, c);
  if (!isfinite(out_value.primal) || !isfinite(out_value.dual) || !isfinite(out_value.gap) ||
      !isfinite(out_value.minimum_slack) || !isfinite(out_value.maximum_matched_residual))
    return datamunge_error(DATAMUNGE_OVERFLOW, "assignment diagnostic range");
  *out = out_value;
  return DATAMUNGE_OK;
}

enum { ID_SIZE = sizeof(size_t) * CHAR_BIT + 2, LABEL_SIZE = ID_SIZE + 40 };

/** @brief Draw workers alongside their matched tasks, then label the actual assignment edges. */
static datamunge_status
draw(datamunge_plot_Diagram* diagram, const datamunge_cvec_f64* costs, size_t n, Candidate c) {
  for (size_t i = 0; i < n; ++i) {
    const size_t j = SELECT(c, i);
    const double y = -4. * (double)i;
    char         worker[ID_SIZE], task[ID_SIZE], left[LABEL_SIZE], right[LABEL_SIZE];
    if (datamunge_text_snprintf(worker, sizeof worker, "w%zu", i) < 0 ||
        datamunge_text_snprintf(task, sizeof task, "t%zu", j) < 0 ||
        datamunge_text_snprintf(left, sizeof left, "W%zu\nu=%g", i, GET(c.row_potentials, i)) < 0 ||
        datamunge_text_snprintf(right, sizeof right, "T%zu\nv=%g", j, GET(c.column_potentials, j)) <
            0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "assignment diagram label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of(worker),
        (datamunge_plot_DiagramPoint){0, y},
        datamunge_text_of(left),
        NULL));
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        diagram,
        datamunge_text_of(task),
        (datamunge_plot_DiagramPoint){12, y},
        datamunge_text_of(right),
        NULL));
  }
  for (size_t i = 0; i < n; ++i) {
    const size_t j = SELECT(c, i);
    char         worker[ID_SIZE], task[ID_SIZE], label[LABEL_SIZE];
    if (datamunge_text_snprintf(worker, sizeof worker, "w%zu", i) < 0 ||
        datamunge_text_snprintf(task, sizeof task, "t%zu", j) < 0 ||
        datamunge_text_snprintf(label, sizeof label, "cost %g", GET(costs[i], j)) < 0)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "assignment diagram label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_edge(
        diagram,
        datamunge_text_of(worker),
        datamunge_text_of(task),
        datamunge_text_of(label),
        NULL));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_assignment_diagram(
    const datamunge_cvec_f64* costs,
    size_t                    n,
    Candidate                 c,
    size_t                    max_rows,
    datamunge_plot_Diagram**  out) {
  if (max_rows && n > max_rows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "assignment display row cap");
  Diagnostics diagnostics;
  DATAMUNGE_TRY(datamunge_algorithms_assignment_diagnostics(costs, n, c, &diagnostics));
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = draw(diagram, costs, n, c);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
