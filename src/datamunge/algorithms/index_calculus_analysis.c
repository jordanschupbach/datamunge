/** @file index_calculus_analysis.c
 *  @brief Checked native cost formulas and diagram of actual preparation records. */
#include <datamunge/algorithms/index_calculus_analysis.h>
#include <datamunge/base/alloc.h>
#include <inttypes.h>
#include <math.h>

typedef datamunge_algorithms_IndexCalculusModelPoint  ModelPoint;
typedef datamunge_algorithms_IndexCalculusTable       Table;
typedef datamunge_algorithms_IndexCalculusHistoryView History;

datamunge_status datamunge_algorithms_index_calculus_cost_models(
    const double* bits,
    size_t        count,
    double        c,
    ModelPoint**  out) {
  if (!isfinite(c) || c <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index model positive finite constant");
  if (count && !bits)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index model missing bits");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(bits[i]) || bits[i] < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index model finite bits >=2");
  if (count > (size_t)PTRDIFF_MAX / sizeof(ModelPoint))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index model count");
  ModelPoint* points = count ? datamunge_alloc(count * sizeof *points) : NULL;
  if (count && !points)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i) {
    const double ln      = bits[i] * log(2.);
    const double index   = c * sqrt(ln) * sqrt(log(ln)) / log(10.);
    const double generic = bits[i] * (log(2.) / (2 * log(10.)));
    if (!isfinite(index) || !isfinite(generic)) {
      datamunge_free(points);
      return datamunge_error(DATAMUNGE_OVERFLOW, "index model range");
    }
    points[i] = (ModelPoint){bits[i], index, generic};
  }
  *out = points;
  return DATAMUNGE_OK;
}

/** @brief Validate all accepted relation shapes before formatting the optional first example. */
static datamunge_status
relations(const Table* table, History history, datamunge_text_buffer* text) {
  if (history.relation_count != table->work.accepted_relations ||
      (history.relation_count && !history.relation_at))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index diagram relation count");
  size_t                                          previous = 0;
  datamunge_algorithms_IndexCalculusRelationShape first    = {0};
  for (size_t i = 0; i < history.relation_count; ++i) {
    const datamunge_algorithms_IndexCalculusRelationShape r =
        history.relation_at(history.context, i);
    if (r.power_count != table->factor_base_count || r.attempt <= previous ||
        r.attempt > table->work.relation_attempts || !r.exponent || r.exponent >= table->p - 1 ||
        !r.residue || r.residue >= table->p)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index diagram relation shape");
    if (!i)
      first = r;
    previous = r.attempt;
  }
  datamunge_text_appendf(
      text, "Accepted %zu / %zu trials", history.relation_count, table->work.relation_attempts);
  if (history.relation_count)
    datamunge_text_appendf(
        text,
        "\nFirst only:\n%" PRIu64 "^%" PRIu64 " mod %" PRIu64 " = %" PRIu64,
        table->g,
        first.exponent,
        table->p,
        first.residue);
  return DATAMUNGE_OK;
}

/** @brief Gather actual producing ranks and ready-table logarithms for display. */
static datamunge_status stages_and_logs(
    const Table*           table,
    History                history,
    datamunge_text_buffer* stages,
    datamunge_text_buffer* logs) {
  if (history.stage_count && !history.stage_at)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index diagram stage shape");
  const size_t k = table->factor_base_count;
  datamunge_text_append(stages, datamunge_text_of("Actual linear stages"));
  for (size_t i = 0; i < history.stage_count; ++i) {
    const datamunge_algorithms_IndexCalculusStage s = history.stage_at(history.context, i);
    if (s.prime < 2 || s.modulus < s.prime || s.rank > k ||
        (s.solution_count && s.solution_count != k))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index diagram stage shape");
    datamunge_text_appendf(stages, "\nmod %" PRIu64 ": rank %zu / %zu", s.modulus, s.rank, k);
  }
  if (table->status == DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY) {
    datamunge_text_append(logs, datamunge_text_of("Verified CRT logs"));
    for (size_t i = 0; i < k; ++i)
      datamunge_text_appendf(
          logs, "\nlog(%" PRIu64 ") = %" PRIu64, table->factor_base[i], table->logarithms[i]);
  } else
    datamunge_text_append(logs, datamunge_text_of("Table not ready"));
  return DATAMUNGE_OK;
}

/** @brief Lay out the relation, stage, and resulting-log nodes in preparation order. */
static datamunge_status draw(
    datamunge_plot_Diagram*     diagram,
    const datamunge_text_buffer labels[3]) {
  const datamunge_text ids[] = {
      datamunge_text_of("relations"), datamunge_text_of("stages"), datamunge_text_of("logs")};
  datamunge_plot_DiagramNodeStyle style = DATAMUNGE_PLOT_DIAGRAM_NODE_STYLE_INIT;
  style.width                           = 4.6;
  for (size_t i = 0; i < 3; ++i) {
    if (labels[i].failed)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "index diagram label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(
        diagram,
        ids[i],
        (datamunge_plot_DiagramPoint){7. * i, 0},
        datamunge_text_n(labels[i].data, labels[i].size),
        &style));
  }
  const datamunge_text empty = datamunge_text_n("", 0);
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, ids[0], ids[1], empty, NULL));
  return datamunge_plot_Diagram_edge(diagram, ids[1], ids[2], empty, NULL);
}

datamunge_status datamunge_algorithms_index_calculus_preparation_diagram(
    const Table*             table,
    History                  history,
    size_t                   max_variables,
    size_t                   max_stages,
    datamunge_plot_Diagram** out) {
  if (!table)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "index calculus malformed table group");
  if ((max_variables && table->factor_base_count > max_variables) ||
      (max_stages && history.stage_count > max_stages))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "index complete diagram cap");
  datamunge_algorithms_IndexCalculusQuery check = {0};
  DATAMUNGE_TRY(datamunge_algorithms_index_calculus_query(table, 1, 0, &check));
  datamunge_algorithms_IndexCalculusQuery_free(&check);

  datamunge_text_buffer   labels[3] = {0};
  datamunge_plot_Diagram* diagram   = NULL;
  datamunge_status        status    = relations(table, history, &labels[0]);
  if (status == DATAMUNGE_OK)
    status = stages_and_logs(table, history, &labels[1], &labels[2]);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_Diagram_create(64, 1100, &diagram);
  if (status == DATAMUNGE_OK)
    status = draw(diagram, labels);
  for (size_t i = 0; i < 3; ++i)
    datamunge_text_buffer_free(&labels[i]);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}
