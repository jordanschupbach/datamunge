#include <datamunge/algorithms/index_calculus_analysis.h>
#include <datamunge/base/alloc.h>
#include <float.h>

#include "../check.h"

static datamunge_algorithms_IndexCalculusRelationShape relation_at(
    const void* context,
    size_t      index) {
  const datamunge_algorithms_IndexCalculusPreparationTrace* trace    = context;
  const datamunge_algorithms_IndexCalculusRelation          relation = trace->relations[index];
  return (datamunge_algorithms_IndexCalculusRelationShape){
      relation.attempt, relation.exponent, relation.residue, trace->table.factor_base_count};
}

static datamunge_algorithms_IndexCalculusStage stage_at(const void* context, size_t index) {
  const datamunge_algorithms_IndexCalculusPreparationTrace* trace = context;
  return trace->stages[index];
}

int main(void) {
  const double                                  bits[] = {30, 60, 240, 1e300};
  datamunge_algorithms_IndexCalculusModelPoint* points = NULL;
  CHECK_OK(datamunge_algorithms_index_calculus_cost_models(bits, 4, sqrt(2.), &points));
  CHECK(points[0].bits == 30 && fabs(points[0].index_log10 - 4.88) < 0.005);
  CHECK(points[3].generic_log10 > points[2].generic_log10);
  datamunge_free(points);
  points                 = NULL;
  const double invalid[] = {1};
  CHECK_STATUS(
      datamunge_algorithms_index_calculus_cost_models(invalid, 1, 1, &points),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_algorithms_index_calculus_cost_models(bits, 4, DBL_MAX, &points),
      DATAMUNGE_OVERFLOW);
  CHECK(!points);

  datamunge_algorithms_IndexCalculusPreparationTrace trace = {0};
  CHECK_OK(datamunge_algorithms_index_calculus_prepare_trace(
      2, 11, DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_SEED, NULL, &trace));
  const datamunge_algorithms_IndexCalculusHistoryView history = {
      &trace, trace.relation_count, relation_at, trace.stage_count, stage_at};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_index_calculus_preparation_diagram(
          &trace.table, history, 1, 0, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_index_calculus_preparation_diagram(
      &trace.table, history, 0, 0, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "First only:");
  CHECK_CONTAINS(svg, "Actual linear stages");
  CHECK_CONTAINS(svg, "Table not ready");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram                    = NULL;
  trace.relations[0].attempt = 0;
  CHECK_STATUS(
      datamunge_algorithms_index_calculus_preparation_diagram(
          &trace.table, history, 0, 0, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "index diagram relation shape");
  CHECK(!diagram);
  datamunge_algorithms_IndexCalculusPreparationTrace_free(&trace);

  datamunge_algorithms_IndexCalculusOptions options =
      datamunge_algorithms_IndexCalculusOptions_default();
  options.factor_base_bound = 30;
  CHECK_OK(datamunge_algorithms_index_calculus_prepare_trace(3, 65537, 11, &options, &trace));
  const datamunge_algorithms_IndexCalculusHistoryView ready = {
      &trace, trace.relation_count, relation_at, trace.stage_count, stage_at};
  CHECK_OK(datamunge_algorithms_index_calculus_preparation_diagram(
      &trace.table, ready, 10, 16, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Verified CRT logs");
  CHECK_CONTAINS(svg, "mod 65536: rank 10 / 10");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  datamunge_algorithms_IndexCalculusPreparationTrace_free(&trace);
  return check_finish();
}
