/** @file dag_test.c
 *  @brief Native DAG construction, graphical identification, path ordering and ownership. */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/dag.h>

#include "../check.h"

static void check_validation(void) {
  const datamunge_causal_DagEdge duplicate[] = {{1, 0}, {1, 0}};
  const datamunge_causal_DagEdge cycle[] = {{0, 1}, {1, 0}};
  const datamunge_causal_DagEdge invalid[] = {{1, 0}, {1, 0}, {0, 3}};
  datamunge_causal_DAG* result = NULL;
  CHECK_STATUS(datamunge_causal_DAG_create(0, NULL, 0, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: need at least one node");
  CHECK_STATUS(datamunge_causal_DAG_create(2, duplicate, 2, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: duplicate edge");
  CHECK_STATUS(datamunge_causal_DAG_create(2, cycle, 2, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: directed cycle");
  CHECK_STATUS(datamunge_causal_DAG_create(2, invalid, 3, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: invalid edge");
  CHECK_STATUS(datamunge_causal_DAG_create(SIZE_MAX, NULL, 0, &result), DATAMUNGE_LENGTH_ERROR);
  CHECK(result == NULL);
}

static void check_separation(void) {
  const datamunge_causal_DagEdge edges[] = {{2, 3}, {1, 2}, {0, 2}};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(4, edges, 3, &graph));
  if (!graph) return;
  const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(graph, 2);
  CHECK(parents.size == 2 && parents.data[0] == 0 && parents.data[1] == 1);
  const datamunge_cvec_sz order = datamunge_causal_DAG_order(graph);
  CHECK(order.size == 4 && order.data[0] == 0 && order.data[1] == 1 && order.data[2] == 2 && order.data[3] == 3);
  bool separated = false;
  CHECK_OK(datamunge_causal_DAG_d_separated(graph, 0, 1, NULL, 0, &separated));
  CHECK(separated);
  const size_t descendant = 3, collider = 2, repeated[] = {2, 2};
  CHECK_OK(datamunge_causal_DAG_d_separated(graph, 0, 1, &descendant, 1, &separated));
  CHECK(!separated);
  CHECK_OK(datamunge_causal_DAG_d_separated(graph, 0, 1, &collider, 1, &separated));
  CHECK(!separated);
  CHECK_STATUS(datamunge_causal_DAG_d_separated(graph, 0, 1, repeated, 2, &separated), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG: invalid conditioning set");

  datamunge_causal_DagPaths paths = {0};
  CHECK_OK(datamunge_causal_dag_paths(graph, 0, 1, repeated, 2, 1, &paths));
  CHECK(paths.size == 1 && paths.paths[0].size == 3 && paths.paths[0].open);
  datamunge_causal_DagPaths_free(&paths);
  CHECK(paths.size == 0 && paths.paths == NULL);
  CHECK_STATUS(datamunge_causal_dag_paths(graph, 0, 1, (const size_t[]){4}, 1, 0, &paths), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "dag_paths: conditioning node out of range");

  const datamunge_plot_DiagramPoint positions[] = {{0, 0}, {0, 4}, {6, 2}, {12, 2}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(datamunge_causal_DAG_diagram(graph, positions, 3, NULL, 0, &diagram), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG diagram: node count mismatch");
  CHECK_OK(datamunge_causal_DAG_diagram(graph, positions, 4, NULL, 0, &diagram));
  char* svg = NULL;
  size_t svg_size = 0;
  if (diagram) {
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &svg_size));
    CHECK(svg && svg_size > 0 && strstr(svg, ">3</text>"));
  }
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  datamunge_causal_DAG_free(graph);
}

static void check_adjustment(void) {
  const datamunge_causal_DagEdge edges[] = {{3, 2}, {1, 3}, {1, 2}, {0, 2}, {0, 1}};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(4, edges, 5, &graph));
  if (!graph) return;
  size_t* set = NULL;
  size_t count = 0;
  bool found = false;
  CHECK_STATUS(datamunge_causal_DAG_backdoor_adjustment(graph, 1, 2, 1, 1, &set, &count, &found), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DAG: adjustment search budget exhausted");
  CHECK_OK(datamunge_causal_DAG_backdoor_adjustment(graph, 1, 2, 0, 1, &set, &count, &found));
  CHECK(!found && !set && count == 0);
  CHECK_OK(datamunge_causal_DAG_backdoor_adjustment(graph, 1, 2, 1, 2, &set, &count, &found));
  CHECK(found && count == 1 && set && set[0] == 0);
  datamunge_free(set);
  CHECK_OK(datamunge_causal_DAG_backdoor_adjustment(graph, 0, 2, 0, 1, &set, &count, &found));
  CHECK(found && !set && count == 0);
  CHECK_OK(datamunge_causal_DAG_is_backdoor_adjustment(graph, 1, 2, (const size_t[]){0, 3}, 2, &found));
  CHECK(!found);

  datamunge_causal_DagPaths paths = {0};
  CHECK_OK(datamunge_causal_dag_paths(graph, 1, 2, (const size_t[]){0}, 1, 3, &paths));
  CHECK(paths.size == 3);
  if (paths.size == 3) {
    CHECK(paths.paths[0].backdoor && !paths.paths[0].open && paths.paths[0].nodes[1] == 0);
    CHECK(paths.paths[1].causal && paths.paths[1].open && paths.paths[1].size == 2);
    CHECK(paths.paths[2].causal && paths.paths[2].open && paths.paths[2].nodes[1] == 3);
  }
  datamunge_causal_DagPaths_free(&paths);
  CHECK_OK(datamunge_causal_dag_paths(graph, 1, 2, NULL, 0, 0, &paths));
  CHECK(paths.size == 0 && paths.paths == NULL);
  datamunge_causal_DAG_free(graph);
}

static void check_deep_path(void) {
  const size_t n = 20000;
  datamunge_causal_DagEdge* edges = datamunge_alloc((n - 1) * sizeof(*edges));
  CHECK(edges);
  if (!edges) return;
  for (size_t i = 0; i + 1 < n; ++i) edges[i] = (datamunge_causal_DagEdge){i, i + 1};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(n, edges, n - 1, &graph));
  datamunge_free(edges);
  if (!graph) return;
  datamunge_causal_DagPaths result = {0};
  CHECK_OK(datamunge_causal_dag_paths(graph, 0, n - 1, NULL, 0, 1, &result));
  CHECK(result.size == 1 && result.paths[0].causal && result.paths[0].open && result.paths[0].size == n);
  if (result.size == 1 && result.paths[0].size == n)
    CHECK(result.paths[0].nodes[n - 1] == n - 1);
  datamunge_causal_DagPaths_free(&result);
  datamunge_causal_DAG_free(graph);
}

int main(void) {
  check_validation();
  check_separation();
  check_adjustment();
  check_deep_path();
  return check_finish();
}
