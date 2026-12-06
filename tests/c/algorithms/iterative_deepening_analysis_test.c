#include <datamunge/algorithms/iterative_deepening_analysis.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DeepeningTree tree = {0};
  CHECK_STATUS(datamunge_algorithms_deepening_tree(0, 2, 0, &tree), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_deepening_tree(1, SIZE_MAX, 0, &tree), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_algorithms_deepening_tree(2, 2, 6, &tree), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_deepening_tree(2, 2, 7, &tree));
  CHECK(tree.n == 7 && tree.goal == 6 && tree.depth == 2);
  const size_t expected[] = {0, 1, 0, 2, 1, 3, 1, 4, 2, 5, 2, 6};
  CHECK(!memcmp(tree.edges, expected, sizeof expected));

  datamunge_algorithms_DeepeningRun run = {0};
  CHECK_OK(datamunge_algorithms_iterative_deepening_dfs_run(
      tree.n,
      tree.edges,
      tree.n - 1,
      0,
      tree.goal,
      tree.depth,
      (datamunge_algorithms_DeepeningOptions){0},
      &run));
  CHECK(run.pass_count == 3 && run.result.found);
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_algorithms_deepening_pass_diagram(
      run.passes,
      run.pass_count,
      run.result.expanded,
      run.result.found,
      run.result.path_size,
      3,
      &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "goal found");
  CHECK_CONTAINS(svg, "limit 2");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_deepening_pass_diagram(
          run.passes,
          run.pass_count,
          run.result.expanded,
          run.result.found,
          run.result.path_size,
          2,
          &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_algorithms_deepening_pass_diagram(
          run.passes,
          run.pass_count,
          run.result.expanded + 1,
          run.result.found,
          run.result.path_size,
          3,
          &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!diagram);
  datamunge_algorithms_DeepeningRun_free(&run);
  datamunge_algorithms_DeepeningTree_free(&tree);
  CHECK_OK(datamunge_algorithms_deepening_tree(3, 0, 1, &tree));
  CHECK(tree.n == 1 && !tree.edges && !tree.goal);
  datamunge_algorithms_DeepeningTree_free(&tree);
  return check_finish();
}
