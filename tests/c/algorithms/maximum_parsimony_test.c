/* C tests for datamunge/algorithms/maximum_parsimony.h. */
#include "../check.h"

#include <datamunge/algorithms/maximum_parsimony.h>

int main(void) {
  datamunge_algorithms_ParsimonyTree t;
  CHECK_OK(datamunge_algorithms_parsimony_four_taxon_tree(0, 1, 2, 3, &t));
  CHECK(t.root == 6 && t.node_count == 7 && t.children[12] == 4 && t.children[0] == -1);

  size_t m = 0;
  const int* demo = datamunge_algorithms_parsimony_demo_columns(&m);
  CHECK(m == 5);
  datamunge_algorithms_FitchAnalysis a;
  CHECK_OK(datamunge_algorithms_fitch_analyze(&t, demo, 7, &a));
  CHECK(a.score == 1 && a.masks[4] == 1 && a.masks[5] == 2 && a.masks[6] == 3 && a.work.changes == 1);
  CHECK(a.states[6] == 0 && a.states[5] == 1);
  datamunge_algorithms_FitchAnalysis_free(&a);

  const int* cols[5];
  size_t sizes[5];
  for (int k = 0; k < 5; ++k) cols[k] = demo + 7 * k, sizes[k] = 7;
  int scores[5], total = 0;
  CHECK_OK(datamunge_algorithms_parsimony_site_scores(&t, cols, sizes, 5, scores));
  CHECK(scores[0] == 1 && scores[2] == 1 && scores[3] == 1 && scores[4] == 1);
  CHECK_OK(datamunge_algorithms_parsimony_score(&t, cols, sizes, 5, &total));
  CHECK(total == 5);
  sizes[3] = 6;
  CHECK_STATUS(datamunge_algorithms_parsimony_score(&t, cols, sizes, 5, &total), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fitch column length");

  datamunge_algorithms_FitchTrace tr;
  CHECK_OK(datamunge_algorithms_fitch_trace(&t, demo, 7, 0, &tr));
  CHECK(tr.step_count == 7 && tr.edge_count == 6 && tr.captured_entries == 49 && tr.steps[6].node == 6);
  datamunge_algorithms_FitchTrace_free(&tr);
  CHECK_STATUS(datamunge_algorithms_fitch_trace(&t, demo, 7, 48, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fitch complete capture quota");

  t.children[12] = 5; /* node 5 now has two parents */
  CHECK_STATUS(datamunge_algorithms_fitch_analyze(&t, demo, 7, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fitch full binary children");
  datamunge_algorithms_ParsimonyTree_free(&t);

  CHECK_STATUS(datamunge_algorithms_parsimony_four_taxon_tree(0, 1, 1, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
  int col[7];
  const int leaf[4] = {0, 32, 0, 0};
  CHECK_STATUS(datamunge_algorithms_parsimony_four_taxon_column(leaf, col), DATAMUNGE_INVALID_ARGUMENT);
  const int ok[4] = {3, 2, 1, 0};
  CHECK_OK(datamunge_algorithms_parsimony_four_taxon_column(ok, col));
  CHECK(col[0] == 3 && col[3] == 0 && col[6] == -1);

  datamunge_algorithms_ParsimonyTree empty = {-1, NULL, 0};
  CHECK_OK(datamunge_algorithms_fitch_analyze(&empty, NULL, 0, &a));
  CHECK(a.score == 0 && a.node_count == 0);
  datamunge_algorithms_FitchAnalysis_free(&a);
  return check_finish();
}
