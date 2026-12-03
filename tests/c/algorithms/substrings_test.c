/** @file substrings_test.c
 *  @brief C tests for algorithms/substrings.h. */
#include "../check.h"

#include <datamunge/algorithms/substrings.h>
#include <datamunge/base/status.h>
#include <string.h>

int main(void) {
  const char* text = "banana";
  datamunge_algorithms_SuffixTreeWork w;
  CHECK_OK(datamunge_algorithms_build_suffix_tree_work(text, 6, &w));
  CHECK(w.phases == 7 && w.nodes_after_phase[6] == w.nnodes);
  /* banana$ has 7 leaves and 3 internal nodes plus the root. */
  size_t leaves = 0;
  for (size_t i = 0; i < w.nnodes; ++i) leaves += w.nodes[i].nchildren == 0;
  CHECK(leaves == 7 && w.nnodes == 11);
  for (size_t i = 0; i < w.nnodes; ++i)
    for (size_t c = 1; c < w.nodes[i].nchildren; ++c)
      CHECK(w.child_keys[w.nodes[i].first_child + c - 1] < w.child_keys[w.nodes[i].first_child + c]);
  datamunge_algorithms_SuffixTree t = {text, 6, w.nodes, w.nnodes, w.child_keys, w.child_nodes};
  CHECK(datamunge_algorithms_suffix_tree_contains(&t, "nan", 3));
  CHECK(datamunge_algorithms_suffix_tree_contains(&t, "", 0));
  CHECK(!datamunge_algorithms_suffix_tree_contains(&t, "nab", 3));
  CHECK(!datamunge_algorithms_suffix_tree_contains(&t, "bananas", 7));
  CHECK(datamunge_algorithms_distinct_substring_count(&t) == 15); /* distinct nonempty substrings of banana */
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_suffix_tree_plot(&b, &t));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 21); /* ten edges, ten labels, the nodes */
    CHECK_STR(v.title.data, "Actual suffix tree; $ is virtual terminal");
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_algorithms_SuffixTreeWork_free(&w);
  CHECK(w.nodes == NULL);

  CHECK_OK(datamunge_algorithms_build_suffix_tree_work("", 0, &w));
  CHECK(w.nnodes == 2 && w.phases == 1);
  datamunge_algorithms_SuffixTreeWork_free(&w);
  CHECK_STATUS(datamunge_algorithms_build_suffix_tree_work(text, 1000001, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "suffix tree: text limit");
  return check_finish();
}
