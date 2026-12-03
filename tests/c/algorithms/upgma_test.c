/* C tests for algorithms/upgma.h. */
#include <datamunge/algorithms/upgma.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* Classic 4-leaf example: d(0,1)=2 merges first at height 1, then {0,1} to 2 at
     (4+6)/2=5 -> height 2.5, then root with 3 at (2*8+10)/3... */
  const double r0[4] = {0, 2, 4, 8}, r1[4] = {2, 0, 6, 8}, r2[4] = {4, 6, 0, 10}, r3[4] = {8, 8, 10, 0};
  const double* rows[4] = {r0, r1, r2, r3};
  const size_t sizes[4] = {4, 4, 4, 4};
  datamunge_algorithms_UPGMAResult res;
  CHECK_OK(datamunge_algorithms_upgma(rows, sizes, 4, &res));
  CHECK(res.merge_count == 3);
  CHECK(res.merges[0].left == 0 && res.merges[0].right == 1 && res.merges[0].height == 1 && res.merges[0].id == 4);
  CHECK(res.merges[1].left == 2 && res.merges[1].right == 4 && res.merges[1].height == 2.5);
  CHECK(res.merges[1].left_size == 1 && res.merges[1].right_size == 2 && res.merges[1].id == 5);
  /* d(3, {2,{0,1}}) = (1*10 + 2*8)/3. */
  const double root = (double)((1.0L * 10 + 2.0L * 8) / 3) / 2;
  CHECK(res.merges[2].left == 3 && res.merges[2].right == 5 && res.merges[2].height == root);
  CHECK(res.pair_checks == 6 + 3 + 1);
  CHECK(res.distance_updates == 2 + 1);

  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_upgma_plot(&b, res.merges, res.merge_count, 4, NULL, 0));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 3 + 4);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_LINE && v.series[0].nx == 4);
  CHECK(v.series[2].y[1] == root);
  /* Preorder 6,3,5,2,4,0,1; leaves numbered in reverse: 1 -> 0, 0 -> 1, 2 -> 2, 3 -> 3. */
  CHECK(text_is(v.series[3].label, "0") && v.series[3].x[0] == 1);
  CHECK(text_is(v.series[4].label, "1") && v.series[4].x[0] == 0);
  CHECK(text_is(v.series[6].label, "3") && v.series[6].x[0] == 3);
  CHECK(text_is(v.title, "Actual UPGMA dendrogram"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  const datamunge_text labels[4] = {{"a", 1}, {"b", 1}, {"c", 1}, {"d", 1}};
  CHECK_OK(datamunge_algorithms_upgma_plot(&b, res.merges, res.merge_count, 4, labels, 4));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.series[4].label, "b"));
  CHECK_STATUS(datamunge_algorithms_upgma_plot(&b, res.merges, 2, 4, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UPGMA plot shape");
  CHECK_STATUS(datamunge_algorithms_upgma_plot(&b, res.merges, 3, 4, labels, 3), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_UPGMAMerge cyc[3];
  memcpy(cyc, res.merges, sizeof cyc);
  cyc[0].left = 6; /* 6 -> 5 -> 4 -> 6 */
  CHECK_STATUS(datamunge_algorithms_upgma_plot(&b, cyc, 3, 4, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  cyc[0].left = 9; /* outside the 7 nodes */
  CHECK_STATUS(datamunge_algorithms_upgma_plot(&b, cyc, 3, 4, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  cyc[0].left = 0;
  cyc[0].id = 6; /* node 4 has no children */
  CHECK_STATUS(datamunge_algorithms_upgma_plot(&b, cyc, 3, 4, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rp);
  datamunge_algorithms_UPGMAResult_free(&res);
  CHECK(res.merges == NULL && res.merge_count == 0);

  /* Errors. */
  const size_t bad_sizes[4] = {4, 3, 4, 4};
  CHECK_STATUS(datamunge_algorithms_upgma(rows, bad_sizes, 4, &res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UPGMA square matrix");
  const double a0[2] = {0, 1}, a1[2] = {2, 0};
  const double* asym[2] = {a0, a1};
  const size_t two[2] = {2, 2};
  CHECK_STATUS(datamunge_algorithms_upgma(asym, two, 2, &res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UPGMA symmetry");
  const double n0[2] = {0, -1}, n1[2] = {-1, 0};
  const double* neg[2] = {n0, n1};
  CHECK_STATUS(datamunge_algorithms_upgma(neg, two, 2, &res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UPGMA distances");
  CHECK_STATUS(datamunge_algorithms_upgma(rows, sizes, 501, &res), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "UPGMA vertex cap");
  const double z0[1] = {0};
  const double* one[1] = {z0};
  const size_t one_size[1] = {1};
  CHECK_OK(datamunge_algorithms_upgma(one, one_size, 1, &res));
  CHECK(res.merge_count == 0 && res.pair_checks == 0);
  CHECK_OK(datamunge_algorithms_upgma(NULL, NULL, 0, &res));

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_upgma_plot(&b, NULL, 0, 0, NULL, 0));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 0 && text_is(v.title, "datamunge plot"));
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
