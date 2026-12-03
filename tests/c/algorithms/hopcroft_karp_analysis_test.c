/* C tests for algorithms/hopcroft_karp_analysis.h. */
#include <datamunge/algorithms/hopcroft_karp.h>
#include <datamunge/algorithms/hopcroft_karp_analysis.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  size_t nl = 0, nr = 0, ne = 0;
  const size_t* e = datamunge_algorithms_hopcroft_karp_example_graph(&nl, &nr, &ne);
  CHECK(nl == 5 && nr == 4 && ne == 8 && e[14] == 4 && e[15] == 3);
  e = datamunge_algorithms_hopcroft_karp_cutoff_graph(&nl, &nr, &ne);
  CHECK(nl == 6 && nr == 6 && ne == 15 && e[0] == 0 && e[1] == 4 && e[29] == 5);

  size_t* chain = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_hopcroft_karp_chain_graph(3, 0, &chain, &count));
  CHECK(count == 5);
  const size_t want[10] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 0};
  CHECK(memcmp(chain, want, sizeof want) == 0);
  datamunge_free(chain);
  CHECK_OK(datamunge_algorithms_hopcroft_karp_chain_graph(0, 1, &chain, &count));
  CHECK(chain == NULL && count == 0);
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_chain_graph(SIZE_MAX, 0, &chain, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "matching chain vertex overflow");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_chain_graph(4, 7, &chain, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "matching chain vertex cap");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_chain_graph(SIZE_MAX / 4, 0, &chain, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "matching chain edge count");

  /* Example graph with a perfect left->right matching of size 4: 0-0, 2-1, 3-2, 4-3. */
  e = datamunge_algorithms_hopcroft_karp_example_graph(&nl, &nr, &ne);
  const size_t U = DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED;
  size_t ml[5] = {0, U, 1, 2, 3}, mr[4] = {0, 2, 3, 4};
  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 4, datamunge_text_of("M"), 100,
                                                         2000));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 8 + 4 + 2);
  CHECK(text_is(v.series[0].label, "eligible") && v.series[1].label.size == 0);
  CHECK(text_is(v.series[8].label, "matched") && v.series[8].stroke_width == 4 && v.series[8].y[1] == 0);
  CHECK(text_is(v.series[12].label, "left") && v.series[12].nx == 5 && v.series[12].y[4] == 4);
  CHECK(text_is(v.series[13].label, "right") && v.series[13].x[0] == 1);
  CHECK(text_is(v.title, "M") && v.settings->y_max == 7 && v.settings->x_min == -.3);
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  datamunge_text t = datamunge_text_of("M");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 3, t, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matching plot cardinality");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 4, mr, 4, 4, t, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matching plot dimensions");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, 4, nr, e, ne, ml, 4, mr, 4, 4, t, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matching plot endpoints");
  ml[1] = 0; /* (1, 0) is an edge, but right 0 points back to 0 */
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 4, t, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matching plot left consistency");
  ml[1] = U;
  ml[4] = U;
  mr[3] = 1; /* right 3 claims the unmatched left 1 */
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 4, t, 0, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "matching plot right consistency");
  ml[4] = 3;
  mr[3] = 4;
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 4, t, 8, 0),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "matching plot display cap");
  CHECK_STATUS(datamunge_algorithms_hopcroft_karp_graph_plot(&b, nl, nr, e, ne, ml, 5, mr, 4, 4, t, 0, 7),
               DATAMUNGE_LENGTH_ERROR);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
