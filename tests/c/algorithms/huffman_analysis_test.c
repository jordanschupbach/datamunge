#include <datamunge/algorithms/huffman_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_text fixture = datamunge_algorithms_huffman_example_text();
  CHECK(fixture.size == 89 && fixture.data[44] == ' ' && fixture.data[88] == '.');
  const uint64_t                      uniform[] = {1, 1, 0};
  const int                           lengths[] = {1, 1, 0};
  datamunge_algorithms_HuffmanSummary summary;
  CHECK_OK(datamunge_algorithms_huffman_summary(uniform, 3, lengths, 3, &summary));
  CHECK(
      summary.active_symbols == 2 && summary.entropy_bits == 1 && summary.mean_bits == 1 &&
      summary.kraft_sum == 1);
  CHECK_STATUS(
      datamunge_algorithms_huffman_summary(uniform, 3, lengths, 2, &summary),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_algorithms_huffman_summary(NULL, 0, NULL, 0, &summary));
  CHECK(summary.active_symbols == 0 && summary.entropy_bits == 0);

  const uint64_t                          counts[] = {UINT64_MAX, 2, 5};
  datamunge_algorithms_HuffmanCountsTrace trace    = {0};
  CHECK_OK(datamunge_algorithms_huffman_counts_trace(
      counts, 3, (datamunge_algorithms_HuffmanOptions){0}, &trace));
  CHECK(trace.merge_count == 2 && trace.run.node_count == 5);
  char                                     weights[2][80];
  datamunge_algorithms_HuffmanDiagramMerge merges[2];
  for (size_t i = 0; i < 2; ++i) {
    const datamunge_algorithms_HuffmanMerge m = trace.merges[i];
    const size_t length = datamunge_algorithms_huffman_weight_text(&m.parent_weight, weights[i]);
    merges[i]           = (datamunge_algorithms_HuffmanDiagramMerge){
        m.left, m.right, m.parent, datamunge_text_n(weights[i], length)};
  }
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_huffman_tree_diagram(
          counts,
          3,
          trace.run.lengths,
          3,
          trace.run.nodes,
          trace.run.node_count,
          trace.run.root,
          3,
          merges,
          2,
          2,
          &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!diagram);
  CHECK_OK(datamunge_algorithms_huffman_tree_diagram(
      counts,
      3,
      trace.run.lengths,
      3,
      trace.run.nodes,
      trace.run.node_count,
      trace.run.root,
      3,
      merges,
      2,
      3,
      &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "184467440...");
  CHECK_CONTAINS(svg, "symbol 0");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram               = NULL;
  const char borrowed[] = {'1', '2', '3'};
  merges[0].weight      = datamunge_text_n(borrowed, sizeof borrowed);
  CHECK_OK(datamunge_algorithms_huffman_tree_diagram(
      counts,
      3,
      trace.run.lengths,
      3,
      trace.run.nodes,
      trace.run.node_count,
      trace.run.root,
      3,
      merges,
      2,
      3,
      &diagram));
  datamunge_plot_Diagram_free(diagram);
  diagram          = NULL;
  merges[1].weight = datamunge_text_n("x", 1);
  CHECK_STATUS(
      datamunge_algorithms_huffman_tree_diagram(
          counts,
          3,
          trace.run.lengths,
          3,
          trace.run.nodes,
          trace.run.node_count,
          trace.run.root,
          3,
          merges,
          2,
          3,
          &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Huffman diagram merge metadata");
  CHECK(!diagram);
  datamunge_algorithms_HuffmanCountsTrace_free(&trace);
  return check_finish();
}
