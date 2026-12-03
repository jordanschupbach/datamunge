/* C tests for datamunge/algorithms/bron_kerbosch.h. */
#include "../check.h"

#include <datamunge/algorithms/bron_kerbosch.h>
#include <datamunge/base/alloc.h>
#include <limits.h>

int main(void) {
  /* Path 0-1-2: cliques {0,1}, {1,2}. */
  const size_t off[] = {0, 1, 3, 4};
  const int ent[] = {1, 0, 2, 1};
  datamunge_algorithms_BronKerboschTrace t;
  CHECK_OK(datamunge_algorithms_bron_kerbosch(3, off, ent, 3, &t));
  CHECK(t.clique_count == 2 && t.node_count == 0 && t.clique_size_count_count == 0);
  CHECK(t.clique_offsets[1] == 2 && t.clique_members[0] == 0 && t.clique_members[1] == 1);
  CHECK(t.clique_members[2] == 1 && t.clique_members[3] == 2);
  CHECK(t.edge_count == 2 && t.input_adjacency_entries == 4);
  datamunge_algorithms_BronKerboschTrace_free(&t);

  /* Triangle trace. */
  const size_t toff[] = {0, 2, 4, 6};
  const int tent[] = {1, 2, 0, 2, 0, 1};
  CHECK_OK(datamunge_algorithms_bron_kerbosch_trace(3, toff, tent, 3, 0, &t));
  CHECK(t.clique_count == 1 && t.clique_offsets[1] == 3);
  CHECK(t.recursive_calls == 4 && t.max_depth == 3 && t.branches == 3 && t.node_count == 4);
  CHECK(t.nodes[0].pivot == 0 && t.nodes[0].branch_count == 1 && t.nodes[0].branch_vertices[0] == 0);
  CHECK(t.nodes[3].reported && t.nodes[3].r_count == 3);
  CHECK(t.clique_size_count_count == 4 && t.clique_size_counts[3] == 1);
  datamunge_algorithms_BronKerboschTrace_free(&t);
  CHECK(t.nodes == NULL);
  CHECK_STATUS(datamunge_algorithms_bron_kerbosch_trace(3, toff, tent, 3, 2, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "Bron-Kerbosch call budget exhausted");
  CHECK(t.clique_members == NULL && t.nodes == NULL);

  /* Empty graph: one empty clique. */
  CHECK_OK(datamunge_algorithms_bron_kerbosch(0, NULL, NULL, 0, &t));
  CHECK(t.clique_count == 1 && t.clique_offsets[0] == 0 && t.clique_offsets[1] == 0);
  datamunge_algorithms_BronKerboschTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_bron_kerbosch(4, off, ent, 3, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bron-Kerbosch requires nonnegative n and at least n adjacency rows");
  CHECK_STATUS(datamunge_algorithms_bron_kerbosch(2, off, ent, 3, &t), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Bron-Kerbosch endpoint outside [0,n)");

  size_t* goff = NULL;
  int* gent = NULL;
  int n = 0;
  const int parts[] = {2, 2};
  CHECK_OK(datamunge_algorithms_complete_multipartite_graph(parts, 2, &goff, &gent, &n));
  CHECK(n == 4 && goff[4] == 8 && gent[0] == 2 && gent[1] == 3 && gent[4] == 0 && gent[5] == 1);
  CHECK_OK(datamunge_algorithms_bron_kerbosch(n, goff, gent, (size_t)n, &t));
  CHECK(t.clique_count == 4 && t.edge_count == 4);
  datamunge_algorithms_BronKerboschTrace_free(&t);
  datamunge_free(goff);
  datamunge_free(gent);
  const int bad[] = {2, 0};
  CHECK_STATUS(datamunge_algorithms_complete_multipartite_graph(bad, 2, &goff, &gent, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multipartite part sizes must be positive");
  const int big[] = {INT_MAX, 1};
  CHECK_STATUS(datamunge_algorithms_complete_multipartite_graph(big, 2, &goff, &gent, &n), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_algorithms_complete_multipartite_graph(NULL, 0, &goff, &gent, &n));
  CHECK(n == 0 && goff[0] == 0);
  datamunge_free(goff);
  datamunge_free(gent);
  return check_finish();
}
