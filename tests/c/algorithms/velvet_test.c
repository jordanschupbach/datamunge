/** @file velvet_test.c
 *  @brief The C toy de Bruijn assembler: graph, walk, spelling, failure and errors. */
#include <datamunge/algorithms/velvet.h>
#include <stddef.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_VelvetWork w;
  datamunge_text reads[2];
  reads[0] = datamunge_text_of("ATG");
  reads[1] = datamunge_text_of("TGC");
  /* k = 3: edges AT->TG, TG->GC; spelling ATGC. */
  CHECK_OK(datamunge_algorithms_velvet_work(reads, 2, 3, &w));
  CHECK(w.eulerian && w.edge_count == 2 && w.vertex_count == 3 && w.vertex_size == 2);
  CHECK_STR(w.sequence, "ATGC");
  CHECK(w.sequence_size == 4 && w.walk_size == 3 && w.consumed == 2);
  CHECK(memcmp(w.vertices, "ATTGGC", 6) == 0);
  CHECK(w.walk[0] == 0 && w.walk[2] == 2);
  datamunge_algorithms_VelvetWork_free(&w);
  CHECK(w.sequence == NULL);

  /* Two sources: not Eulerian, graph still reported. */
  reads[0] = datamunge_text_of("AC");
  reads[1] = datamunge_text_of("GC");
  CHECK_OK(datamunge_algorithms_velvet_work(reads, 2, 2, &w));
  CHECK(!w.eulerian && w.edge_count == 2 && w.walk_size == 0 && w.sequence_size == 0);
  CHECK_STR(w.sequence, "");
  datamunge_algorithms_VelvetWork_free(&w);

  /* A cycle starts at the lexicographically smallest vertex with edges. */
  reads[0] = datamunge_text_of("CAC");
  CHECK_OK(datamunge_algorithms_velvet_work(reads, 1, 2, &w));
  CHECK(w.eulerian);
  CHECK_STR(w.sequence, "ACA");
  datamunge_algorithms_VelvetWork_free(&w);

  /* Short reads: no edges, trivially Eulerian. */
  CHECK_OK(datamunge_algorithms_velvet_work(reads, 1, 5, &w));
  CHECK(w.eulerian && w.edge_count == 0 && w.vertex_count == 0);
  datamunge_algorithms_VelvetWork_free(&w);
  datamunge_algorithms_VelvetWork_free(NULL);

  CHECK_STATUS(datamunge_algorithms_velvet_work(reads, 1, 1, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "velvet k");
  CHECK_STATUS(datamunge_algorithms_velvet_work(reads, 1, 1001, &w), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
