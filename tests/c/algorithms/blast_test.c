/* C tests for datamunge/algorithms/blast.h. */
#include <datamunge/algorithms/blast.h>
#include <datamunge/base/alloc.h>

#include <string.h>

#include "../check.h"

int main(void) {
  const char* q = "ACGTAC";
  const char* d = "TTACGTACGG";
  datamunge_algorithms_BlastSeed* seeds = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_blast_seeds(q, 6, d, 10, 4, &seeds, &count));
  /* ACGT at db 2, CGTA at 3, GTAC at 4. */
  CHECK(count == 3 && seeds[0].query_start == 0 && seeds[0].db_start == 2 && seeds[2].db_start == 4);
  datamunge_free(seeds);
  CHECK_STATUS(datamunge_algorithms_blast_seeds(q, 6, d, 10, 0, &seeds, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BLAST word_size must be positive");

  datamunge_algorithms_HSP* hsps = NULL;
  CHECK_OK(datamunge_algorithms_blast_search(q, 6, d, 10, 4, 2, -1, 5, 6, &hsps, &count));
  CHECK(count == 1 && hsps[0].query_start == 0 && hsps[0].db_start == 2 && hsps[0].length == 6 && hsps[0].score == 12);
  datamunge_free(hsps);
  CHECK_STATUS(datamunge_algorithms_blast_search(q, 6, d, 10, 4, 2, 1, 5, 6, &hsps, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BLAST requires match>0, mismatch<0 and xdrop>=0");

  datamunge_algorithms_BlastExtensionTrace t;
  const datamunge_algorithms_BlastSeed s = {1, 3};
  CHECK_OK(datamunge_algorithms_blast_extend_trace(q, 6, d, 10, s, 4, 2, -1, 5, &t));
  CHECK(t.hsp.query_start == 0 && t.hsp.length == 6 && t.hsp.score == 12);
  CHECK(t.step_count == 2 && !t.steps[0].left && t.steps[1].left && t.steps[1].query_position == 0);
  datamunge_algorithms_BlastExtensionTrace_free(&t);
  const datamunge_algorithms_BlastSeed bad = {0, 0};
  CHECK_STATUS(datamunge_algorithms_blast_extend_trace(q, 6, d, 10, bad, 4, 2, -1, 5, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BLAST trace requires an in-range exact seed");
  return check_finish();
}
