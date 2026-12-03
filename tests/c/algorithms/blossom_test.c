/* C tests for datamunge/algorithms/blossom.h. */
#include "../check.h"

#include <datamunge/algorithms/blossom.h>
#include <limits.h>

int main(void) {
  datamunge_algorithms_GeneralMatchingResult r;
  const size_t tri[] = {0, 1, 1, 2, 2, 0, 1, 3};
  CHECK_OK(datamunge_algorithms_blossom_maximum_matching(4, tri, 4, &r));
  CHECK(r.size == 2 && r.vertex_count == 4);
  for (size_t v = 0; v < 4; ++v) CHECK(r.mate[v] != DATAMUNGE_ALGORITHMS_GENERAL_MATCHING_UNMATCHED && r.mate[r.mate[v]] == v);
  datamunge_algorithms_GeneralMatchingResult_free(&r);
  CHECK(r.mate == NULL);

  const size_t six[] = {0, 1, 1, 2, 2, 0, 1, 3, 3, 4, 2, 5};
  CHECK_OK(datamunge_algorithms_blossom_maximum_matching(6, six, 6, &r));
  CHECK(r.size == 3);
  datamunge_algorithms_GeneralMatchingResult_free(&r);

  CHECK_OK(datamunge_algorithms_blossom_maximum_matching(1, NULL, 0, &r));
  CHECK(r.size == 0 && r.mate[0] == DATAMUNGE_ALGORITHMS_GENERAL_MATCHING_UNMATCHED);
  datamunge_algorithms_GeneralMatchingResult_free(&r);
  CHECK_OK(datamunge_algorithms_blossom_maximum_matching(0, NULL, 0, &r));
  CHECK(r.size == 0 && r.vertex_count == 0);
  datamunge_algorithms_GeneralMatchingResult_free(&r);

  /* Self-loops ignored; a 5-cycle matches 2 pairs. */
  const size_t c5[] = {0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 0};
  CHECK_OK(datamunge_algorithms_blossom_maximum_matching(5, c5, 6, &r));
  CHECK(r.size == 2);
  datamunge_algorithms_GeneralMatchingResult_free(&r);

  const size_t bad[] = {0, 3};
  CHECK_STATUS(datamunge_algorithms_blossom_maximum_matching(3, bad, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "blossom_maximum_matching: edge endpoint out of range");
  CHECK_STATUS(datamunge_algorithms_blossom_maximum_matching((size_t)INT_MAX + 1, bad, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "blossom_maximum_matching: vertex count exceeds INT_MAX");

  datamunge_algorithms_GeneralMatchingTrace t;
  CHECK_OK(datamunge_algorithms_blossom_maximum_matching_trace(4, tri, 4, &t));
  CHECK(t.result.size == 2 && t.augmentation_count == 2);
  CHECK(t.contraction_count >= 1);
  CHECK(t.contractions[0].base == 2 && t.contractions[0].member_count == 3);
  CHECK(t.contractions[0].members[0] == 0 && t.contractions[0].members[1] == 1 && t.contractions[0].members[2] == 2);
  const datamunge_algorithms_MatchingAugmentation* last = &t.augmentations[1];
  CHECK(last->path_count == 4 && last->path[0] == 2 && last->path[1] == 0 && last->path[2] == 1 && last->path[3] == 3);
  CHECK(last->matching.size == 2);
  CHECK(t.searches >= 2 && t.edge_scans > 0);
  datamunge_algorithms_GeneralMatchingTrace_free(&t);
  CHECK(t.contractions == NULL && t.augmentation_count == 0);
  CHECK_STATUS(datamunge_algorithms_blossom_maximum_matching_trace(3, bad, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(t.result.mate == NULL);
  return check_finish();
}
