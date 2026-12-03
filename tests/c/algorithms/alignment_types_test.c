/* C tests for datamunge/algorithms/alignment_types.h. */
#include <datamunge/algorithms/alignment_types.h>
#include <datamunge/base/text.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_AlignmentScoring s = datamunge_algorithms_AlignmentScoring_default();
  CHECK(s.match == 2 && s.mismatch == -1 && s.gap == -2);
  datamunge_algorithms_Alignment a = {3, NULL, 0, NULL, 0};
  datamunge_text t = {"A-C", 3};
  CHECK_OK(datamunge_text_dup(t, &a.a_aligned));
  a.a_size = 3;
  CHECK_STR(a.a_aligned, "A-C");
  datamunge_algorithms_Alignment_free(&a);
  CHECK(a.a_aligned == NULL && a.score == 0 && a.a_size == 0);
  datamunge_algorithms_Alignment_free(NULL);
  return check_finish();
}
