/* C tests for datamunge/algorithms/binary_splitting.h. */
#include <datamunge/algorithms/binary_splitting.h>

#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_BinSplitResult r;
  CHECK_OK(datamunge_algorithms_binary_splitting_e(4, &r));
  CHECK(r.num == 16 && r.den == 6);
  CHECK_OK(datamunge_algorithms_binary_splitting_e(3, &r));
  CHECK(r.num == 5 && r.den == 2 && r.value == 2.5);
  CHECK_OK(datamunge_algorithms_binary_splitting_e(-3, &r));
  CHECK(r.num == 1 && r.den == 1);
  CHECK_OK(datamunge_algorithms_binary_splitting_e(21, &r));
  CHECK_NEAR(r.value, exp(1.0), 1e-15);
  CHECK_STATUS(datamunge_algorithms_binary_splitting_e(22, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "binary_splitting_e: at most 21 terms fit uint64");
  datamunge_algorithms_BinSplitTrace t;
  CHECK_OK(datamunge_algorithms_binary_splitting_e_trace(4, &t));
  CHECK(t.terms == 4 && t.node_count == 7);
  CHECK(t.nodes[6].begin == 0 && t.nodes[6].end == 4 && t.nodes[6].num == 16 && t.nodes[6].den == 6);
  CHECK(t.nodes[6].left == 2 && t.nodes[6].right == 5 && t.nodes[0].left == -1);
  CHECK_OK(datamunge_algorithms_binary_splitting_e_trace(21, &t));
  CHECK(t.node_count == 41);
  return check_finish();
}
