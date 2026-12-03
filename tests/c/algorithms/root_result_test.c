/** @file root_result_test.c
 *  @brief The C RootResult record: default values and field layout. */
#include <datamunge/algorithms/root_result.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_RootResult r = datamunge_algorithms_RootResult_default();
  CHECK(!r.converged);
  CHECK(r.root == 0.0);
  CHECK(r.iterations == 0);
  CHECK(r.residual == 0.0);
  r.converged = true;
  r.root = 1.5;
  r.iterations = 7;
  r.residual = 1e-12;
  datamunge_algorithms_RootResult copy = r;
  CHECK(copy.converged && copy.root == 1.5 && copy.iterations == 7 && copy.residual == 1e-12);
  return check_finish();
}
