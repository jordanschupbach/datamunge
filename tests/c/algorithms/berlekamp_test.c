/* C tests for datamunge/algorithms/berlekamp.h. */
#include <datamunge/algorithms/berlekamp.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* (x - 2)(x - 5)(x - 9) over GF(13), plus x^2 + 1 which has no roots mod 7. */
  const int64_t f[] = {-90, 73, -16, 1};
  int64_t* roots = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_berlekamp_roots(f, 4, 13, DATAMUNGE_ALGORITHMS_BERLEKAMP_SEED, &roots, &count));
  CHECK(count == 3 && roots[0] == 2 && roots[1] == 5 && roots[2] == 9);
  datamunge_free(roots);
  const int64_t g[] = {1, 0, 1};
  CHECK_OK(datamunge_algorithms_berlekamp_roots(g, 3, 7, 1, &roots, &count));
  CHECK(count == 0 && roots == NULL);
  /* Square roots of 2 mod 7 (3 and 4); seed 0 uses the fallback state. */
  const int64_t h[] = {-2, 0, 1};
  CHECK_OK(datamunge_algorithms_berlekamp_roots(h, 3, 7, 0, &roots, &count));
  CHECK(count == 2 && roots[0] == 3 && roots[1] == 4);
  datamunge_free(roots);
  CHECK_OK(datamunge_algorithms_berlekamp_roots(NULL, 0, 7, 1, &roots, &count));
  CHECK(count == 0);
  CHECK_STATUS(datamunge_algorithms_berlekamp_roots(h, 3, 0, 1, &roots, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "berlekamp_roots: p must be positive");
  return check_finish();
}
