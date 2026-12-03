/* C tests for datamunge/algorithms/berlekamp_massey.h. */
#include <datamunge/algorithms/berlekamp_massey.h>

#include "../check.h"

int main(void) {
  /* s_i = s_{i-1} xor s_{i-3}: connection polynomial 1 + x + x^3. */
  const int s[] = {1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1};
  int c[12], L = -1;
  CHECK_OK(datamunge_algorithms_berlekamp_massey(s, 11, c, &L));
  CHECK(L == 3 && c[0] == 1 && c[1] == 1 && c[2] == 0 && c[3] == 1);
  const int zeros[] = {0, 0, 0};
  CHECK_OK(datamunge_algorithms_berlekamp_massey(zeros, 3, c, &L));
  CHECK(L == 0 && c[0] == 1);
  const int last[] = {0, 0, 1};
  CHECK_OK(datamunge_algorithms_berlekamp_massey(last, 3, c, &L));
  CHECK(L == 3);
  CHECK_OK(datamunge_algorithms_berlekamp_massey(NULL, 0, c, &L));
  CHECK(L == 0 && c[0] == 1);
  return check_finish();
}
