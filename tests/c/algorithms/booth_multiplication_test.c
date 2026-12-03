/* C tests for datamunge/algorithms/booth_multiplication.h. */
#include "../check.h"

#include <datamunge/algorithms/booth_multiplication.h>

int main(void) {
  datamunge_algorithms_BoothResult r = datamunge_algorithms_booth_multiply(7, -3);
  CHECK(r.product == -21);
  r = datamunge_algorithms_booth_multiply(INT32_MIN, INT32_MIN);
  CHECK(r.product == (int64_t)1 << 62);
  r = datamunge_algorithms_booth_multiply(INT32_MAX, INT32_MIN);
  CHECK(r.product == (int64_t)INT32_MAX * INT32_MIN);
  r = datamunge_algorithms_booth_multiply(5, 0);
  CHECK(r.product == 0 && r.additions == 0 && r.subtractions == 0);
  /* -1 = all ones: one subtraction at bit 0. */
  r = datamunge_algorithms_booth_multiply(9, -1);
  CHECK(r.product == -9 && r.additions == 0 && r.subtractions == 1);
  /* 6 = 0b110: -1 at bit 1, +1 at bit 3. */
  r = datamunge_algorithms_booth_multiply(3, 6);
  CHECK(r.product == 18 && r.additions == 1 && r.subtractions == 1);
  for (int32_t a = -40; a <= 40; a += 7)
    for (int32_t b = -1000; b <= 1000; b += 37) CHECK(datamunge_algorithms_booth_multiply(a, b).product == (int64_t)a * b);

  datamunge_algorithms_BoothTrace t;
  datamunge_algorithms_booth_multiply_trace(3, 6, &t);
  CHECK(t.multiplicand == 3 && t.multiplier == 6 && t.result.product == 18);
  CHECK(t.steps[0].bit_index == 0 && t.steps[0].digit == 0);
  CHECK(t.steps[1].digit == -1 && t.steps[1].scaled_multiplicand == 6 && t.steps[1].contribution == -6);
  CHECK(t.steps[3].digit == 1 && t.steps[3].previous == 1 && t.steps[3].current == 0 && t.steps[3].accumulator == 18);
  CHECK(t.steps[31].bit_index == 31 && t.steps[31].accumulator == 18);
  return check_finish();
}
