/** @file number_theory_test.c
 *  @brief C tests for baby-step giant-step, element order and primitive roots. */
#include <datamunge/algorithms/number_theory.h>
#include "../check.h"

static uint64_t pw(uint64_t b, uint64_t e, uint64_t m) {
  uint64_t r = 1 % m;
  b %= m;
  while (e) {
    if (e & 1) r = r * b % m;
    b = b * b % m;
    e >>= 1;
  }
  return r;
}

int main(void) {
  datamunge_algorithms_DiscreteLog d;
  CHECK_OK(datamunge_algorithms_baby_step_giant_step(2, 3, 101, &d));
  CHECK(d.exists && pw(2, d.exponent, 101) == 3);
  CHECK_OK(datamunge_algorithms_baby_step_giant_step(4, 2, 7, &d)); /* <4> = {1,4,2} */
  CHECK(d.exists && pw(4, d.exponent, 7) == 2);
  CHECK_OK(datamunge_algorithms_baby_step_giant_step(2, 3, 7, &d)); /* <2> = {1,2,4} */
  CHECK(!d.exists);
  CHECK_OK(datamunge_algorithms_baby_step_giant_step(2, 3, 1, &d));
  CHECK(!d.exists);

  datamunge_algorithms_BsgsTrace t;
  CHECK_OK(datamunge_algorithms_baby_step_giant_step_trace(3, 13, 17, 0, 0, true, &t));
  CHECK(t.exists && pw(3, t.exponent, 17) == 13);
  CHECK(t.order == 16 && t.table_size == 4 && t.baby_steps == 4 && t.baby_count == 4);
  CHECK(t.giant_count == t.giant_steps);
  CHECK(t.exponent == t.giant_index * 4 + t.baby_index);
  CHECK(t.baby[0] == 1 && t.baby[1] == 3 && t.baby[2] == 9 && t.baby[3] == 10);
  datamunge_algorithms_BsgsTrace_free(&t);
  CHECK(t.baby == NULL);
  CHECK_OK(datamunge_algorithms_baby_step_giant_step_trace(3, 13, 17, 0, 0, false, &t));
  CHECK(t.baby == NULL && t.giant == NULL && t.exists);
  CHECK_STATUS(datamunge_algorithms_baby_step_giant_step_trace(3, 13, 1, 0, 0, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "baby_step_giant_step_trace: p must be at least 2");
  CHECK_STATUS(datamunge_algorithms_baby_step_giant_step_trace(17, 13, 17, 0, 0, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "baby_step_giant_step_trace: base must be a unit mod p");

  uint64_t o = 0;
  CHECK_OK(datamunge_algorithms_element_order(2, 7, &o));
  CHECK(o == 3);
  CHECK_OK(datamunge_algorithms_element_order(3, 7, &o));
  CHECK(o == 6);
  CHECK_OK(datamunge_algorithms_element_order(1, 2, &o));
  CHECK(o == 1);
  CHECK_STATUS(datamunge_algorithms_element_order(7, 7, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "element_order: g must be a unit mod p");
  CHECK_STATUS(datamunge_algorithms_element_order(1, 1, &o), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algorithms_primitive_root(7, &o));
  CHECK(o == 3);
  CHECK_OK(datamunge_algorithms_primitive_root(2, &o));
  CHECK(o == 1);
  CHECK_OK(datamunge_algorithms_primitive_root(65537, &o));
  CHECK(o == 3);
  CHECK_STATUS(datamunge_algorithms_primitive_root(0, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "primitive_root: p must be at least 2");
  return check_finish();
}
