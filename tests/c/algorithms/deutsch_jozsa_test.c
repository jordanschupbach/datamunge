/** @file deutsch_jozsa_test.c
 *  @brief C tests for datamunge/algorithms/deutsch_jozsa.h.
 */
#include "../check.h"

#include <datamunge/algorithms/deutsch_jozsa.h>

static datamunge_status constant_one(void* user, size_t x, int* out) {
  (void)user;
  (void)x;
  *out = 1;
  return DATAMUNGE_OK;
}

static datamunge_status low_bit(void* user, size_t x, int* out) {
  ++*(int*)user;
  *out = (int)(x & 1);
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, size_t x, int* out) {
  (void)user;
  *out = 0;
  return x == 2 ? datamunge_error(DATAMUNGE_RUNTIME_ERROR, "oracle failed") : DATAMUNGE_OK;
}

int main(void) {
  int calls = 0;
  datamunge_algorithms_DeutschJozsaResult r;
  CHECK_OK(datamunge_algorithms_deutsch_jozsa(3, constant_one, NULL, &r));
  CHECK(r.constant);
  CHECK_NEAR(r.prob_all_zero, 1.0, 1e-12);
  CHECK_OK(datamunge_algorithms_deutsch_jozsa(3, low_bit, &calls, &r));
  CHECK(!r.constant);
  CHECK_NEAR(r.prob_all_zero, 0.0, 1e-12);
  CHECK(calls == 8);
  CHECK_STATUS(datamunge_algorithms_deutsch_jozsa(-1, constant_one, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "deutsch_jozsa: invalid qubit count");
  CHECK_STATUS(datamunge_algorithms_deutsch_jozsa(2, NULL, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "deutsch_jozsa: empty callback");
  CHECK_STATUS(datamunge_algorithms_deutsch_jozsa(3, failing, NULL, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "oracle failed");

  datamunge_algorithms_DeutschJozsaTrace t;
  calls = 0;
  CHECK_OK(datamunge_algorithms_deutsch_jozsa_trace(2, low_bit, &calls, 1048576, &t));
  CHECK(t.n == 2 && t.size == 4);
  CHECK(t.truth_table[0] == 0 && t.truth_table[1] == 1 && t.truth_table[3] == 1);
  CHECK(t.ones == 2);
  CHECK(t.promise == DATAMUNGE_ALGORITHMS_DEUTSCH_JOZSA_BALANCED);
  CHECK_NEAR(t.before_oracle[3].re, 0.5, 1e-15);
  CHECK_NEAR(t.after_oracle[3].re, -0.5, 1e-15);
  CHECK_NEAR(t.final_state[0].re, 0.0, 1e-15);
  CHECK(t.work.callback_calls == 4);
  datamunge_algorithms_DeutschJozsaTrace_free(&t);
  CHECK(t.truth_table == NULL);
  datamunge_algorithms_DeutschJozsaTrace_free(NULL);
  CHECK_STATUS(datamunge_algorithms_deutsch_jozsa_trace(4, low_bit, &calls, 8, &t), DATAMUNGE_LENGTH_ERROR);

  datamunge_algorithms_DeutschJozsaClassicalResult c;
  CHECK_OK(datamunge_algorithms_deutsch_jozsa_classical(4, constant_one, NULL, &c));
  CHECK(c.constant && c.queries == 9);
  calls = 0;
  CHECK_OK(datamunge_algorithms_deutsch_jozsa_classical(4, low_bit, &calls, &c));
  CHECK(!c.constant && c.queries == 2);
  return check_finish();
}
