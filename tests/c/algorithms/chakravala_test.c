/* C tests for algorithms/chakravala.h. */
#include "../../../src/datamunge/base/platform/wide_integer.h"
#include <datamunge/algorithms/chakravala.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_PellSolution s;
  CHECK_OK(datamunge_algorithms_chakravala(61, &s));
  CHECK(s.found && dm_i128_cmp(s.x, dm_i128_word(1766319049)) == 0 && dm_i128_cmp(s.y, dm_i128_word(226153980)) == 0);
  CHECK(datamunge_algorithms_pell_is_solution(61, &s));
  CHECK_OK(datamunge_algorithms_chakravala(2, &s));
  CHECK(s.found && dm_i128_cmp(s.x, dm_i128_word(3)) == 0 && dm_i128_cmp(s.y, dm_i128_word(2)) == 0);
  CHECK_OK(datamunge_algorithms_chakravala(67, &s));
  CHECK(s.found && dm_i128_cmp(s.x, dm_i128_word(48842)) == 0 && dm_i128_cmp(s.y, dm_i128_word(5967)) == 0);
  CHECK_OK(datamunge_algorithms_chakravala(49, &s));
  CHECK(!s.found && dm_i128_cmp(s.x, dm_i128_word(0)) == 0 && dm_i128_cmp(s.y, dm_i128_word(0)) == 0);
  CHECK_OK(datamunge_algorithms_chakravala(0, &s));
  CHECK(!s.found);

  datamunge_algorithms_PellSolution bad = {dm_i128_word(3), dm_i128_word(2), true};
  CHECK(datamunge_algorithms_pell_is_solution(2, &bad));
  bad.x = dm_i128_word(4);
  CHECK(!datamunge_algorithms_pell_is_solution(2, &bad));
  bad.found = false;
  bad.x = dm_i128_word(3);
  CHECK(!datamunge_algorithms_pell_is_solution(2, &bad));
  CHECK(!datamunge_algorithms_pell_is_solution(2, NULL));

  datamunge_algorithms_ChakravalaTrace t;
  CHECK_OK(datamunge_algorithms_chakravala_trace(61, 100000, &t));
  CHECK(t.N == 61 && dm_i128_cmp(t.initial.a, dm_i128_word(7)) == 0 && dm_i128_cmp(t.initial.b, dm_i128_word(1)) == 0 && dm_i128_cmp(t.initial.k, dm_i128_word(-12)) == 0);
  CHECK(t.step_count > 0 && dm_i128_cmp(t.steps[0].before.k, dm_i128_word(-12)) == 0 && t.steps[0].choice.modulus == 12);
  CHECK(dm_i128_cmp(t.steps[t.step_count - 1].after.k, dm_i128_word(1)) == 0 && dm_i128_cmp(t.solution.x, dm_i128_word(1766319049)) == 0);
  for (size_t i = 0; i < t.step_count; ++i) {
    const datamunge_algorithms_ChakravalaStep* p = &t.steps[i];
    const int64_t a = dm_i128_narrow(p->after.a), b = dm_i128_narrow(p->after.b);
    CHECK(dm_i128_cmp(p->after.k, dm_i128_word(a * a - 61 * b * b)) == 0);
  }
  datamunge_algorithms_ChakravalaTrace_free(&t);
  CHECK(t.steps == NULL && t.step_count == 0);
  CHECK_OK(datamunge_algorithms_chakravala_trace(49, 0, &t));
  CHECK(t.step_count == 0 && dm_i128_cmp(t.initial.k, dm_i128_word(0)) == 0 && !t.solution.found);
  datamunge_algorithms_ChakravalaTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_chakravala_trace(61, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "chakravala: cyclic update budget exhausted");
  datamunge_algorithms_ChakravalaTrace_free(NULL);
  return check_finish();
}
