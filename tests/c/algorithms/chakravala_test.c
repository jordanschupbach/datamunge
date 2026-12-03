/* C tests for algorithms/chakravala.h. */
#include <datamunge/algorithms/chakravala.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_PellSolution s;
  CHECK_OK(datamunge_algorithms_chakravala(61, &s));
  CHECK(s.found && s.x == 1766319049 && s.y == 226153980);
  CHECK(datamunge_algorithms_pell_is_solution(61, &s));
  CHECK_OK(datamunge_algorithms_chakravala(2, &s));
  CHECK(s.found && s.x == 3 && s.y == 2);
  CHECK_OK(datamunge_algorithms_chakravala(67, &s));
  CHECK(s.found && s.x == 48842 && s.y == 5967);
  CHECK_OK(datamunge_algorithms_chakravala(49, &s));
  CHECK(!s.found && s.x == 0 && s.y == 0);
  CHECK_OK(datamunge_algorithms_chakravala(0, &s));
  CHECK(!s.found);

  datamunge_algorithms_PellSolution bad = {3, 2, true};
  CHECK(datamunge_algorithms_pell_is_solution(2, &bad));
  bad.x = 4;
  CHECK(!datamunge_algorithms_pell_is_solution(2, &bad));
  bad.found = false;
  bad.x = 3;
  CHECK(!datamunge_algorithms_pell_is_solution(2, &bad));
  CHECK(!datamunge_algorithms_pell_is_solution(2, NULL));

  datamunge_algorithms_ChakravalaTrace t;
  CHECK_OK(datamunge_algorithms_chakravala_trace(61, 100000, &t));
  CHECK(t.N == 61 && t.initial.a == 7 && t.initial.b == 1 && t.initial.k == -12);
  CHECK(t.step_count > 0 && t.steps[0].before.k == -12 && t.steps[0].choice.modulus == 12);
  CHECK(t.steps[t.step_count - 1].after.k == 1 && t.solution.x == 1766319049);
  for (size_t i = 0; i < t.step_count; ++i) {
    const datamunge_algorithms_ChakravalaStep* p = &t.steps[i];
    CHECK(p->after.a * p->after.a - (datamunge_algorithms_int128)61 * p->after.b * p->after.b == p->after.k);
  }
  datamunge_algorithms_ChakravalaTrace_free(&t);
  CHECK(t.steps == NULL && t.step_count == 0);
  CHECK_OK(datamunge_algorithms_chakravala_trace(49, 0, &t));
  CHECK(t.step_count == 0 && t.initial.k == 0 && !t.solution.found);
  datamunge_algorithms_ChakravalaTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_chakravala_trace(61, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "chakravala: cyclic update budget exhausted");
  datamunge_algorithms_ChakravalaTrace_free(NULL);
  return check_finish();
}
