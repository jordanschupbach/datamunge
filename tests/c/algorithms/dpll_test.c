/** @file dpll_test.c
 *  @brief The C DPLL kernels: SAT/UNSAT verdicts, work, events, model checks, generator and errors. */
#include <datamunge/algorithms/dpll.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  size_t off[3] = {0, 2, 4};
  int lit[4] = {1, 2, -1, 3};
  const datamunge_algorithms_CnfClauses f = {2, off, lit};
  datamunge_algorithms_SatResult r;
  CHECK_OK(datamunge_algorithms_dpll_sat(3, &f, &r));
  CHECK(r.satisfiable && r.assignment_size == 4);
  bool ok = false;
  CHECK_OK(datamunge_algorithms_cnf_assignment_satisfies(3, &f, r.assignment, r.assignment_size, &ok));
  CHECK(ok);
  datamunge_algorithms_SatResult_free(&r);
  CHECK(r.assignment == NULL);

  size_t off2[3] = {0, 1, 2};
  int lit2[2] = {1, -1};
  const datamunge_algorithms_CnfClauses g = {2, off2, lit2};
  datamunge_algorithms_DpllWork w;
  CHECK_OK(datamunge_algorithms_dpll_sat_work(1, &g, &r, &w));
  CHECK(!r.satisfiable && r.assignment == NULL && w.conflicts == 1 && w.unit_steps == 1 && w.nodes == 1);

  datamunge_algorithms_DpllTrace t;
  CHECK_OK(datamunge_algorithms_dpll_sat_trace(1, &g, 0, &t));
  CHECK(t.event_count == 3 && t.events[0].kind == DATAMUNGE_ALGORITHMS_DPLL_ENTER && t.events[0].parent == SIZE_MAX);
  CHECK(t.events[1].kind == DATAMUNGE_ALGORITHMS_DPLL_UNIT && t.events[1].literal == 1 && t.events[1].clause == 0);
  CHECK(t.events[2].kind == DATAMUNGE_ALGORITHMS_DPLL_CONFLICT && t.events[2].clause == 1);
  CHECK(t.assignments[2 * 1 + 1] == 1 && t.assignments[0 * 2 + 1] == 0);
  CHECK(t.captured_entries == 5 + 3 * 3 && t.clauses.clause_count == 2);
  datamunge_algorithms_DpllTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_dpll_sat_trace(1, &g, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DPLL capture/generator cap exceeded");

  CHECK_STATUS(datamunge_algorithms_dpll_sat(-1, &f, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DPLL variable count must be nonnegative");
  CHECK_STATUS(datamunge_algorithms_dpll_sat(2, &f, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DPLL literal outside variable domain");
  const int partial[4] = {0, 1, 0, 1};
  CHECK_STATUS(datamunge_algorithms_cnf_assignment_satisfies(3, &f, partial, 4, &ok), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CNF model must be total +/-1");

  datamunge_random_MersenneTwister32 e;
  datamunge_random_MersenneTwister32_seed(&e, 4242);
  datamunge_algorithms_CnfClauses c;
  size_t draws = 0;
  CHECK_OK(datamunge_algorithms_random_3sat_formula(25, 50, &e, 0, &c, &draws));
  CHECK(c.clause_count == 50 && c.offsets[50] == 150 && draws >= 300);
  for (size_t k = 0; k < 50; ++k) {
    const int* x = c.literals + 3 * k;
    CHECK(x[0] != 0 && x[0] != x[1] && x[0] != -x[1] && x[1] != x[2] && x[1] != -x[2] && x[0] != x[2] && x[0] != -x[2]);
  }
  datamunge_algorithms_CnfClauses_free(&c);
  CHECK_STATUS(datamunge_algorithms_random_3sat_formula(2, 5, &e, 0, &c, &draws), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_random_3sat_formula(5, 5, &e, 14, &c, &draws), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
