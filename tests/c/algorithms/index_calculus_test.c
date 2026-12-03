/** @file index_calculus_test.c
 *  @brief C tests for index-calculus discrete logarithms. */
#include <datamunge/algorithms/index_calculus.h>
#include "../check.h"

static uint64_t powmod(uint64_t a, uint64_t e, uint64_t m) {
  uint64_t r = 1;
  a %= m;
  while (e) {
    if (e & 1) r = r * a % m;
    a = a * a % m;
    e >>= 1;
  }
  return r;
}

int main(void) {
  const uint64_t p = 1000003, g = 2; /* 2 is primitive modulo 1000003 */
  datamunge_algorithms_IndexCalculusTable t;
  CHECK_OK(datamunge_algorithms_index_calculus_prepare(g, p, DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_SEED, NULL, &t));
  CHECK(t.status == DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY);
  CHECK(t.factor_base_count == t.logarithm_count && t.factor_base[0] == 2 && t.logarithms[0] == 1);
  for (size_t i = 0; i < t.logarithm_count; ++i) CHECK(powmod(g, t.logarithms[i], p) == t.factor_base[i]);
  datamunge_algorithms_IndexCalculusQuery q;
  CHECK_OK(datamunge_algorithms_index_calculus_query(&t, 123456, 4000000, &q));
  CHECK(q.result.found && powmod(g, q.result.x, p) == 123456);
  CHECK(q.power_count == t.factor_base_count && q.attempts >= 1);
  datamunge_algorithms_IndexCalculusQuery_free(&q);
  CHECK(q.powers == NULL);
  CHECK_STATUS(datamunge_algorithms_index_calculus_query(&t, p, 10, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "index calculus nonzero target required");
  t.logarithms[1] ^= 1;
  CHECK_STATUS(datamunge_algorithms_index_calculus_query(&t, 5, 10, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "index calculus unverified table logarithm");
  datamunge_algorithms_IndexCalculusTable_free(&t);

  datamunge_algorithms_IndexCalculusOptions o = datamunge_algorithms_IndexCalculusOptions_default();
  o.relation_attempts = 0;
  datamunge_algorithms_IndexCalculusPreparationTrace tr;
  CHECK_OK(datamunge_algorithms_index_calculus_prepare_trace(g, p, 7, &o, &tr));
  CHECK(tr.table.status == DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_RELATION_LIMIT && tr.relation_count == 0);
  datamunge_algorithms_IndexCalculusPreparationTrace_free(&tr);
  o = datamunge_algorithms_IndexCalculusOptions_default();
  o.factor_base_bound = 30;
  CHECK_OK(datamunge_algorithms_index_calculus_prepare_trace(3, 65537, 11, &o, &tr)); /* p - 1 = 2^16: lifts */
  CHECK(tr.table.status == DATAMUNGE_ALGORITHMS_INDEX_CALCULUS_READY);
  CHECK(tr.relation_count == tr.table.work.accepted_relations && tr.relation_count == 10 + 20);
  CHECK(tr.stage_count == 16 && tr.stages[15].modulus == 65536 && tr.stages[0].modulus == 2);
  CHECK(tr.relations[0].powers != NULL);
  datamunge_algorithms_IndexCalculusPreparationTrace_free(&tr);
  o.max_history_entries = 5;
  CHECK_STATUS(datamunge_algorithms_index_calculus_prepare_trace(3, 65537, 11, &o, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "index calculus complete history cap");

  datamunge_algorithms_DiscreteLogResult r;
  CHECK_OK(datamunge_algorithms_index_calculus(g, 777, p, 1, &r));
  CHECK(r.found && powmod(g, r.x, p) == 777);
  CHECK_OK(datamunge_algorithms_index_calculus(g, 1, p, 1, &r));
  CHECK(r.found && r.x == 0);
  CHECK_STATUS(datamunge_algorithms_index_calculus(4, 5, p, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "index calculus requires a primitive generator");
  CHECK_STATUS(datamunge_algorithms_index_calculus(2, 5, 1000001, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "index calculus prime modulus required");
  return check_finish();
}
