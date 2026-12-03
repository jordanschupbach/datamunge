/** @file pollard_rho_test.c
 *  @brief The C Brent rho API: splits, complete factorizations, histories, limits and walks. */
#include <datamunge/algorithms/pollard_rho.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_RhoFactorTrace t;
  CHECK_OK(datamunge_algorithms_pollard_rho_factor_trace(8051, NULL, true, &t)); /* 83 * 97 */
  CHECK(t.factor == 83 || t.factor == 97);
  CHECK(t.work.attempts >= 1 && t.work.evaluations == t.history.evaluation_count && t.work.gcd_calls == t.history.gcd_count);
  CHECK(t.history.split_count == 0 && t.work.primality_calls == 1);
  for (size_t i = 0; i < t.history.evaluation_count; ++i) {
    const datamunge_algorithms_RhoFactorEvaluation* e = &t.history.evaluations[i];
    CHECK(e->after == (e->before * e->before + e->constant) % 8051);
  }
  datamunge_algorithms_RhoFactorTrace_free(&t);
  CHECK(t.history.evaluations == NULL);

  CHECK_OK(datamunge_algorithms_pollard_rho_factor_trace(97, NULL, false, &t));
  CHECK(t.factor == 97 && t.work.evaluations == 0);
  CHECK_OK(datamunge_algorithms_pollard_rho_factor_trace(1, NULL, false, &t));
  CHECK(t.factor == 1 && t.work.primality_calls == 0);
  CHECK_OK(datamunge_algorithms_pollard_rho_factor_trace(1000, NULL, false, &t));
  CHECK(t.factor == 2);

  datamunge_algorithms_FactorizationTrace f;
  CHECK_OK(datamunge_algorithms_factorize_trace(600851475143ULL, NULL, true, &f));
  const uint64_t expect[4] = {71, 839, 1471, 6857};
  CHECK(f.factor_count == 4);
  for (size_t i = 0; i < 4 && i < f.factor_count; ++i) CHECK(f.factors[i] == expect[i]);
  CHECK(f.history.split_count == 3);
  datamunge_algorithms_FactorizationTrace_free(&f);

  CHECK_OK(datamunge_algorithms_factorize_trace(360, NULL, false, &f));
  CHECK(f.factor_count == 6 && f.work.peeled_twos == 3 && f.factors[0] == 2 && f.factors[5] == 5);
  datamunge_algorithms_FactorizationTrace_free(&f);
  CHECK_OK(datamunge_algorithms_factorize_trace(1, NULL, false, &f));
  CHECK(f.factor_count == 0 && f.factors == NULL);
  CHECK_OK(datamunge_algorithms_factorize_trace(4294967291ULL * 4294967279ULL, NULL, false, &f));
  CHECK(f.factor_count == 2 && f.factors[0] == 4294967279ULL && f.factors[1] == 4294967291ULL);
  datamunge_algorithms_FactorizationTrace_free(&f);

  CHECK_STATUS(datamunge_algorithms_factorize_trace(0, NULL, false, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "factorize: zero has no prime factorization");
  datamunge_algorithms_RhoFactorOptions o = datamunge_algorithms_RhoFactorOptions_default();
  CHECK(o.max_evaluations == 10000000 && o.max_trace_records == 1000000);
  o.max_evaluations = 3;
  CHECK_STATUS(datamunge_algorithms_pollard_rho_factor_trace(8051, &o, false, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rho evaluation policy");
  o = datamunge_algorithms_RhoFactorOptions_default();
  o.max_trace_records = 2;
  CHECK_STATUS(datamunge_algorithms_pollard_rho_factor_trace(8051, &o, true, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rho history policy");
  CHECK(t.history.evaluations == NULL);

  datamunge_algorithms_RhoPolynomialWalk w;
  CHECK_OK(datamunge_algorithms_rho_polynomial_walk(8051, 1, 2, 30, 83, 1000000, &w));
  CHECK(w.count == 30 && w.states[0] == 2 && w.states[1] == 5 && w.states[2] == 26 && w.repeated);
  CHECK(w.projected[w.cycle_head] == w.projected[w.cycle_head + w.period] && w.period > 0);
  datamunge_algorithms_RhoPolynomialWalk_free(&w);
  CHECK_OK(datamunge_algorithms_rho_polynomial_walk(10, 0, 3, 0, 0, 0, &w));
  CHECK(w.count == 0 && !w.repeated);
  CHECK_STATUS(datamunge_algorithms_rho_polynomial_walk(1, 0, 0, 5, 0, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rho orbit modulus >=2 required");
  CHECK_STATUS(datamunge_algorithms_rho_polynomial_walk(10, 0, 0, 5, 3, 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rho orbit projection must divide modulus");
  CHECK_STATUS(datamunge_algorithms_rho_polynomial_walk(10, 0, 0, 6, 0, 10, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rho orbit history policy");
  datamunge_algorithms_RhoPolynomialWalk_free(NULL);
  return check_finish();
}
