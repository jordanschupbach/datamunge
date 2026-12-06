/** @file extended_euclidean_test.c
 *  @brief C tests for datamunge/algorithms/extended_euclidean.h. */
#include "../../../src/datamunge/base/platform/wide_integer.h"
#include <datamunge/algorithms/extended_euclidean.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ExtendedGcd g;
  CHECK_OK(datamunge_algorithms_extended_gcd(240, 46, &g));
  CHECK(g.gcd == 2 && 240 * g.x + 46 * g.y == 2);
  CHECK_OK(datamunge_algorithms_extended_gcd(-12, 0, &g));
  CHECK(g.gcd == 12 && g.x == -1 && g.y == 0);
  CHECK_STATUS(datamunge_algorithms_extended_gcd(INT64_MIN, 0, &g), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "extended_gcd: gcd exceeds signed int64; use extended_gcd_certificate");

  datamunge_algorithms_ExtendedGcdCertificate c;
  CHECK_OK(datamunge_algorithms_extended_gcd_certificate(INT64_MIN, 0, &c));
  CHECK(c.gcd == (uint64_t)1 << 63);
  CHECK(datamunge_algorithms_bezout_certificate_valid(INT64_MIN, 0, &c));
  CHECK_OK(datamunge_algorithms_extended_gcd_certificate(240, 46, &c));
  CHECK(datamunge_algorithms_bezout_certificate_valid(240, 46, &c));
  c.x += 1;
  CHECK(!datamunge_algorithms_bezout_certificate_valid(240, 46, &c));
  c.gcd = 0;
  CHECK(!datamunge_algorithms_bezout_certificate_valid(240, 46, &c));
  CHECK(datamunge_algorithms_bezout_certificate_valid(0, 0, &c));

  datamunge_algorithms_EuclidOutcome o;
  CHECK_OK(datamunge_algorithms_extended_gcd_work(-3, 7, &o));
  CHECK(o.certificate.gcd == 1 && o.work.coefficient_updates == 2 * o.work.divisions);

  datamunge_algorithms_EuclidTrace t;
  CHECK_OK(datamunge_algorithms_extended_gcd_trace(240, 46, 0, &t));
  CHECK(t.row_count == t.captured_entries && t.row_count == t.outcome.work.divisions + 2);
  CHECK(!t.rows[0].divided && dm_i128_cmp(t.rows[0].remainder, dm_i128_word(240)) == 0 && dm_i128_cmp(t.rows[2].quotient, dm_i128_word(5)) == 0 && dm_i128_cmp(t.rows[2].remainder, dm_i128_word(10)) == 0);
  CHECK(dm_i128_cmp(t.rows[t.row_count - 1].remainder, dm_i128_word(0)) == 0);
  datamunge_algorithms_EuclidTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_extended_gcd_trace(240, 46, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euclid row capture limit exceeded");

  int64_t inv = 0;
  CHECK_OK(datamunge_algorithms_modular_inverse(3, 11, &inv));
  CHECK(inv == 4);
  CHECK_OK(datamunge_algorithms_modular_inverse(-3, 11, &inv));
  CHECK(inv == 7);
  CHECK_OK(datamunge_algorithms_modular_inverse(5, 1, &inv));
  CHECK(inv == 0);
  CHECK_STATUS(datamunge_algorithms_modular_inverse(3, 0, &inv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "modular_inverse: modulus must be positive");
  CHECK_STATUS(datamunge_algorithms_modular_inverse(4, 8, &inv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "modular_inverse: value and modulus are not coprime");

  datamunge_algorithms_ModularInverseTrace mt;
  CHECK_OK(datamunge_algorithms_modular_inverse_trace(3, 11, 0, &mt));
  CHECK(mt.inverse == 4 && mt.modulus == 11 && mt.euclid.row_count >= 3);
  datamunge_algorithms_ModularInverseTrace_free(&mt);
  CHECK_STATUS(datamunge_algorithms_modular_inverse_trace(4, 8, 0, &mt), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_ModularInverseTrace_free(NULL);
  return check_finish();
}
