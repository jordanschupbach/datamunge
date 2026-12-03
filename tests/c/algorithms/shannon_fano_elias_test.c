/** @file shannon_fano_elias_test.c
 *  @brief C tests for shannon_fano_elias.h. */
#include "../check.h"
#include <datamunge/algorithms/shannon_fano_elias.h>

int main(void) {
  /* Cover and Thomas example 5.9: p = (0.25, 0.5, 0.125, 0.125). */
  const uint32_t f[] = {2, 4, 1, 1};
  const uint32_t zero[] = {0, 0};
  const int src[] = {1, 0, 3, 2, 1};
  datamunge_algorithms_SFECodebookRun r;
  datamunge_algorithms_PrefixCodecResult e, d;
  datamunge_algorithms_SFEOptions o = datamunge_algorithms_sfe_default_options();
  size_t i;
  CHECK_OK(datamunge_algorithms_shannon_fano_elias_trace(f, 4, NULL, &r));
  CHECK(r.total == 8 && r.symbol_count == 4 && r.word_count == 4);
  /* lengths ceil(log2(1/p)) + 1 = 3, 2, 4, 4 */
  CHECK(r.codebook_offsets[1] == 3 && r.codebook_offsets[2] == 5 && r.codebook_offsets[4] == 13);
  /* midpoint of symbol 0: 1/8 = 0.001 -> 001 */
  CHECK(r.codebook_bits[0] == 0 && r.codebook_bits[1] == 0 && r.codebook_bits[2] == 1);
  /* symbol 1: (2 + 2)/8 = 0.5 -> 10 */
  CHECK(r.words[1].bits[0] == 1 && r.words[1].bits[1] == 0 && r.words[1].cumulative == 2);
  CHECK_NEAR(r.entropy, 1.75, 1e-15);
  CHECK_NEAR(r.average_bits, 0.25 * 3 + 0.5 * 2 + 0.25 * 4, 1e-15);
  datamunge_algorithms_SFECodebookRun_free(&r);

  CHECK_OK(datamunge_algorithms_shannon_fano_elias_encode(src, 5, f, 4, NULL, 1, &e));
  CHECK(e.bit_count == 2 + 3 + 4 + 4 + 2 && e.span_count == 5);
  CHECK_OK(datamunge_algorithms_shannon_fano_elias_decode(e.bits, e.bit_count, f, 4, 5, NULL, 0, &d));
  CHECK(d.symbol_count == 5);
  for (i = 0; i < 5; ++i) CHECK(d.symbols[i] == src[i]);
  datamunge_algorithms_PrefixCodecResult_free(&d);
  CHECK_STATUS(datamunge_algorithms_shannon_fano_elias_decode(e.bits, e.bit_count - 1, f, 4, 5, NULL, 0, &d),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_PrefixCodecResult_free(&e);

  CHECK_STATUS(datamunge_algorithms_shannon_fano_elias_run(zero, 2, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SFE: all-zero model");
  CHECK_OK(datamunge_algorithms_shannon_fano_elias_run(NULL, 0, NULL, &r));
  CHECK(r.symbol_count == 0 && r.entropy == 0);
  datamunge_algorithms_SFECodebookRun_free(&r);
  o.max_bits = 12;
  CHECK_STATUS(datamunge_algorithms_shannon_fano_elias_run(f, 4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prefix codec: capacity/policy");
  return check_finish();
}
