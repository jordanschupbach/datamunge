/** @file shannon_fano_test.c
 *  @brief C tests for shannon_fano.h. */
#include "../check.h"
#include <datamunge/algorithms/shannon_fano.h>
#include <datamunge/base/alloc.h>
#include <string.h>

static size_t word_length(const datamunge_algorithms_ShannonFanoCode* c, unsigned char s) {
  return c->offsets[s + 1] - c->offsets[s];
}

int main(void) {
  /* a:15 b:7 c:6 d:6 e:5 (classic example) */
  const size_t counts[] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                           0, 0, 0, 0, 0, 0, 0, 15, 7, 6, 6, 5};
  char* text = NULL;
  size_t n = 0;
  double avg = 0;
  datamunge_algorithms_ShannonFanoRun r;
  datamunge_algorithms_ShannonFanoCodecRun e, d;
  datamunge_algorithms_ShannonFanoOptions o = datamunge_algorithms_shannon_fano_default_options();
  CHECK_OK(datamunge_algorithms_shannon_fano_frequency_text(counts, sizeof counts / sizeof counts[0], 0, &text, &n));
  CHECK(n == 39 && text[0] == 'a' && text[38] == 'e');
  CHECK_OK(datamunge_algorithms_shannon_fano_build_trace(text, n, NULL, &r));
  CHECK(r.symbol_count == 5 && r.sorted_count == 5 && r.symbol_order[0] == 'a' && r.symbol_order[4] == 'e');
  CHECK(word_length(&r.code, 'a') == 2 && word_length(&r.code, 'b') == 2 && word_length(&r.code, 'e') == 3);
  CHECK(memcmp(r.code.chars + r.code.offsets['a'], "00", 2) == 0);
  CHECK(r.weighted_bits == 15 * 2 + 7 * 2 + 6 * 2 + 6 * 3 + 5 * 3 && r.split_count == 4);
  CHECK(r.splits[0].left == 22 && r.splits[0].right == 17 && r.splits[0].imbalance == 5);
  CHECK_NEAR(r.average_bits, 89.0 / 39.0, 1e-15);

  CHECK_OK(datamunge_algorithms_shannon_fano_encode_run(&r.code, "abe", 3, &o, 1, &e));
  CHECK(e.bit_count == 7 && e.word_count == 3);
  CHECK_OK(datamunge_algorithms_shannon_fano_decode_run(&r.code, e.bits, e.bit_count, 3, &o, 0, &d));
  CHECK(d.text_size == 3 && memcmp(d.text, "abe", 3) == 0);
  datamunge_algorithms_ShannonFanoCodecRun_free(&d);
  CHECK_STATUS(datamunge_algorithms_shannon_fano_decode_run(&r.code, "0x", 2, 1, &o, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Shannon-Fano: nonbinary payload");
  CHECK_STATUS(datamunge_algorithms_shannon_fano_encode_run(&r.code, "z", 1, &o, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_ShannonFanoCodecRun_free(&e);
  CHECK_OK(datamunge_algorithms_shannon_fano_average_bits(&r.code, text, n, &avg));
  CHECK_NEAR(avg, 89.0 / 39.0, 1e-15);
  datamunge_algorithms_ShannonFanoRun_free(&r);

  CHECK_OK(datamunge_algorithms_shannon_fano_build_run("zzz", 3, NULL, &r));
  CHECK(r.symbol_count == 1 && word_length(&r.code, 'z') == 1 && r.code.chars[r.code.offsets['z']] == '0');
  CHECK(r.entropy == 0 && r.average_bits == 1);
  datamunge_algorithms_ShannonFanoRun_free(&r);
  CHECK(strlen(datamunge_algorithms_shannon_fano_example_text()) == 85);
  o.max_bytes = 2;
  CHECK_STATUS(datamunge_algorithms_shannon_fano_build_run(text, n, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prefix codec: capacity/policy");
  datamunge_free(text);
  return check_finish();
}
