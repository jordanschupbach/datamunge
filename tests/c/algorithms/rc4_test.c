/** @file rc4_test.c
 *  @brief The C RC4 API: classic vectors, KSA records, traces, bias study and error codes. */
#include <datamunge/algorithms/rc4.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

static int encrypts_to(const char* key, const char* plain, const unsigned char* expected) {
  char out[64];
  const size_t n = strlen(plain);
  if (datamunge_algorithms_rc4_encrypt(datamunge_text_of(key), datamunge_text_of(plain), out) != DATAMUNGE_OK) return 0;
  return memcmp(out, expected, n) == 0;
}

int main(void) {
  /* Classic vectors. */
  static const unsigned char v1[] = {0xBB, 0xF3, 0x16, 0xE8, 0xD9, 0x40, 0xAF, 0x0A, 0xD3};
  static const unsigned char v2[] = {0x10, 0x21, 0xBF, 0x04, 0x20};
  static const unsigned char v3[] = {0x45, 0xA0, 0x1F, 0x64, 0x5F, 0xC3, 0x5B, 0x38, 0x35, 0x52, 0x54, 0x4B, 0x9B, 0xF5};
  CHECK(encrypts_to("Key", "Plaintext", v1));
  CHECK(encrypts_to("Wiki", "pedia", v2));
  CHECK(encrypts_to("Secret", "Attack at dawn", v3));

  /* Keystream "Key" starts with eb 9f 77 81. */
  uint8_t ks[4];
  CHECK_OK(datamunge_algorithms_rc4_keystream(datamunge_text_of("Key"), 4, ks));
  CHECK(ks[0] == 0xeb && ks[1] == 0x9f && ks[2] == 0x77 && ks[3] == 0x81);

  /* Encryption is an involution. */
  char round[9], back[9];
  CHECK_OK(datamunge_algorithms_rc4_encrypt(datamunge_text_of("Key"), datamunge_text_n("Plaintext", 9), round));
  CHECK_OK(datamunge_algorithms_rc4_encrypt(datamunge_text_of("Key"), datamunge_text_n(round, 9), back));
  CHECK(memcmp(back, "Plaintext", 9) == 0);

  /* Stream object, KSA records and state. */
  datamunge_algorithms_Rc4 s;
  datamunge_algorithms_Rc4KsaStep rec[256];
  CHECK_OK(datamunge_algorithms_Rc4_init(&s, datamunge_text_of("Key"), rec));
  CHECK(rec[0].i == 0 && rec[255].i == 255);
  CHECK(rec[0].j_before == 0 && rec[0].j_after == (uint8_t)('K'));
  CHECK(rec[1].key_byte == 'e');
  datamunge_algorithms_Rc4State st = datamunge_algorithms_Rc4_state(&s);
  CHECK(st.i == 0 && st.j == 0);
  unsigned seen[256] = {0};
  for (int i = 0; i < 256; ++i) ++seen[st.permutation[i]];
  int perm = 1;
  for (int i = 0; i < 256; ++i) perm &= seen[i] == 1;
  CHECK(perm);
  datamunge_algorithms_Rc4Step step = datamunge_algorithms_Rc4_next_step(&s);
  CHECK(step.i_before == 0 && step.i_after == 1 && step.output == 0xeb);
  CHECK(datamunge_algorithms_Rc4_next(&s) == 0x9f);

  /* Trace. */
  datamunge_algorithms_Rc4Trace t;
  CHECK_OK(datamunge_algorithms_rc4_trace(datamunge_text_of("Key"), 4, datamunge_algorithms_Rc4Options_default(), &t));
  CHECK(t.size == 4 && t.bytes[0] == 0xeb && t.bytes[3] == 0x81);
  CHECK(t.steps[3].output == 0x81 && t.final_state.i == 4);
  CHECK(memcmp(t.scheduled.permutation, st.permutation, 256) == 0);
  datamunge_algorithms_Rc4Trace_free(&t);
  datamunge_algorithms_Rc4Trace_free(NULL);
  CHECK_OK(datamunge_algorithms_rc4_trace(datamunge_text_of("Key"), 0, datamunge_algorithms_Rc4Options_default(), &t));
  CHECK(t.size == 0 && t.steps == NULL);
  datamunge_algorithms_Rc4Trace_free(&t);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_Rc4_init(&s, datamunge_text_n(NULL, 0), NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "RC4: key must be nonempty");
  CHECK_STATUS(datamunge_algorithms_rc4_keystream(datamunge_text_of("k"), 1000001, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RC4: default output policy");
  datamunge_algorithms_Rc4Options o = {10, 0};
  CHECK_STATUS(datamunge_algorithms_rc4_trace(datamunge_text_of("k"), 11, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RC4: output/history policy");
  o.max_bytes = 0;
  o.max_trace_entries = 780;
  CHECK_STATUS(datamunge_algorithms_rc4_trace(datamunge_text_of("k"), 9, o, &t), DATAMUNGE_LENGTH_ERROR);

  /* Bias study. */
  datamunge_algorithms_Rc4BiasStudy b;
  CHECK_OK(datamunge_algorithms_rc4_second_byte_study(2000, 1000000, &b));
  size_t total = 0, gtotal = 0;
  for (int i = 0; i < 256; ++i) total += b.counts[i];
  for (int i = 0; i < 16; ++i) gtotal += b.groups[i];
  CHECK(total == 2000 && gtotal == 2000 && b.keys == 2000);
  CHECK(b.unique_keys <= 2000 && b.unique_keys > 1900);
  CHECK(b.counts[0] > 2000 / 256); /* the Mantin-Shamir second-byte bias */
  CHECK_OK(datamunge_algorithms_rc4_second_byte_study(0, 0, &b));
  CHECK(b.keys == 0 && b.unique_keys == 0);
  CHECK_STATUS(datamunge_algorithms_rc4_second_byte_study(11, 10, &b), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RC4 bias: key policy");
  return check_finish();
}
