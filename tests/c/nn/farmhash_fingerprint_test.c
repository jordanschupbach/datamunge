/** @file farmhash_fingerprint_test.c
 *  @brief Check the stable fingerprint across all length paths and unaligned buffers. */
#include <datamunge/nn/detail/farmhash_fingerprint.h>
#include "../check.h"

int main(void) {
  const struct {
    size_t length;
    uint64_t fingerprint;
  } examples[] = {
      {0, UINT64_C(0x9ae16a3b2f90404f)},
      {1, UINT64_C(0x5c8d760679e190be)},
      {3, UINT64_C(0x71d482820d890b2c)},
      {4, UINT64_C(0x4729dcb8babc8407)},
      {7, UINT64_C(0x8242cab211c30aa2)},
      {8, UINT64_C(0xeeb431ed65ec066a)},
      {15, UINT64_C(0x9eff640138481a3d)},
      {16, UINT64_C(0xf2bf61d9b8d9b546)},
      {17, UINT64_C(0xf365c53caa729f56)},
      {31, UINT64_C(0x06638653398b6e8b)},
      {32, UINT64_C(0x5e53006637697bd0)},
      {33, UINT64_C(0x2f93dc9ced85713b)},
      {63, UINT64_C(0xf5a78f50f5f6c682)},
      {64, UINT64_C(0xc3a5cc87fe7662ad)},
      {65, UINT64_C(0x7ce75c449612bea7)},
      {127, UINT64_C(0x4761e51e8822d407)},
      {128, UINT64_C(0x4846d669da653b53)},
      {129, UINT64_C(0x8a821ac26220cef0)},
  };
  CHECK(datamunge_nn_farmhash_fingerprint64(NULL, 0) == examples[0].fingerprint);
  _Alignas(uint64_t) unsigned char storage[130];
  unsigned char* bytes = storage + 1;
  for (size_t i = 0; i < 129; ++i)
    bytes[i] = (unsigned char)(i * 29 + 192);
  for (size_t i = 0; i < sizeof examples / sizeof examples[0]; ++i)
    CHECK(datamunge_nn_farmhash_fingerprint64((const char*)bytes, examples[i].length) ==
          examples[i].fingerprint);
  return check_finish();
}
