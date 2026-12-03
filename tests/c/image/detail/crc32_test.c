/** @file crc32_test.c
 *  @brief C tests for datamunge/image/detail/crc32.h. */
#include <datamunge/image/detail/crc32.h>

#include "../../check.h"

int main(void) {
  const unsigned char check[] = "123456789";
  CHECK(datamunge_image_crc32_update(0, check, 9) == 0xCBF43926u); /* the standard check value */
  CHECK(datamunge_image_crc32_update(0, NULL, 0) == 0u);
  /* Incremental update equals the one-shot checksum. */
  const uint32_t part = datamunge_image_crc32_update(0, check, 4);
  CHECK(datamunge_image_crc32_update(part, check + 4, 5) == 0xCBF43926u);
  const unsigned char iend[] = "IEND";
  CHECK(datamunge_image_crc32_update(0, iend, 4) == 0xAE426082u); /* PNG IEND chunk CRC */
  const uint32_t* t = datamunge_image_crc32_table();
  CHECK(t[0] == 0u && t[1] == 0x77073096u && t[128] == 0xEDB88320u && t[255] == 0x2D02EF8Du);
  return check_finish();
}
