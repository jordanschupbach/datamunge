/** @file cad_deflate_test.c
 *  @brief Verifies the fixed encoder bytes, streaming decode boundaries and legacy CAD framing.
 */
#include "../../../src/datamunge/cad/detail/deflate.h"
#include <datamunge/base/alloc.h>
#include <datamunge/image/detail/crc32.h>

#include "../check.h"

/** @brief Compares a decoded or encoded buffer and releases its storage. */
static void expect_bytes(datamunge_cad_DeflateBuffer buffer, const unsigned char* expected, size_t size) {
  CHECK(buffer.size == size);
  if (buffer.size == size && size) CHECK(buffer.data && memcmp(buffer.data, expected, size) == 0);
  datamunge_free(buffer.data);
}

/** @brief Checks the maximum backward distance and reuse of the hash-chain ring slots. */
static void check_window(void) {
  enum { window = 32768 };
  unsigned char data[2 * window + 35];
  uint32_t state = UINT32_C(0x1247cafe);
  for (size_t i = 0; i < window; ++i) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    data[i] = (unsigned char)state;
  }
  for (size_t i = window; i < sizeof(data); ++i) data[i] = data[i - window];
  datamunge_cad_DeflateBuffer encoded;
  const datamunge_status status = datamunge_cad_deflate_raw(data, sizeof(data), &encoded);
  CHECK_STATUS(status, DATAMUNGE_OK);
  if (status != DATAMUNGE_OK) return;
  /* Check the fixed stream emitted by the previous C++ encoder. */
  CHECK(encoded.size == 34976);
  CHECK(datamunge_image_crc32_update(0, encoded.data, encoded.size) == UINT32_C(0xf17c6cb4));
  datamunge_cad_DeflateBuffer unpacked;
  CHECK_OK(datamunge_cad_inflate_raw(encoded.data, encoded.size, sizeof(data), &unpacked, NULL));
  expect_bytes(unpacked, data, sizeof(data));
  datamunge_free(encoded.data);
}

int main(void) {
  const unsigned char hello[] = "hello";
  const unsigned char raw[] = {0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00};
  const unsigned char framed[] = {0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15, 0x99};
  const unsigned char empty[] = {0x03, 0x00};
  datamunge_cad_DeflateBuffer buffer;
  size_t consumed;
  CHECK_OK(datamunge_cad_deflate_raw(hello, sizeof(hello) - 1, &buffer));
  expect_bytes(buffer, raw, sizeof(raw));
  CHECK_OK(datamunge_cad_deflate_zlib(hello, sizeof(hello) - 1, &buffer));
  expect_bytes(buffer, framed, sizeof(framed) - 1);
  CHECK_OK(datamunge_cad_deflate_raw(NULL, 0, &buffer));
  expect_bytes(buffer, empty, sizeof(empty));
  CHECK_OK(datamunge_cad_inflate_raw(empty, sizeof(empty), 0, &buffer, &consumed));
  expect_bytes(buffer, NULL, 0);
  CHECK(consumed == sizeof(empty));
  CHECK_OK(datamunge_cad_inflate_raw(framed + 2, sizeof(framed) - 2, 10, &buffer, &consumed));
  CHECK(consumed == sizeof(raw));
  expect_bytes(buffer, hello, sizeof(hello) - 1);
  CHECK_STATUS(datamunge_cad_inflate_raw(raw, sizeof(raw), 3, &buffer, &consumed), DATAMUNGE_LENGTH_ERROR);
  CHECK(consumed == 0);
  expect_bytes(buffer, hello, 3);
  CHECK_OK(datamunge_cad_inflate_zlib(framed, sizeof(framed), 5, &buffer));
  expect_bytes(buffer, hello, sizeof(hello) - 1);
  CHECK_OK(datamunge_cad_inflate_zlib(framed, 10, 5, &buffer));
  expect_bytes(buffer, hello, sizeof(hello) - 1);
  unsigned char tampered[sizeof(framed)];
  memcpy(tampered, framed, sizeof(framed));
  tampered[12] = 0;
  CHECK_STATUS(datamunge_cad_inflate_zlib(tampered, sizeof(tampered), 5, &buffer), DATAMUNGE_RUNTIME_ERROR);
  expect_bytes(buffer, hello, sizeof(hello) - 1);
  tampered[1] |= 0x20;
  CHECK_STATUS(datamunge_cad_inflate_zlib(tampered, sizeof(tampered), 5, &buffer), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(buffer.size == 0 && buffer.data == NULL);

  const unsigned char stored[] = {1, 4, 0, 0xfb, 0xff, 1, 2};
  const unsigned char padding[] = {0, 0, 0, 0};
  CHECK_STATUS(datamunge_cad_inflate_raw(stored, sizeof(stored), 10, &buffer, &consumed), DATAMUNGE_RUNTIME_ERROR);
  CHECK(consumed == 0);
  expect_bytes(buffer, padding, sizeof(padding));

  /* Three length-one codes cannot fit in a binary Huffman alphabet. */
  const unsigned char oversubscribed[] = {0x05, 0x00, 0x92, 0x00};
  CHECK_STATUS(datamunge_cad_inflate_raw(oversubscribed, sizeof(oversubscribed), 5, &buffer, &consumed),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(consumed == 0);
  expect_bytes(buffer, NULL, 0);

  /* Dynamic block from zlib level 9. */
  const unsigned char dynamic[] = {
    0xed, 0xc8, 0xb1, 0x09, 0x00, 0x20, 0x0c, 0x00, 0xb0, 0x62, 0x41, 0x2d, 0xc5, 0xc5, 0xff, 0x8f,
    0xf5, 0x09, 0xc7, 0x64, 0x4c, 0xec, 0xdb, 0x33, 0x47, 0xce, 0xbe, 0x3b, 0x4e, 0xad, 0x55, 0x27,
    0x94, 0x52, 0x4a, 0x29, 0xa5, 0x94, 0x52, 0x4a, 0x29, 0xa5, 0x94, 0x52, 0x7f, 0xeb, 0x01
  };
  unsigned char expected[5000];
  for (size_t i = 0; i < sizeof(expected); ++i) expected[i] = (unsigned char)((i * i + i * 7) % 19);
  CHECK_OK(datamunge_cad_inflate_raw(dynamic, sizeof(dynamic), sizeof(expected), &buffer, &consumed));
  CHECK(consumed == sizeof(dynamic));
  expect_bytes(buffer, expected, sizeof(expected));
  check_window();
  return check_finish();
}
