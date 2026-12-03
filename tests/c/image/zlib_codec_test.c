/** @file zlib_codec_test.c
 *  @brief C tests for image/zlib_codec.h: known streams, round trips at every level, and the
 *         error categories and messages. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/zlib_codec.h>
#include <stdint.h>
#include <string.h>

/** @brief Compresses @p in at @p level (zlib or raw), decompresses it both ways and compares. */
static void round_trip(const unsigned char* in, size_t n, int level) {
  unsigned char* z = NULL;
  unsigned char* d = NULL;
  unsigned char* back = NULL;
  size_t         zn = 0, dn = 0, bn = 0;
  unsigned char* sized = (unsigned char*)datamunge_alloc(n);
  CHECK_OK(datamunge_image_zlib_compress(in, n, level, &z, &zn));
  CHECK_OK(datamunge_image_deflate_compress(in, n, level, &d, &dn));
  CHECK(z != NULL && d != NULL);
  if (z && d && sized) {
    CHECK(zn == dn + 6);
    CHECK(z[0] == 0x78 && ((unsigned)z[0] << 8 | z[1]) % 31 == 0);
    CHECK(memcmp(z + 2, d, dn) == 0); /* the zlib payload is the raw stream */
    CHECK_OK(datamunge_image_zlib_decompress(z, zn, sized, n));
    CHECK(n == 0 || memcmp(sized, in, n) == 0);
    CHECK_OK(datamunge_image_deflate_decompress_limited(d, dn, DATAMUNGE_IMAGE_DEFAULT_MAX_INFLATE_OUTPUT, &back, &bn));
    CHECK(bn == n && back != NULL && (n == 0 || memcmp(back, in, n) == 0));
  }
  datamunge_free(z);
  datamunge_free(d);
  datamunge_free(back);
  datamunge_free(sized);
}

int main(void) {
  static const unsigned char hello_z[] = {0x78, 0x9c, 0xcb, 0x48, 0xcd, 0xc9, 0xc9, 0x07, 0x00, 0x06, 0x2c, 0x02, 0x15};
  static const unsigned char abc_z[]   = {0x78, 0xda, 0x4b, 0x4c, 0x4a, 0x4e, 0xc4, 0x86, 0x00, 0x72, 0xe0, 0x09, 0x31};
  static const unsigned char empty_stored[] = {0x78, 0x01, 0x01, 0x00, 0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01};
  static unsigned char big[200000];
  unsigned char  buf[64], bad[sizeof hello_z];
  unsigned char* out = NULL;
  size_t         n = 0, i;
  int            level;
  uint32_t       x = 12345;

  /* Streams of another encoder (zlib 1.x). */
  CHECK_OK(datamunge_image_zlib_decompress(hello_z, sizeof hello_z, buf, 5));
  CHECK(memcmp(buf, "hello", 5) == 0);
  CHECK_OK(datamunge_image_zlib_decompress(abc_z, sizeof abc_z, buf, 24));
  CHECK(memcmp(buf, "abcabcabcabcabcabcabcabc", 24) == 0);
  CHECK_OK(datamunge_image_zlib_decompress_limited(abc_z, sizeof abc_z, 100, &out, &n));
  CHECK(n == 24 && out && memcmp(out, "abcabcabcabcabcabcabcabc", 24) == 0);
  datamunge_free(out);
  out = NULL;

  /* Level 0 of the empty input: one final empty stored block. */
  CHECK_OK(datamunge_image_zlib_compress(NULL, 0, 0, &out, &n));
  CHECK(n == sizeof empty_stored && out && memcmp(out, empty_stored, n) == 0);
  datamunge_free(out);
  out = NULL;
  /* Level -1 is level 6 (FLG 0x9C). */
  CHECK_OK(datamunge_image_zlib_compress((const unsigned char*)"hello", 5, -1, &out, &n));
  CHECK(n >= 2 && out && out[1] == 0x9C);
  datamunge_free(out);
  out = NULL;

  /* Round trips: empty, tiny, text-like, random and run-heavy data at every level. */
  for (i = 0; i < sizeof big; ++i) {
    x = x * 1103515245u + 12345u;
    big[i] = i < 70000 ? (unsigned char)("datamunge "[i % 10]) : i < 140000 ? (unsigned char)(x >> 24) : (unsigned char)((i / 300) & 3);
  }
  for (level = -1; level <= 9; ++level) {
    round_trip(NULL, 0, level);
    round_trip(big, 1, level);
    round_trip(big, 5000, level);
    round_trip(big, sizeof big, level);
  }

  /* Repetitive input compresses well at level 6. */
  CHECK_OK(datamunge_image_deflate_compress(big, 70000, 6, &out, &n));
  CHECK(n < 1000);
  datamunge_free(out);
  out = NULL;

  /* Errors. */
  CHECK_STATUS(datamunge_image_zlib_compress(big, 10, 10, &out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zlib_compress: level must be in -1..9");
  CHECK_STATUS(datamunge_image_deflate_compress(big, 10, -2, &out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(out == NULL);
  CHECK_STATUS(datamunge_image_zlib_decompress(hello_z, 5, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: input too short to be a valid zlib stream");
  memcpy(bad, hello_z, sizeof bad);
  bad[0] = 0x79;
  CHECK_STATUS(datamunge_image_zlib_decompress(bad, sizeof bad, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: unsupported compression method (only DEFLATE/method 8 is supported)");
  memcpy(bad, hello_z, sizeof bad);
  bad[1] = 0x9d;
  CHECK_STATUS(datamunge_image_zlib_decompress(bad, sizeof bad, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: invalid zlib header checksum");
  memcpy(bad, hello_z, sizeof bad);
  bad[1] = 0xbb; /* FDICT set, (0x78bb % 31) == 0 */
  CHECK_STATUS(datamunge_image_zlib_decompress(bad, sizeof bad, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: preset dictionaries are not supported");
  memcpy(bad, hello_z, sizeof bad);
  bad[sizeof bad - 1] ^= 1;
  CHECK_STATUS(datamunge_image_zlib_decompress(bad, sizeof bad, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: Adler-32 checksum mismatch (corrupt data)");
  CHECK_STATUS(datamunge_image_zlib_decompress(hello_z, sizeof hello_z, buf, 6), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "deflate_decompress: decompressed size does not match the expected size");
  CHECK_STATUS(datamunge_image_zlib_decompress(hello_z, sizeof hello_z, buf, 4), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "deflate_decompress: decompressed size does not match the expected size");
  CHECK_STATUS(datamunge_image_zlib_decompress_limited(hello_z, sizeof hello_z, 4, &out, &n), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "deflate_decompress: decompressed output exceeds max_output");
  CHECK(out == NULL);
  CHECK_STATUS(datamunge_image_deflate_decompress(hello_z + 2, 3, buf, 5), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zlib_decompress: unexpected end of compressed data");
  {
    static const unsigned char reserved[] = {0x07};          /* final, BTYPE 3 */
    static const unsigned char nlen[]     = {0x01, 0x05, 0x00, 0x00, 0x00}; /* LEN 5, NLEN 0 */
    static const unsigned char before[]   = {0x03, 0x02, 0x00}; /* fixed block, match at offset 0 */
    CHECK_STATUS(datamunge_image_deflate_decompress(reserved, 1, buf, 0), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "deflate_decompress: reserved (invalid) block type");
    CHECK_STATUS(datamunge_image_deflate_decompress(nlen, sizeof nlen, buf, 5), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "zlib_decompress: corrupt stored block (LEN/NLEN mismatch)");
    CHECK_STATUS(datamunge_image_deflate_decompress(before, sizeof before, buf, 3), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "zlib_decompress: back-reference points before the start of the output");
  }
  return check_finish();
}
