#include "../check.h"
#include "../../../src/datamunge/cad/detail/zstd_decode.h"

#include <datamunge/base/alloc.h>

static const unsigned char raw[] = {0x28, 0xb5, 0x2f, 0xfd, 0x20, 3, 0x19, 0, 0, 'a', 'b', 'c'};
static const unsigned char rle[] = {0x28, 0xb5, 0x2f, 0xfd, 0x20, 11, 0x5b, 0, 0, '*'};
static const unsigned char skippable[] = {0x53, 0x2a, 0x4d, 0x18, 3, 0, 0, 0, 'x', 'y', 'z'};
/* The reference zstd CLI encoded 85 copies of "abc" with checksum enabled. */
static const unsigned char compressed[] = {
    0x28, 0xb5, 0x2f, 0xfd, 0x04, 0x58, 0x55, 0x00, 0x00, 0x18, 0x61, 0x62,
    0x63, 0x01, 0x00, 0x79, 0x29, 0x37, 0x04, 0xb8, 0xc2, 0x64, 0x3a,
};

typedef struct fixed_storage {
  unsigned char data[128];
  size_t calls;
} fixed_storage;

static datamunge_status grow_fixed(void* context, size_t capacity, unsigned char** out) {
  fixed_storage* storage = context;
  ++storage->calls;
  if (capacity > sizeof(storage->data)) return DATAMUNGE_NO_MEMORY;
  *out = storage->data;
  return DATAMUNGE_OK;
}

int main(void) {
  CHECK(datamunge_cad_zstd_xxh64(NULL, 0, 0) == UINT64_C(0xef46db3751d8e999));
  CHECK(datamunge_cad_zstd_xxh64((const unsigned char*)"abc", 3, 0) == UINT64_C(0x44bc2cf5ad770999));
  CHECK(datamunge_cad_zstd_matches(raw, 4));
  CHECK(datamunge_cad_zstd_matches(skippable, 4));
  CHECK(!datamunge_cad_zstd_matches(raw, 3));
  CHECK(!datamunge_cad_zstd_matches((const unsigned char*)"BLENDER", 7));

  datamunge_cad_ZstdBuffer out = {0};
  unsigned char frames[sizeof(raw) + sizeof(skippable) + sizeof(rle) + sizeof(compressed)];
  size_t pos = 0;
  memcpy(frames + pos, raw, sizeof(raw));
  pos += sizeof(raw);
  memcpy(frames + pos, skippable, sizeof(skippable));
  pos += sizeof(skippable);
  memcpy(frames + pos, rle, sizeof(rle));
  pos += sizeof(rle);
  memcpy(frames + pos, compressed, sizeof(compressed));
  CHECK_OK(datamunge_cad_zstd_decompress(frames, sizeof(frames), 269, &out));
  CHECK(out.size == 269);
  CHECK(out.data && memcmp(out.data, "abc***********", 14) == 0);
  if (out.size == 269) {
    for (size_t i = 14; i < out.size; ++i) CHECK(out.data[i] == (unsigned char)"abc"[(i - 14) % 3]);
  }
  CHECK(out.capacity == 269);
  CHECK_STATUS(datamunge_cad_zstd_decompress(raw, sizeof(raw), 271, &out), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "zstd: output exceeds size limit");
  CHECK(out.size == 269);
  CHECK_OK(datamunge_cad_zstd_decompress(raw, sizeof(raw), 272, &out));
  CHECK(out.size == 272 && memcmp(out.data + 269, "abc", 3) == 0);
  datamunge_free(out.data);

  frames[sizeof(frames) - 1] ^= 1;
  out = (datamunge_cad_ZstdBuffer){0};
  CHECK_STATUS(datamunge_cad_zstd_decompress(frames, sizeof(frames), 0, &out), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zstd: content checksum mismatch");
  CHECK(out.size == 269);
  datamunge_free(out.data);

  fixed_storage fixed = {{0}, 0};
  out = (datamunge_cad_ZstdBuffer){0};
  CHECK_STATUS(datamunge_cad_zstd_decompress_into(frames, sizeof(frames), 0, &out, grow_fixed, &fixed),
               DATAMUNGE_NO_MEMORY);
  /* The completed raw and RLE blocks survive a failed capacity increase. */
  CHECK(out.size == 14 && memcmp(fixed.data, "abc***********", 14) == 0);
  CHECK(fixed.calls == 2);
  CHECK_STATUS(datamunge_cad_zstd_decompress_into(raw, sizeof(raw), 0, &out, NULL, NULL),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(out.size == 14);

  /* A content-size declaration alone must not request output storage. */
  const unsigned char header_only[] = {0x28, 0xb5, 0x2f, 0xfd, 0xa0, 0, 0, 0, 0x20};
  fixed.calls = 0;
  out = (datamunge_cad_ZstdBuffer){0};
  CHECK_STATUS(datamunge_cad_zstd_decompress_into(header_only, sizeof(header_only), 0, &out, grow_fixed, &fixed),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zstd: truncated block header");
  CHECK(out.size == 0 && fixed.calls == 0);

  out = (datamunge_cad_ZstdBuffer){0};
  CHECK_STATUS(datamunge_cad_zstd_decompress(raw, sizeof(raw) - 1, 0, &out), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zstd: truncated raw block");
  CHECK(out.data == NULL && out.size == 0);
  CHECK_STATUS(datamunge_cad_zstd_decompress(NULL, 0, 0, &out), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "zstd: empty input");
  return check_finish();
}
