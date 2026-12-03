/** @file sha256_test.c
 *  @brief C tests for sha256.h (FIPS 180-4 example vectors). */
#include "../check.h"
#include <datamunge/algorithms/sha256.h>
#include <string.h>

typedef struct Reader {
  const char* data;
  size_t available;
  size_t calls;
} Reader;

static datamunge_status reader(void* user, size_t offset, char* buffer, size_t count) {
  Reader* r = (Reader*)user;
  ++r->calls;
  if (offset + count > r->available) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "short read");
  memcpy(buffer, r->data + offset, count);
  return DATAMUNGE_OK;
}

int main(void) {
  char hex[65];
  uint8_t d[32];
  datamunge_algorithms_SHA256Run r;
  datamunge_algorithms_HashAvalanche a;
  datamunge_algorithms_SHAOptions o = datamunge_algorithms_SHAOptions_default();
  const char* two = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  Reader rd;
  CHECK_OK(datamunge_algorithms_sha256_hex("abc", 3, hex));
  CHECK_STR(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK_OK(datamunge_algorithms_sha256_hex("", 0, hex));
  CHECK_STR(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  CHECK_OK(datamunge_algorithms_sha256_hex(two, 56, hex));
  CHECK_STR(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK_OK(datamunge_algorithms_sha256("abc", 3, d));
  CHECK(d[0] == 0xba && d[31] == 0xad);

  rd.data = two;
  rd.available = 56;
  rd.calls = 0;
  CHECK_OK(datamunge_algorithms_sha256_stream_hex(56, reader, &rd, hex));
  CHECK_STR(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  CHECK(rd.calls == 1);
  rd.available = 10;
  CHECK_STATUS(datamunge_algorithms_sha256_stream_hex(56, reader, &rd, hex), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "short read");

  CHECK_OK(datamunge_algorithms_sha256_run(two, 56, NULL, &r));
  CHECK(r.compression_blocks == 2 && r.padded_bytes == 128 && r.rounds == 128 && r.schedule_expansions == 96);
  CHECK_OK(datamunge_algorithms_sha256_trace("abc", 3, NULL, &r));
  CHECK(r.block_count == 1 && r.blocks[0].before[0] == 0x6a09e667u && r.blocks[0].schedule[0] == 0x61626380u);
  CHECK(r.blocks[0].rounds[63].index == 63 && r.blocks[0].after[0] == 0xba7816bfu);
  datamunge_algorithms_SHA256Run_free(&r);
  o.max_trace_entries = 1232;
  CHECK_STATUS(datamunge_algorithms_sha256_trace("abc", 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sha256: complete padding/capture policy");
  o = datamunge_algorithms_SHAOptions_default();
  o.max_bytes = 1;
  CHECK_STATUS(datamunge_algorithms_sha256_run("abc", 3, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sha256: complete input capacity/policy");

  CHECK_OK(datamunge_algorithms_sha256_avalanche("abc", 3, 0, NULL, &a));
  CHECK(a.changed_bits_size == 24 && a.histogram_size == 257 && a.hash_calls == 25);
  CHECK_STR(a.baseline_hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  CHECK(a.mean > 90 && a.mean < 170);
  datamunge_algorithms_HashAvalanche_free(&a);
  CHECK_OK(datamunge_algorithms_sha256_avalanche("", 0, 0, NULL, &a));
  CHECK(a.changed_bits_size == 0 && a.mean == 0 && a.hash_calls == 1);
  datamunge_algorithms_HashAvalanche_free(&a);
  return check_finish();
}
