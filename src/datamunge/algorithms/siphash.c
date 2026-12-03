/** @file siphash.c
 *  @brief SipHash-2-4 reference ARX producer with round capture. */
#include <datamunge/algorithms/siphash.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static uint64_t load(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i);
  return v;
}

static uint64_t rotl64(uint64_t x, unsigned n) { return (x << n) | (x >> (64u - n)); }

static void sipround(uint64_t v[4]) {
  v[0] += v[1];
  v[1] = rotl64(v[1], 13);
  v[1] ^= v[0];
  v[0] = rotl64(v[0], 32);
  v[2] += v[3];
  v[3] = rotl64(v[3], 16);
  v[3] ^= v[2];
  v[0] += v[3];
  v[3] = rotl64(v[3], 21);
  v[3] ^= v[0];
  v[2] += v[1];
  v[1] = rotl64(v[1], 17);
  v[1] ^= v[2];
  v[2] = rotl64(v[2], 32);
}

static void stir(uint64_t v[4], datamunge_algorithms_SipHashRun* r, int capture, size_t block, bool final_round,
                 size_t index) {
  uint64_t before[4];
  memcpy(before, v, sizeof before);
  sipround(v);
  ++r->rounds;
  if (capture) {
    datamunge_algorithms_SipHashRound* rec = &r->history[r->history_size++];
    rec->block = block;
    rec->finalization = final_round;
    rec->round = index;
    memcpy(rec->before, before, sizeof before);
    memcpy(rec->after, v, sizeof rec->after);
  }
}

datamunge_status datamunge_algorithms_siphash24_run(const uint8_t key[16], datamunge_text message,
                                                    datamunge_algorithms_SipHashOptions o, int capture,
                                                    datamunge_algorithms_SipHashRun* r) {
  const size_t len = message.size;
  if (o.max_bytes && len > o.max_bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "siphash: bytes");
  const size_t blocks = len / 8 + 1;
  if (blocks > (SIZE_MAX - 4) / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "siphash: rounds capacity");
  const size_t rounds = 2 * blocks + 4;
  if (capture && ((o.max_round_records && rounds > o.max_round_records) ||
                  rounds > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_SipHashRound)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "siphash: history");
  memset(r, 0, sizeof *r);
  if (capture) {
    r->history = (datamunge_algorithms_SipHashRound*)datamunge_alloc(rounds * sizeof *r->history);
    if (!r->history) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  const uint64_t k0 = load(key), k1 = load(key + 8);
  uint64_t v[4] = {0x736f6d6570736575ULL ^ k0, 0x646f72616e646f6dULL ^ k1, 0x6c7967656e657261ULL ^ k0,
                   0x7465646279746573ULL ^ k1};
  const uint8_t* data = (const uint8_t*)message.data;
  for (size_t block = 0; block < blocks; ++block) {
    uint64_t m = 0;
    if (block + 1 < blocks)
      m = load(data + block * 8);
    else {
      m = (uint64_t)len << 56;
      for (size_t i = 0; i < len % 8; ++i) m |= (uint64_t)data[block * 8 + i] << (8 * i);
    }
    v[3] ^= m;
    stir(v, r, capture, block, false, 0);
    stir(v, r, capture, block, false, 1);
    v[0] ^= m;
    ++r->blocks;
  }
  v[2] ^= 0xff;
  for (size_t i = 0; i < 4; ++i) stir(v, r, capture, blocks - 1, true, i);
  r->hash = v[0] ^ v[1] ^ v[2] ^ v[3];
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SipHashRun_free(datamunge_algorithms_SipHashRun* run) {
  if (!run) return;
  datamunge_free(run->history);
  run->history = NULL;
  run->history_size = 0;
}

uint64_t datamunge_algorithms_siphash24(const uint8_t key[16], datamunge_text message) {
  datamunge_algorithms_SipHashOptions o = datamunge_algorithms_SipHashOptions_default();
  o.max_bytes = 0;
  datamunge_algorithms_SipHashRun r;
  (void)datamunge_algorithms_siphash24_run(key, message, o, 0, &r); /* cannot fail without capture */
  return r.hash;
}

void datamunge_algorithms_siphash_example_key(uint8_t key[16]) {
  for (size_t i = 0; i < 16; ++i) key[i] = (uint8_t)i;
}

datamunge_status datamunge_algorithms_siphash_example_message(size_t n, char* out) {
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "siphash: fixture bytes");
  for (size_t i = 0; i < n; ++i) out[i] = (char)(i % 256);
  return DATAMUNGE_OK;
}

static const char* const example_words[32] = {
    "the",  "quick", "brown", "fox",    "jumps",  "over",  "lazy",      "dog",    "hash", "table",   "flood",
    "attack", "bucket", "chain", "collision", "secret", "key", "siphash", "denial", "service", "alpha", "beta",
    "gamma", "delta", "one",   "two",    "three",  "four",  "five",      "six",    "seven", "eight"};

size_t datamunge_algorithms_siphash_example_word_count(void) { return 32; }

const char* datamunge_algorithms_siphash_example_word(size_t i) { return i < 32 ? example_words[i] : NULL; }

datamunge_status datamunge_algorithms_siphash_bucket_counts(const uint8_t key[16], const datamunge_text* messages,
                                                            size_t count, size_t buckets, size_t* counts) {
  if (!buckets) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "siphash: buckets");
  if (buckets > 1000000 || count > 1000000)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "siphash: bucket fixture count");
  for (size_t b = 0; b < buckets; ++b) counts[b] = 0;
  for (size_t i = 0; i < count; ++i) ++counts[datamunge_algorithms_siphash24(key, messages[i]) % buckets];
  return DATAMUNGE_OK;
}
