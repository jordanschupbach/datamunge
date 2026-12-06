/** @file sha256.c
 *  @brief Checked FIPS 180-4 SHA-256 producer with optional state capture (sha256.h). */
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/algorithms/sha256.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_SHA256Run Run;
typedef datamunge_algorithms_SHAOptions Options;

/* libstdc++ std::string::max_size(): (PTRDIFF_MAX - 1) / 2. */
#define STRING_MAX (((size_t)PTRDIFF_MAX - 1) / 2)

static const uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

static uint32_t rotr(uint32_t x, int c) { return (x >> c) | (x << (32 - c)); }

static void set8(uint32_t* d, uint32_t a, uint32_t b, uint32_t c, uint32_t dd, uint32_t e, uint32_t f, uint32_t g,
                 uint32_t h) {
  d[0] = a;
  d[1] = b;
  d[2] = c;
  d[3] = dd;
  d[4] = e;
  d[5] = f;
  d[6] = g;
  d[7] = h;
}

static datamunge_status read_memory(void* user, size_t offset, char* buffer, size_t count) {
  memcpy(buffer, (const char*)user + offset, count);
  return DATAMUNGE_OK;
}

static datamunge_status produce(size_t n, datamunge_algorithms_SHA256Read read, void* user, const Options* options,
                                int capture, Run* out) {
  const size_t max = SIZE_MAX;
  size_t blocks, padded, off;
  uint64_t bit_len;
  uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
  int w_, i;
  memset(out, 0, sizeof(*out));
  if ((options->max_bytes && n > options->max_bytes) || (uint64_t)n > UINT64_MAX / 8 || n > max - 72)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha256: complete input capacity/policy");
  blocks = n / 64 + 1 + (n % 64 >= 56);
  if (blocks > max / 1233) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha256: work/capture capacity");
  padded = 64 * blocks;
  if (padded > STRING_MAX || (capture && options->max_trace_entries && blocks * 1233 > options->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha256: complete padding/capture policy");
  if (capture) {
    out->blocks = (datamunge_algorithms_SHA256Block*)datamunge_alloc(blocks * sizeof(datamunge_algorithms_SHA256Block));
    if (!out->blocks) return datamunge_error(DATAMUNGE_NO_MEMORY, "sha256: out of memory");
  }
  bit_len = (uint64_t)n * 8u;
  out->message_bytes = n;
  out->padded_bytes = padded;
  for (off = 0; off < padded; off += 64) {
    char bytes[64];
    uint32_t w[64], a, b, c, d, e, f, g, hh;
    memset(bytes, 0, sizeof bytes);
    if (off < n) DATAMUNGE_TRY(read(user, off, bytes, n - off < 64 ? n - off : 64));
    if (off <= n && n - off < 64) bytes[n - off] = (char)(unsigned char)0x80;
    if (padded - off == 64)
      for (i = 0; i < 8; ++i) bytes[63 - i] = (char)((bit_len >> (8 * i)) & 0xFF);
    ++out->compression_blocks;
    for (i = 0; i < 16; ++i)
      w[i] = ((uint32_t)(uint8_t)bytes[4 * i] << 24) | ((uint32_t)(uint8_t)bytes[4 * i + 1] << 16) |
             ((uint32_t)(uint8_t)bytes[4 * i + 2] << 8) | (uint32_t)(uint8_t)bytes[4 * i + 3];
    for (i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
      ++out->schedule_expansions;
    }
    if (capture) {
      datamunge_algorithms_SHA256Block* blk = &out->blocks[out->block_count];
      blk->offset = off;
      memcpy(blk->schedule, w, sizeof w);
      memcpy(blk->before, h, sizeof h);
    }
    a = h[0];
    b = h[1];
    c = h[2];
    d = h[3];
    e = h[4];
    f = h[5];
    g = h[6];
    hh = h[7];
    for (i = 0; i < 64; ++i) {
      uint32_t S1, ch, t1, S0, maj, t2;
      ++out->rounds;
      if (capture) {
        datamunge_algorithms_SHA256Round* r = &out->blocks[out->block_count].rounds[i];
        r->index = (size_t)i;
        r->word = w[i];
        set8(r->before, a, b, c, d, e, f, g, hh);
      }
      S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      ch = (e & f) ^ (~e & g);
      t1 = hh + S1 + ch + K[i] + w[i];
      S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      maj = (a & b) ^ (a & c) ^ (b & c);
      t2 = S0 + maj;
      hh = g;
      g = f;
      f = e;
      e = d + t1;
      d = c;
      c = b;
      b = a;
      a = t1 + t2;
      if (capture) set8(out->blocks[out->block_count].rounds[i].after, a, b, c, d, e, f, g, hh);
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
    if (capture) memcpy(out->blocks[out->block_count++].after, h, sizeof h);
  }
  for (w_ = 0; w_ < 8; ++w_)
    for (i = 0; i < 4; ++i) out->digest[4 * w_ + i] = (uint8_t)((h[w_] >> (24 - 8 * i)) & 0xFF);
  return DATAMUNGE_OK;
}

static const Options* or_default(const Options* o, Options* storage) {
  if (o) return o;
  *storage = datamunge_algorithms_SHAOptions_default();
  return storage;
}

datamunge_status datamunge_algorithms_sha256_run(const char* m, size_t size, const Options* o, Run* out) {
  Options d;
  const datamunge_status st = produce(size, read_memory, (void*)(uintptr_t)m, or_default(o, &d), 0, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SHA256Run_free(out);
  return st;
}

datamunge_status datamunge_algorithms_sha256_trace(const char* m, size_t size, const Options* o, Run* out) {
  Options d;
  const datamunge_status st = produce(size, read_memory, (void*)(uintptr_t)m, or_default(o, &d), 1, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SHA256Run_free(out);
  return st;
}

void datamunge_algorithms_SHA256Run_free(Run* run) {
  if (!run) return;
  datamunge_free(run->blocks);
  run->blocks = NULL;
  run->block_count = 0;
}

datamunge_status datamunge_algorithms_sha256(const char* m, size_t size,
                                             uint8_t out[DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE]) {
  Options o = datamunge_algorithms_SHAOptions_default();
  Run r;
  o.max_bytes = 0;
  DATAMUNGE_TRY(datamunge_algorithms_sha256_run(m, size, &o, &r));
  memcpy(out, r.digest, sizeof r.digest);
  return DATAMUNGE_OK;
}

static void hex(const uint8_t* digest, char out[65]) {
  datamunge_text t;
  t.data = (const char*)digest;
  t.size = DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE;
  datamunge_algorithms_to_hex_into(t, out);
  out[64] = 0;
}

datamunge_status datamunge_algorithms_sha256_hex(const char* m, size_t size, char out[65]) {
  uint8_t digest[DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE];
  DATAMUNGE_TRY(datamunge_algorithms_sha256(m, size, digest));
  hex(digest, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sha256_stream_hex(size_t bytes, datamunge_algorithms_SHA256Read read,
                                                        void* user, char out[65]) {
  Options o = datamunge_algorithms_SHAOptions_default();
  Run r;
  o.max_bytes = 0;
  DATAMUNGE_TRY(produce(bytes, read, user, &o, 0, &r));
  hex(r.digest, out);
  return DATAMUNGE_OK;
}

static unsigned popcount8(unsigned x) {
  unsigned c = 0;
  while (x) {
    c += x & 1u;
    x >>= 1;
  }
  return c;
}

datamunge_status datamunge_algorithms_sha256_avalanche(const char* m, size_t size, size_t cap, const Options* o,
                                                       datamunge_algorithms_HashAvalanche* out) {
  const size_t max = SIZE_MAX;
  size_t bits, blocks, bit, j;
  Options d;
  Run baseline, result;
  char* variant = NULL;
  long double sum = 0;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  o = or_default(o, &d);
  if (size > max / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "avalanche: bit count capacity");
  bits = size * 8;
  if ((cap && bits > cap) || bits == max) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "avalanche: complete flip policy");
  blocks = size / 64 + 1 + (size % 64 >= 56);
  if (blocks && bits + 1 > max / blocks)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "avalanche: cumulative block count capacity");
  out->histogram = (size_t*)datamunge_alloc(257 * sizeof(size_t));
  if (!out->histogram) return datamunge_error(DATAMUNGE_NO_MEMORY, "avalanche: out of memory");
  memset(out->histogram, 0, 257 * sizeof(size_t));
  out->histogram_size = 257;
  st = datamunge_algorithms_sha256_run(m, size, o, &baseline);
  if (st != DATAMUNGE_OK) goto fail;
  ++out->hash_calls;
  out->compression_blocks += baseline.compression_blocks;
  {
    datamunge_text t;
    t.data = (const char*)baseline.digest;
    t.size = sizeof baseline.digest;
    st = datamunge_algorithms_to_hex(t, &out->baseline_hex);
    if (st != DATAMUNGE_OK) goto fail;
  }
  out->changed_bits = (size_t*)datamunge_alloc((bits ? bits : 1) * sizeof(size_t));
  variant = (char*)datamunge_alloc(size ? size : 1);
  if (!out->changed_bits || !variant) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "avalanche: out of memory");
    goto fail;
  }
  if (size) memcpy(variant, m, size);
  for (bit = 0; bit < bits; ++bit) {
    const unsigned char mask = (unsigned char)(1u << (bit % 8));
    size_t changes = 0;
    variant[bit / 8] = (char)((unsigned char)variant[bit / 8] ^ mask);
    st = datamunge_algorithms_sha256_run(variant, size, o, &result);
    if (st != DATAMUNGE_OK) goto fail;
    ++out->hash_calls;
    out->compression_blocks += result.compression_blocks;
    for (j = 0; j < DATAMUNGE_ALGORITHMS_SHA256_DIGEST_SIZE; ++j)
      changes += popcount8((unsigned)(baseline.digest[j] ^ result.digest[j]));
    out->changed_bits[out->changed_bits_size++] = changes;
    ++out->histogram[changes];
    sum += changes;
    variant[bit / 8] = m[bit / 8];
  }
  out->mean = bits ? (double)(sum / bits) : 0;
  datamunge_free(variant);
  return DATAMUNGE_OK;
fail:
  datamunge_free(variant);
  datamunge_algorithms_HashAvalanche_free(out);
  return st;
}
