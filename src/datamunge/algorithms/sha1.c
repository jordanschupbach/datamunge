/** @file sha1.c
 *  @brief Checked FIPS 180-4 SHA-1 producer with optional state capture (sha1.h). */
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/algorithms/sha1.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_SHA1Run Run;
typedef datamunge_algorithms_SHAOptions Options;

/* libstdc++ std::string::max_size(): (PTRDIFF_MAX - 1) / 2. */
#define STRING_MAX (((size_t)PTRDIFF_MAX - 1) / 2)

static uint32_t rotl(uint32_t x, int c) { return (x << c) | (x >> (32 - c)); }

static void set5(uint32_t* d, uint32_t a, uint32_t b, uint32_t c, uint32_t e4, uint32_t e5) {
  d[0] = a;
  d[1] = b;
  d[2] = c;
  d[3] = e4;
  d[4] = e5;
}

static datamunge_status produce(const char* message, size_t n, const Options* options, int capture, Run* out) {
  const size_t max = SIZE_MAX;
  size_t blocks, padded, off;
  uint64_t bit_len;
  uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
  int w_, i;
  memset(out, 0, sizeof(*out));
  if ((options->max_bytes && n > options->max_bytes) || (uint64_t)n > UINT64_MAX / 8 || n > max - 72)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha1: complete input capacity/policy");
  blocks = n / 64 + 1 + (n % 64 >= 56);
  if (blocks > max / 64 || blocks > max / 80 || blocks > max / 1051)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha1: work/capture capacity");
  padded = 64 * blocks;
  if (padded > STRING_MAX || (capture && options->max_trace_entries && blocks * 1051 > options->max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "sha1: complete padding/capture policy");
  if (capture) {
    out->blocks = (datamunge_algorithms_SHA1Block*)datamunge_alloc(blocks * sizeof(datamunge_algorithms_SHA1Block));
    if (!out->blocks) return datamunge_error(DATAMUNGE_NO_MEMORY, "sha1: out of memory");
  }
  bit_len = (uint64_t)n * 8u;
  out->message_bytes = n;
  out->padded_bytes = padded;
  for (off = 0; off < padded; off += 64) {
    unsigned char bytes[64];
    uint32_t w[80], a, b, c, d, e;
    memset(bytes, 0, sizeof bytes);
    if (off < n) memcpy(bytes, message + off, n - off < 64 ? n - off : 64);
    if (off <= n && n - off < 64) bytes[n - off] = 0x80;
    if (padded - off == 64)
      for (i = 0; i < 8; ++i) bytes[63 - i] = (unsigned char)((bit_len >> (8 * i)) & 0xFF);
    ++out->compression_blocks;
    for (i = 0; i < 16; ++i)
      w[i] = ((uint32_t)bytes[4 * i] << 24) | ((uint32_t)bytes[4 * i + 1] << 16) | ((uint32_t)bytes[4 * i + 2] << 8) |
             (uint32_t)bytes[4 * i + 3];
    for (i = 16; i < 80; ++i) {
      w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
      ++out->schedule_expansions;
    }
    if (capture) {
      datamunge_algorithms_SHA1Block* blk = &out->blocks[out->block_count];
      blk->offset = off;
      memcpy(blk->schedule, w, sizeof w);
      memcpy(blk->before, h, sizeof h);
    }
    a = h[0];
    b = h[1];
    c = h[2];
    d = h[3];
    e = h[4];
    for (i = 0; i < 80; ++i) {
      uint32_t f, k, temp;
      ++out->rounds;
      if (capture) {
        datamunge_algorithms_SHA1Round* r = &out->blocks[out->block_count].rounds[i];
        r->index = (size_t)i;
        r->word = w[i];
        set5(r->before, a, b, c, d, e);
      }
      if (i < 20) {
        f = (b & c) | (~b & d);
        k = 0x5A827999u;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ED9EBA1u;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8F1BBCDCu;
      } else {
        f = b ^ c ^ d;
        k = 0xCA62C1D6u;
      }
      temp = rotl(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rotl(b, 30);
      b = a;
      a = temp;
      if (capture) set5(out->blocks[out->block_count].rounds[i].after, a, b, c, d, e);
    }
    h[0] += a;
    h[1] += b;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    if (capture) memcpy(out->blocks[out->block_count++].after, h, sizeof h);
  }
  for (w_ = 0; w_ < 5; ++w_)
    for (i = 0; i < 4; ++i) out->digest[4 * w_ + i] = (uint8_t)((h[w_] >> (24 - 8 * i)) & 0xFF);
  return DATAMUNGE_OK;
}

static const Options* or_default(const Options* o, Options* storage) {
  if (o) return o;
  *storage = datamunge_algorithms_SHAOptions_default();
  return storage;
}

datamunge_status datamunge_algorithms_sha1_run(const char* m, size_t size, const Options* o, Run* out) {
  Options d;
  const datamunge_status st = produce(m, size, or_default(o, &d), 0, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SHA1Run_free(out);
  return st;
}

datamunge_status datamunge_algorithms_sha1_trace(const char* m, size_t size, const Options* o, Run* out) {
  Options d;
  const datamunge_status st = produce(m, size, or_default(o, &d), 1, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SHA1Run_free(out);
  return st;
}

void datamunge_algorithms_SHA1Run_free(Run* run) {
  if (!run) return;
  datamunge_free(run->blocks);
  run->blocks = NULL;
  run->block_count = 0;
}

datamunge_status datamunge_algorithms_sha1(const char* m, size_t size, uint8_t out[DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE]) {
  Options o = datamunge_algorithms_SHAOptions_default();
  Run r;
  o.max_bytes = 0;
  DATAMUNGE_TRY(datamunge_algorithms_sha1_run(m, size, &o, &r));
  memcpy(out, r.digest, sizeof r.digest);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sha1_hex(const char* m, size_t size, char out[41]) {
  uint8_t digest[DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE];
  datamunge_text t;
  DATAMUNGE_TRY(datamunge_algorithms_sha1(m, size, digest));
  t.data = (const char*)digest;
  t.size = sizeof digest;
  datamunge_algorithms_to_hex_into(t, out);
  out[40] = 0;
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

datamunge_status datamunge_algorithms_sha1_avalanche(const char* m, size_t size, size_t cap, const Options* o,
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
  out->histogram = (size_t*)datamunge_alloc(161 * sizeof(size_t));
  if (!out->histogram) return datamunge_error(DATAMUNGE_NO_MEMORY, "avalanche: out of memory");
  memset(out->histogram, 0, 161 * sizeof(size_t));
  out->histogram_size = 161;
  st = datamunge_algorithms_sha1_run(m, size, o, &baseline);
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
    st = datamunge_algorithms_sha1_run(variant, size, o, &result);
    if (st != DATAMUNGE_OK) goto fail;
    ++out->hash_calls;
    out->compression_blocks += result.compression_blocks;
    for (j = 0; j < DATAMUNGE_ALGORITHMS_SHA1_DIGEST_SIZE; ++j)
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
