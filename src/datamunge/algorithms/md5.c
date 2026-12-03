/** @file md5.c
 *  @brief RFC 1321 MD5: digests, incremental hashing, traces and avalanche studies. */
#include <datamunge/algorithms/md5.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

/* Per-step left-rotation amounts s[0..63]. */
static const unsigned md5_s[64] = {7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
                                   5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20, 5, 9,  14, 20,
                                   4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
                                   6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21};

/* Per-step additive constants K[i] = floor(2^32 * |sin(i+1)|). */
static const uint32_t md5_k[64] = {
    0xd76aa478u, 0xe8c7b756u, 0x242070dbu, 0xc1bdceeeu, 0xf57c0fafu, 0x4787c62au, 0xa8304613u, 0xfd469501u,
    0x698098d8u, 0x8b44f7afu, 0xffff5bb1u, 0x895cd7beu, 0x6b901122u, 0xfd987193u, 0xa679438eu, 0x49b40821u,
    0xf61e2562u, 0xc040b340u, 0x265e5a51u, 0xe9b6c7aau, 0xd62f105du, 0x02441453u, 0xd8a1e681u, 0xe7d3fbc8u,
    0x21e1cde6u, 0xc33707d6u, 0xf4d50d87u, 0x455a14edu, 0xa9e3e905u, 0xfcefa3f8u, 0x676f02d9u, 0x8d2a4c8au,
    0xfffa3942u, 0x8771f681u, 0x6d9d6122u, 0xfde5380cu, 0xa4beea44u, 0x4bdecfa9u, 0xf6bb4b60u, 0xbebfbc70u,
    0x289b7ec6u, 0xeaa127fau, 0xd4ef3085u, 0x04881d05u, 0xd9d4d039u, 0xe6db99e5u, 0x1fa27cf8u, 0xc4ac5665u,
    0xf4292244u, 0x432aff97u, 0xab9423a7u, 0xfc93a039u, 0x655b59c3u, 0x8f0ccc92u, 0xffeff47du, 0x85845dd1u,
    0x6fa87e4fu, 0xfe2ce6e0u, 0xa3014314u, 0x4e0811a1u, 0xf7537e82u, 0xbd3af235u, 0x2ad7d2bbu, 0xeb86d391u};

static const uint32_t md5_initial[4] = {0x67452301u, 0xefcdab89u, 0x98badcfeu, 0x10325476u};

static uint32_t rotl32(uint32_t x, unsigned n) { return (x << n) | (x >> ((32u - n) & 31u)); }

static unsigned popcount32(uint32_t x) {
  unsigned n = 0;
  for (; x; x &= x - 1) ++n;
  return n;
}

/* One compression of a 64-byte block; optionally records each step and the block. */
static void compress(uint32_t chain[4], const unsigned char* bytes, size_t block_index, size_t offset,
                     datamunge_algorithms_MD5Step* steps, datamunge_algorithms_MD5Block* block) {
  uint32_t words[16];
  for (size_t i = 0; i < 16; ++i)
    words[i] = (uint32_t)bytes[4 * i] | (uint32_t)bytes[4 * i + 1] << 8 | (uint32_t)bytes[4 * i + 2] << 16 |
               (uint32_t)bytes[4 * i + 3] << 24;
  uint32_t state[4] = {chain[0], chain[1], chain[2], chain[3]};
  for (size_t i = 0; i < 64; ++i) {
    uint32_t function;
    size_t g;
    if (i < 16) {
      function = (state[1] & state[2]) | (~state[1] & state[3]);
      g = i;
    } else if (i < 32) {
      function = (state[3] & state[1]) | (~state[3] & state[2]);
      g = (5 * i + 1) % 16;
    } else if (i < 48) {
      function = state[1] ^ state[2] ^ state[3];
      g = (3 * i + 5) % 16;
    } else {
      function = state[2] ^ (state[1] | ~state[3]);
      g = (7 * i) % 16;
    }
    const uint32_t sum = function + state[0] + md5_k[i] + words[g];
    const uint32_t rotated = rotl32(sum, md5_s[i]);
    if (steps) {
      datamunge_algorithms_MD5Step* s = &steps[i];
      s->block = block_index;
      s->index = i;
      memcpy(s->before, state, sizeof state);
      s->function = function;
      s->word_index = g;
      s->word = words[g];
      s->constant = md5_k[i];
      s->shift = md5_s[i];
      s->sum = sum;
      s->rotated = rotated;
    }
    const uint32_t a = state[3], b = state[1] + rotated, c = state[1], d = state[2];
    state[0] = a;
    state[1] = b;
    state[2] = c;
    state[3] = d;
    if (steps) memcpy(steps[i].after, state, sizeof state);
  }
  if (block) {
    block->offset = offset;
    memcpy(block->words, words, sizeof words);
    memcpy(block->before, chain, 4 * sizeof *chain);
    memcpy(block->working_after, state, sizeof state);
  }
  for (size_t w = 0; w < 4; ++w) chain[w] += state[w];
  if (block) memcpy(block->after, chain, 4 * sizeof *chain);
}

static void chain_digest(const uint32_t chain[4], uint8_t digest[16]) {
  for (size_t w = 0; w < 4; ++w)
    for (unsigned byte = 0; byte < 4; ++byte) digest[4 * w + byte] = (uint8_t)((chain[w] >> (8 * byte)) & 255u);
}

/* Padded length for n input bytes, as the C++ API computed it (and with its messages). */
static datamunge_status padded_size(size_t n, size_t* total) {
  const size_t padding = 9 + (119 - n % 64) % 64;
  if (padding > SIZE_MAX - n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 geometry");
  *total = n + padding;
  if (*total > (size_t)PTRDIFF_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 padded string geometry");
  return DATAMUNGE_OK;
}

/* Writes the 1- or 2-block padded tail of a message whose last `tail` bytes are at `rest`. */
static size_t padded_tail(const unsigned char* rest, size_t tail, uint64_t bits, unsigned char out[128]) {
  memset(out, 0, 128);
  if (tail) memcpy(out, rest, tail);
  out[tail] = 0x80;
  const size_t size = tail < 56 ? 64 : 128;
  for (unsigned i = 0; i < 8; ++i) out[size - 8 + i] = (unsigned char)((bits >> (8 * i)) & 255u);
  return size;
}

datamunge_status datamunge_algorithms_md5_analyze(datamunge_text message, datamunge_algorithms_MD5Analysis* out) {
  memset(out, 0, sizeof *out);
  size_t total = 0;
  DATAMUNGE_TRY(padded_size(message.size, &total));
  out->input_bytes = message.size;
  out->padded_bytes = total;
  out->encoded_bit_length = (uint64_t)message.size * 8u;
  uint32_t chain[4] = {md5_initial[0], md5_initial[1], md5_initial[2], md5_initial[3]};
  const unsigned char* bytes = (const unsigned char*)(message.data ? message.data : "");
  const size_t whole = message.size / 64 * 64;
  for (size_t off = 0; off < whole; off += 64) compress(chain, bytes + off, 0, 0, NULL, NULL);
  unsigned char last[128];
  const size_t last_size = padded_tail(bytes + whole, message.size - whole, out->encoded_bit_length, last);
  for (size_t off = 0; off < last_size; off += 64) compress(chain, last + off, 0, 0, NULL, NULL);
  out->blocks = total / 64;
  out->steps = out->blocks * 64;
  chain_digest(chain, out->digest);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_md5(datamunge_text message, uint8_t digest[16]) {
  datamunge_algorithms_MD5Analysis analysis;
  DATAMUNGE_TRY(datamunge_algorithms_md5_analyze(message, &analysis));
  memcpy(digest, analysis.digest, 16);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_md5_digest_hex(const uint8_t digest[16], char hex[33]) {
  static const char digits[] = "0123456789abcdef";
  for (size_t i = 0; i < 16; ++i) {
    hex[2 * i] = digits[digest[i] >> 4];
    hex[2 * i + 1] = digits[digest[i] & 15u];
  }
  hex[32] = '\0';
}

datamunge_status datamunge_algorithms_md5_hex(datamunge_text message, char hex[33]) {
  uint8_t digest[16];
  hex[0] = '\0';
  DATAMUNGE_TRY(datamunge_algorithms_md5(message, digest));
  datamunge_algorithms_md5_digest_hex(digest, hex);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MD5Context_init(datamunge_algorithms_MD5Context* c) {
  memcpy(c->chain, md5_initial, sizeof c->chain);
  c->buffered = 0;
  c->total = 0;
}

void datamunge_algorithms_MD5Context_update(datamunge_algorithms_MD5Context* c, const void* data, size_t size) {
  if (size == 0) return; /* data may be NULL, and memcpy must never see NULL */
  const unsigned char* p = (const unsigned char*)data;
  c->total += (uint64_t)size;
  if (c->buffered) {
    const size_t take = size < 64 - c->buffered ? size : 64 - c->buffered;
    memcpy(c->block + c->buffered, p, take);
    c->buffered += take;
    p += take;
    size -= take;
    if (c->buffered < 64) return;
    compress(c->chain, c->block, 0, 0, NULL, NULL);
    c->buffered = 0;
  }
  for (; size >= 64; p += 64, size -= 64) compress(c->chain, p, 0, 0, NULL, NULL);
  if (size) memcpy(c->block, p, size);
  c->buffered = size;
}

void datamunge_algorithms_MD5Context_final(datamunge_algorithms_MD5Context* c, uint8_t digest[16]) {
  unsigned char last[128];
  const size_t size = padded_tail(c->block, c->buffered, c->total * 8u, last);
  for (size_t off = 0; off < size; off += 64) compress(c->chain, last + off, 0, 0, NULL, NULL);
  chain_digest(c->chain, digest);
}

static datamunge_status checked_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_md5_trace(datamunge_text message, size_t max_entries,
                                                datamunge_algorithms_MD5Trace* out) {
  memset(out, 0, sizeof *out);
  size_t total = 0;
  DATAMUNGE_TRY(padded_size(message.size, &total));
  const size_t blocks = total / 64;
  size_t count = 0, part;
  DATAMUNGE_TRY(checked_add(message.size, total, &count));
  DATAMUNGE_TRY(checked_add(count, total, &count));
  DATAMUNGE_TRY(checked_add(blocks, 16, &part));
  DATAMUNGE_TRY(checked_add(count, part, &count));
  if (max_entries && count > max_entries) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 complete capture quota");

  datamunge_algorithms_MD5Trace t;
  memset(&t, 0, sizeof t);
  t.input = (char*)datamunge_alloc(message.size + 1);
  t.padded = (char*)datamunge_alloc(total);
  t.steps = (datamunge_algorithms_MD5Step*)datamunge_calloc(blocks * 64, sizeof *t.steps);
  t.blocks = (datamunge_algorithms_MD5Block*)datamunge_calloc(blocks, sizeof *t.blocks);
  if (!t.input || !t.padded || !t.steps || !t.blocks) {
    datamunge_algorithms_MD5Trace_free(&t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate an MD5 trace of %zu blocks", blocks);
  }
  if (message.size) memcpy(t.input, message.data, message.size);
  t.input[message.size] = '\0';
  t.input_size = message.size;
  t.padded_size = total;
  t.step_count = blocks * 64;
  t.block_count = blocks;
  t.captured_entries = count;

  const uint64_t bits = (uint64_t)message.size * 8u;
  const size_t whole = message.size / 64 * 64;
  if (whole) memcpy(t.padded, message.data, whole);
  unsigned char last[128];
  padded_tail((const unsigned char*)(message.data ? message.data : "") + whole, message.size - whole, bits, last);
  memcpy(t.padded + whole, last, total - whole);

  uint32_t chain[4] = {md5_initial[0], md5_initial[1], md5_initial[2], md5_initial[3]};
  for (size_t b = 0; b < blocks; ++b)
    compress(chain, (const unsigned char*)t.padded + 64 * b, b, 64 * b, t.steps + 64 * b, t.blocks + b);
  t.analysis.input_bytes = message.size;
  t.analysis.padded_bytes = total;
  t.analysis.encoded_bit_length = bits;
  t.analysis.blocks = blocks;
  t.analysis.steps = blocks * 64;
  chain_digest(chain, t.analysis.digest);
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MD5Trace_free(datamunge_algorithms_MD5Trace* t) {
  if (!t) return;
  datamunge_free(t->input);
  datamunge_free(t->padded);
  datamunge_free(t->steps);
  datamunge_free(t->blocks);
  memset(t, 0, sizeof *t);
}

unsigned datamunge_algorithms_md5_hamming(const uint8_t a[16], const uint8_t b[16]) {
  unsigned count = 0;
  for (size_t i = 0; i < 16; ++i) count += popcount32((uint32_t)(a[i] ^ b[i]));
  return count;
}

unsigned datamunge_algorithms_md5_state_hamming(const uint32_t a[4], const uint32_t b[4]) {
  unsigned count = 0;
  for (size_t i = 0; i < 4; ++i) count += popcount32(a[i] ^ b[i]);
  return count;
}

datamunge_status datamunge_algorithms_md5_avalanche(datamunge_text message, size_t max_flips,
                                                    datamunge_algorithms_MD5Avalanche* out) {
  memset(out, 0, sizeof *out);
  if (message.size > SIZE_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 flip geometry");
  const size_t n = message.size * 8;
  if (max_flips && n > max_flips) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "MD5 complete flip cap");
  datamunge_algorithms_MD5Avalanche a;
  memset(&a, 0, sizeof a);
  DATAMUNGE_TRY(datamunge_algorithms_md5(message, a.baseline));
  a.flips = (datamunge_algorithms_MD5Flip*)datamunge_calloc(n ? n : 1, sizeof *a.flips);
  char* changed = (char*)datamunge_alloc(message.size);
  if (!a.flips || !changed) {
    datamunge_free(a.flips);
    datamunge_free(changed);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate %zu MD5 flips", n);
  }
  if (message.size) memcpy(changed, message.data, message.size);
  long double sum = 0;
  a.minimum_changed = n ? 128 : 0;
  for (size_t bit = 0; bit < n; ++bit) {
    const unsigned char mask = (unsigned char)(1u << (bit % 8));
    changed[bit / 8] = (char)((unsigned char)changed[bit / 8] ^ mask);
    uint8_t digest[16];
    datamunge_status s = datamunge_algorithms_md5(datamunge_text_n(changed, message.size), digest);
    changed[bit / 8] = (char)((unsigned char)changed[bit / 8] ^ mask);
    if (s != DATAMUNGE_OK) {
      datamunge_free(changed);
      datamunge_free(a.flips);
      return s;
    }
    const unsigned distance = datamunge_algorithms_md5_hamming(a.baseline, digest);
    a.flips[bit].bit = bit;
    a.flips[bit].changed = distance;
    sum += distance;
    if (distance < a.minimum_changed) a.minimum_changed = distance;
    if (distance > a.maximum_changed) a.maximum_changed = distance;
  }
  datamunge_free(changed);
  a.flip_count = n;
  a.mean_changed = n ? (double)(sum / (long double)n) : 0.0;
  *out = a;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MD5Avalanche_free(datamunge_algorithms_MD5Avalanche* a) {
  if (!a) return;
  datamunge_free(a->flips);
  memset(a, 0, sizeof *a);
}

const char* datamunge_algorithms_md5_demo_message(void) { return "avalanche"; }

static const char* const reference_vectors[7][2] = {
    {"", "d41d8cd98f00b204e9800998ecf8427e"},
    {"a", "0cc175b9c0f1b6a831c399e269772661"},
    {"abc", "900150983cd24fb0d6963f7d28e17f72"},
    {"message digest", "f96b697d7cb7938d525a2f31aaf161d0"},
    {"abcdefghijklmnopqrstuvwxyz", "c3fcd3d76192e4007dfb496cca67e13b"},
    {"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789", "d174ab98d277d9f5a5611c2c9f419d9f"},
    {"12345678901234567890123456789012345678901234567890123456789012345678901234567890",
     "57edf4a22be3c955ac49da2e2107b67a"}};

size_t datamunge_algorithms_md5_reference_vector_count(void) { return 7; }

datamunge_status datamunge_algorithms_md5_reference_vector(size_t index, const char** message, const char** digest_hex) {
  if (index >= 7) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "MD5 reference vector %zu of 7", index);
  *message = reference_vectors[index][0];
  *digest_hex = reference_vectors[index][1];
  return DATAMUNGE_OK;
}
