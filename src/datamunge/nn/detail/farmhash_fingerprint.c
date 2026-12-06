// Copyright (c) 2014 Google, Inc.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// FarmHash, by Geoff Pike

/** @file farmhash_fingerprint.c
 *  @brief Portable farmhashna fingerprint path from Google FarmHash (0d859a8). */
#include <datamunge/nn/detail/farmhash_fingerprint.h>
#include <stdbool.h>
#include <string.h>

/// @brief First portable FarmHash mixing constant.
static const uint64_t k0 = 0xc3a5c85c97cb3127ULL;
/// @brief Second portable FarmHash mixing constant.
static const uint64_t k1 = 0xb492b66fbe98f273ULL;
/// @brief Third portable FarmHash mixing constant.
static const uint64_t k2 = 0x9ae16a3b2f90404fULL;

/// @brief Test the host byte order without relying on compiler macros.
static inline bool farmhash_little_endian(void) {
  const uint16_t one = 1;
  return *(const unsigned char*)&one == 1;
}

/// @brief Load an unaligned word in little-endian byte order.
static inline uint32_t fetch32(const char* p) {
  if (farmhash_little_endian()) {
    uint32_t word;
    memcpy(&word, p, sizeof(word));
    return word;
  }
  uint32_t word = 0;
  for (size_t i = 0; i < sizeof(word); ++i)
    word |= (uint32_t)(unsigned char)p[i] << (8 * i);
  return word;
}

/// @brief Load an unaligned word in little-endian byte order.
static inline uint64_t fetch64(const char* p) {
  if (farmhash_little_endian()) {
    uint64_t word;
    memcpy(&word, p, sizeof(word));
    return word;
  }
  uint64_t word = 0;
  for (size_t i = 0; i < sizeof(word); ++i)
    word |= (uint64_t)(unsigned char)p[i] << (8 * i);
  return word;
}

/// @brief Rotate a 64-bit word by a nonzero shift less than 64.
static inline uint64_t rotate_right(uint64_t word, unsigned int shift) {
  return (word >> shift) | (word << (64 - shift));
}

/// @brief Mix high bits into the low bits.
static inline uint64_t shift_mix(uint64_t val) {
  return val ^ (val >> 47);
}

/// @brief Mix two words using the supplied multiplier.
static inline uint64_t hash_words(uint64_t u, uint64_t v, uint64_t mul) {
  // Murmur-inspired hashing.
  uint64_t a = (u ^ v) * mul;
  a ^= (a >> 47);
  uint64_t b = (v ^ a) * mul;
  b ^= (b >> 47);
  b *= mul;
  return b;
}

/// @brief Fingerprint an input of at most 16 bytes.
static inline uint64_t hash_up_to_16(const char* s, size_t len) {
  if (len >= 8) {
    uint64_t mul = k2 + len * 2;
    uint64_t a = fetch64(s) + k2;
    uint64_t b = fetch64(s + len - 8);
    uint64_t c = rotate_right(b, 37) * mul + a;
    uint64_t d = (rotate_right(a, 25) + b) * mul;
    return hash_words(c, d, mul);
  }
  if (len >= 4) {
    uint64_t mul = k2 + len * 2;
    uint64_t a = fetch32(s);
    return hash_words(len + (a << 3), fetch32(s + len - 4), mul);
  }
  if (len > 0) {
    uint8_t a = (uint8_t)s[0];
    uint8_t b = (uint8_t)s[len >> 1];
    uint8_t c = (uint8_t)s[len - 1];
    uint32_t y = (uint32_t)a + ((uint32_t)b << 8);
    uint32_t z = (uint32_t)len + ((uint32_t)c << 2);
    return shift_mix(y * k2 ^ z * k0) * k2;
  }
  return k2;
}

// This probably works well for 16-byte strings as well, but it may be overkill
// in that case.
/// @brief Fingerprint an input of 17 to 32 bytes.
static inline uint64_t hash_17_to_32(const char* s, size_t len) {
  uint64_t mul = k2 + len * 2;
  uint64_t a = fetch64(s) * k1;
  uint64_t b = fetch64(s + 8);
  uint64_t c = fetch64(s + len - 8) * mul;
  uint64_t d = fetch64(s + len - 16) * k2;
  return hash_words(rotate_right(a + b, 43) + rotate_right(c, 30) + d,
                   a + rotate_right(b + k2, 18) + c, mul);
}

// Return a 16-byte hash for 48 bytes.  Quick and dirty.
// Callers do best to use "random-looking" values for a and b.
/// @brief Two words of the rolling fingerprint state.
typedef struct HashPair {
  uint64_t first;  /**< First mixed lane. */
  uint64_t second; /**< Second mixed lane. */
} HashPair;

/// @brief Mix four input words and two seeds into two state words.
static inline HashPair weak_hash_words(
    uint64_t w, uint64_t x, uint64_t y, uint64_t z, uint64_t a, uint64_t b) {
  a += w;
  b = rotate_right(b + a + z, 21);
  uint64_t c = a;
  a += x;
  a += y;
  b += rotate_right(a, 44);
  return (HashPair){a + z, b + c};
}

// Return a 16-byte hash for s[0] ... s[31], a, and b.  Quick and dirty.
/// @brief Mix a 32-byte block and two seed words into two state words.
static inline HashPair weak_hash_block(const char* s, uint64_t a, uint64_t b) {
  return weak_hash_words(fetch64(s), fetch64(s + 8), fetch64(s + 16), fetch64(s + 24), a, b);
}

// Return an 8-byte hash for 33 to 64 bytes.
/// @brief Fingerprint an input of 33 to 64 bytes.
static inline uint64_t hash_33_to_64(const char* s, size_t len) {
  uint64_t mul = k2 + len * 2;
  uint64_t a = fetch64(s) * k2;
  uint64_t b = fetch64(s + 8);
  uint64_t c = fetch64(s + len - 8) * mul;
  uint64_t d = fetch64(s + len - 16) * k2;
  uint64_t y = rotate_right(a + b, 43) + rotate_right(c, 30) + d;
  uint64_t z = hash_words(y, a + rotate_right(b + k2, 18) + c, mul);
  uint64_t e = fetch64(s + 16) * mul;
  uint64_t f = fetch64(s + 24);
  uint64_t g = (y + fetch64(s + len - 32)) * mul;
  uint64_t h = (z + fetch64(s + len - 24)) * mul;
  return hash_words(rotate_right(e + f, 43) + rotate_right(g, 30) + h,
                    e + rotate_right(f + a, 18) + g, mul);
}

/// @brief Compute the portable FarmHash fingerprint for any input length.
uint64_t datamunge_nn_farmhash_fingerprint64(const char* s, size_t len) {
  const uint64_t seed = 81;
  if (len <= 16)
    return hash_up_to_16(s, len);
  if (len <= 32)
    return hash_17_to_32(s, len);
  if (len <= 64)
    return hash_33_to_64(s, len);

  // For strings over 64 bytes we loop.  Internal state consists of
  // 56 bytes: v, w, x, y, and z.
  uint64_t x = seed;
  uint64_t y = seed * k1 + 113;
  uint64_t z = shift_mix(y * k2 + 113) * k2;
  HashPair v = {0, 0};
  HashPair w = {0, 0};
  x = x * k2 + fetch64(s);

  // Set end so that after the loop we have 1 to 64 bytes left to process.
  const char* end = s + ((len - 1) / 64) * 64;
  const char* last64 = s + len - 64;
  do {
    x = rotate_right(x + y + v.first + fetch64(s + 8), 37) * k1;
    y = rotate_right(y + v.second + fetch64(s + 48), 42) * k1;
    x ^= w.second;
    y += v.first + fetch64(s + 40);
    z = rotate_right(z + w.first, 33) * k1;
    v = weak_hash_block(s, v.second * k1, x + w.first);
    w = weak_hash_block(s + 32, z + w.second, y + fetch64(s + 16));
    const uint64_t previous_x = x;
    x = z;
    z = previous_x;
    s += 64;
  } while (s != end);
  uint64_t mul = k1 + ((z & 0xff) << 1);
  // Make s point to the last 64 bytes of input.
  s = last64;
  w.first += ((len - 1) & 63);
  v.first += w.first;
  w.first += v.first;
  x = rotate_right(x + y + v.first + fetch64(s + 8), 37) * mul;
  y = rotate_right(y + v.second + fetch64(s + 48), 42) * mul;
  x ^= w.second * 9;
  y += v.first * 9 + fetch64(s + 40);
  z = rotate_right(z + w.first, 33) * mul;
  v = weak_hash_block(s, v.second * mul, x + w.first);
  w = weak_hash_block(s + 32, z + w.second, y + fetch64(s + 16));
  const uint64_t previous_x = x;
  x = z;
  z = previous_x;
  return hash_words(hash_words(v.first, w.first, mul) + shift_mix(y) * k0 + z,
                    hash_words(v.second, w.second, mul) + x,
                    mul);
}
