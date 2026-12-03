/** @file hmac_analysis.c
 *  @brief RFC 4231 vectors and HMAC key avalanche (C port of hmac_analysis.hpp).
 */
#include <datamunge/algorithms/hmac_analysis.h>
#include <datamunge/algorithms/hmac.h>
#include <datamunge/base/alloc.h>
#include <string.h>

static const datamunge_algorithms_HmacReferenceCase rfc4231[DATAMUNGE_ALGORITHMS_HMAC_RFC4231_CASES] = {
  {1, "\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013\013", 20,
      "Hi There", 8,
      "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"},
  {2, "Jefe", 4,
      "what do ya want for nothing\077", 28,
      "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"},
  {3, "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252", 20,
      "\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335"
      "\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335\335"
      "\335\335\335\335", 50,
      "773ea91e36800e46854db8ebd09181a72959098b3ef8c122d9635514ced565fe"},
  {4, "\001\002\003\004\005\006\007\010\011\012\013\014\015\016\017\020\021\022\023\024\025\026\027"
      "\030\031", 25,
      "\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315"
      "\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315\315"
      "\315\315\315\315", 50,
      "82558a389a443c0ea4cc819899f2083a85f0faa3e578f8077a2e3ff46729665b"},
  {5, "\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014\014", 20,
      "Test With Truncation", 20,
      "a3b6167473100ee06e0c796c2955552b"},
  {6, "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252", 131,
      "Test Using Larger Than Block-Size Key - Hash Key First", 54,
      "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"},
  {7, "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252"
      "\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252\252", 131,
      "This is a test using a larger than block-size key and a larger than block-size data. The k"
      "ey needs to be hashed before being used by the HMAC algorithm.", 152,
      "9b09ffa71b942fcb27635fbcd5b0e944bfdc63644f0713938a7f51535c3a35e2"}
};

const datamunge_algorithms_HmacReferenceCase* datamunge_algorithms_hmac_rfc4231_cases(void) { return rfc4231; }

size_t datamunge_algorithms_hmac_tag_distance(const uint8_t a[32], const uint8_t b[32]) {
  size_t result = 0;
  for (size_t i = 0; i < 32; ++i) {
    unsigned x = (unsigned)(a[i] ^ b[i]);
    while (x) {
      x &= x - 1;
      ++result;
    }
  }
  return result;
}

void datamunge_algorithms_HmacKeyAvalanche_free(datamunge_algorithms_HmacKeyAvalanche* a) {
  if (!a) return;
  datamunge_free(a->distances);
  memset(a, 0, sizeof *a);
}

static datamunge_status tag(const char* key, size_t key_size, const char* message, size_t message_size,
                            uint8_t out[32]) {
  datamunge_algorithms_HmacRun r;
  DATAMUNGE_TRY(datamunge_algorithms_hmac_sha256_run(key, key_size, message, message_size, 0, &r, NULL));
  memcpy(out, r.tag, 32);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hmac_key_avalanche(const char* key, size_t key_size, const char* message,
                                                         size_t message_size, size_t max_flips,
                                                         size_t max_input_bytes,
                                                         datamunge_algorithms_HmacKeyAvalanche* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(datamunge_algorithms_hmac_validate(key_size, message_size, max_input_bytes));
  if (key_size > SIZE_MAX / 8) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC flip count");
  const size_t count = key_size * 8;
  if ((max_flips && count > max_flips) || count > (size_t)PTRDIFF_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC complete flip cap");
  if (count > SIZE_MAX / 256) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HMAC distance sum");
  datamunge_status st = tag(key, key_size, message, message_size, out->baseline);
  if (st != DATAMUNGE_OK) return st;
  if (count == 0) return DATAMUNGE_OK;
  out->distances = (size_t*)datamunge_alloc(count * sizeof(size_t));
  char* changed = (char*)datamunge_alloc(key_size);
  if (!out->distances || !changed) {
    datamunge_free(changed);
    datamunge_algorithms_HmacKeyAvalanche_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memcpy(changed, key, key_size);
  size_t sum = 0;
  for (size_t bit = 0; bit < count && st == DATAMUNGE_OK; ++bit) {
    const char saved = changed[bit / 8];
    changed[bit / 8] = (char)((unsigned char)saved ^ (1u << (bit % 8)));
    uint8_t t[32];
    st = tag(changed, key_size, message, message_size, t);
    changed[bit / 8] = saved;
    if (st != DATAMUNGE_OK) break;
    const size_t d = datamunge_algorithms_hmac_tag_distance(out->baseline, t);
    out->distances[out->distance_count++] = d;
    ++out->histogram[d];
    sum += d;
  }
  datamunge_free(changed);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_HmacKeyAvalanche_free(out);
    return st;
  }
  out->has_flips = true;
  size_t lo = out->distances[0], hi = out->distances[0];
  for (size_t i = 1; i < count; ++i) {
    if (out->distances[i] < lo) lo = out->distances[i];
    if (hi < out->distances[i]) hi = out->distances[i];
  }
  out->minimum = lo;
  out->maximum = hi;
  out->mean = (double)sum / (double)count;
  return DATAMUNGE_OK;
}
