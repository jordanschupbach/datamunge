/** @file pbkdf2.c
 *  @brief PBKDF2-HMAC-SHA-256 (C port of pbkdf2.cpp).
 */
#include <datamunge/algorithms/pbkdf2.h>
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/algorithms/hmac.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/* std::string max_size() of the reference implementation (PTRDIFF_MAX - 1 bytes). */
#define PBKDF2_STRING_MAX ((size_t)PTRDIFF_MAX - 1)

datamunge_algorithms_Pbkdf2Options datamunge_algorithms_Pbkdf2Options_default(void) {
  datamunge_algorithms_Pbkdf2Options o;
  o.max_hmac_calls = 1000000;
  o.max_trace_entries = 1000000;
  return o;
}

void datamunge_algorithms_Pbkdf2Run_free(datamunge_algorithms_Pbkdf2Run* run) {
  if (!run) return;
  datamunge_free(run->key);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

static datamunge_status hmac(const char* key, size_t key_size, const char* msg, size_t msg_size, uint8_t out[32]) {
  datamunge_algorithms_HmacRun r;
  DATAMUNGE_TRY(datamunge_algorithms_hmac_sha256_run(key, key_size, msg, msg_size, 0, &r, NULL));
  memcpy(out, r.tag, 32);
  return DATAMUNGE_OK;
}

static datamunge_status derive(const char* p, size_t pn, size_t sn, uint32_t c, size_t len, bool trace, char* msg,
                               datamunge_algorithms_Pbkdf2Run* r) {
  const size_t blocks = len / 32 + (len % 32 != 0);
  for (size_t bi = 0; bi < blocks; ++bi) {
    const uint32_t i = (uint32_t)(bi + 1);
    msg[sn] = (char)((i >> 24) & 255);
    msg[sn + 1] = (char)((i >> 16) & 255);
    msg[sn + 2] = (char)((i >> 8) & 255);
    msg[sn + 3] = (char)(i & 255);
    uint8_t u[32], t[32];
    DATAMUNGE_TRY(hmac(p, pn, msg, sn + 4, u));
    ++r->hmac_calls;
    memcpy(t, u, 32);
    if (trace) {
      datamunge_algorithms_Pbkdf2Step* st = &r->steps[r->step_count++];
      st->block = i;
      st->round = 1;
      memcpy(st->u, u, 32);
      memcpy(st->accumulator, t, 32);
    }
    for (uint32_t j = 1; j < c; ++j) {
      uint8_t prev[32];
      memcpy(prev, u, 32);
      DATAMUNGE_TRY(hmac(p, pn, (const char*)prev, 32, u));
      ++r->hmac_calls;
      for (size_t k = 0; k < 32; ++k) t[k] ^= u[k];
      if (trace) {
        datamunge_algorithms_Pbkdf2Step* st = &r->steps[r->step_count++];
        st->block = i;
        st->round = j + 1;
        memcpy(st->u, u, 32);
        memcpy(st->accumulator, t, 32);
      }
    }
    for (size_t k = 0; k < 32 && r->key_size < len; ++k) r->key[r->key_size++] = t[k];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_pbkdf2_hmac_sha256_run(const char* password, size_t password_size,
                                                             const char* salt, size_t salt_size, uint32_t iterations,
                                                             size_t dk_len,
                                                             const datamunge_algorithms_Pbkdf2Options* options,
                                                             bool trace, datamunge_algorithms_Pbkdf2Run* out) {
  memset(out, 0, sizeof *out);
  const datamunge_algorithms_Pbkdf2Options o = options ? *options : datamunge_algorithms_Pbkdf2Options_default();
  const uint32_t c = iterations;
  if (c == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PBKDF2 iterations must be positive");
  const size_t blocks = dk_len / 32 + (dk_len % 32 != 0);
  if (blocks > UINT32_MAX || blocks > SIZE_MAX / c)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PBKDF2 standard length/work range");
  const size_t calls = blocks * c;
  if ((o.max_hmac_calls && calls > o.max_hmac_calls) || (trace && o.max_trace_entries && calls > o.max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PBKDF2 work/history policy");
  if (salt_size > PBKDF2_STRING_MAX - 4) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PBKDF2 salt suffix range");
  if (dk_len) {
    out->key = (uint8_t*)datamunge_alloc(dk_len);
    if (!out->key) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (trace && calls > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_Pbkdf2Step)) {
    datamunge_algorithms_Pbkdf2Run_free(out);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  }
  if (trace && calls) {
    if (!(out->steps = (datamunge_algorithms_Pbkdf2Step*)datamunge_alloc(calls * sizeof(datamunge_algorithms_Pbkdf2Step)))) {
      datamunge_algorithms_Pbkdf2Run_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  char* msg = (char*)datamunge_alloc(salt_size + 4);
  if (!msg) {
    datamunge_algorithms_Pbkdf2Run_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  if (salt_size) memcpy(msg, salt, salt_size);
  const datamunge_status st = derive(password, password_size, salt_size, c, dk_len, trace, msg, out);
  datamunge_free(msg);
  if (st != DATAMUNGE_OK) datamunge_algorithms_Pbkdf2Run_free(out);
  return st;
}

datamunge_status datamunge_algorithms_pbkdf2_hmac_sha256_hex(const char* password, size_t password_size,
                                                             const char* salt, size_t salt_size, uint32_t iterations,
                                                             size_t dk_len, char** out) {
  if (dk_len > PBKDF2_STRING_MAX / 2) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PBKDF2 hex capacity");
  datamunge_algorithms_Pbkdf2Run r;
  DATAMUNGE_TRY(datamunge_algorithms_pbkdf2_hmac_sha256_run(password, password_size, salt, salt_size, iterations,
                                                            dk_len, NULL, false, &r));
  datamunge_text t;
  t.data = (const char*)r.key;
  t.size = r.key_size;
  const datamunge_status st = datamunge_algorithms_to_hex(t, out);
  datamunge_algorithms_Pbkdf2Run_free(&r);
  return st;
}
