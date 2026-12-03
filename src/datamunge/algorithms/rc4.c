/** @file rc4.c
 *  @brief Classic RC4 schedule/step producer and deterministic bias-study generator. */
#include <datamunge/algorithms/rc4.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void ksa(datamunge_algorithms_Rc4* self, datamunge_text key, datamunge_algorithms_Rc4KsaStep* scheduling) {
  for (size_t k = 0; k < 256; ++k) self->s[k] = (uint8_t)k;
  uint8_t j = 0;
  for (size_t k = 0; k < 256; ++k) {
    const uint8_t before = j, key_byte = (uint8_t)key.data[k % key.size];
    j = (uint8_t)(j + self->s[k] + key_byte);
    if (scheduling) {
      datamunge_algorithms_Rc4KsaStep* r = &scheduling[k];
      r->i = k;
      r->j_before = before;
      r->j_after = j;
      r->key_byte = key_byte;
      r->left_before = self->s[k];
      r->right_before = self->s[j];
    }
    const uint8_t t = self->s[k];
    self->s[k] = self->s[j];
    self->s[j] = t;
  }
  self->i = 0;
  self->j = 0;
}

datamunge_status datamunge_algorithms_Rc4_init(datamunge_algorithms_Rc4* self, datamunge_text key,
                                               datamunge_algorithms_Rc4KsaStep* scheduling) {
  if (key.size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RC4: key must be nonempty");
  ksa(self, key, scheduling);
  return DATAMUNGE_OK;
}

datamunge_algorithms_Rc4Step datamunge_algorithms_Rc4_next_step(datamunge_algorithms_Rc4* self) {
  datamunge_algorithms_Rc4Step step;
  step.i_before = self->i;
  step.j_before = self->j;
  self->i = (uint8_t)(self->i + 1);
  self->j = (uint8_t)(self->j + self->s[self->i]);
  step.i_after = self->i;
  step.j_after = self->j;
  step.left_before = self->s[self->i];
  step.right_before = self->s[self->j];
  const uint8_t t = self->s[self->i];
  self->s[self->i] = self->s[self->j];
  self->s[self->j] = t;
  step.output_index = (uint8_t)(self->s[self->i] + self->s[self->j]);
  step.output = self->s[step.output_index];
  return step;
}

uint8_t datamunge_algorithms_Rc4_next(datamunge_algorithms_Rc4* self) {
  return datamunge_algorithms_Rc4_next_step(self).output;
}

datamunge_algorithms_Rc4State datamunge_algorithms_Rc4_state(const datamunge_algorithms_Rc4* self) {
  datamunge_algorithms_Rc4State st;
  memcpy(st.permutation, self->s, 256);
  st.i = self->i;
  st.j = self->j;
  return st;
}

datamunge_status datamunge_algorithms_rc4_keystream(datamunge_text key, size_t n, uint8_t* out) {
  datamunge_algorithms_Rc4 stream;
  DATAMUNGE_TRY(datamunge_algorithms_Rc4_init(&stream, key, NULL));
  if (n > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RC4: default output policy");
  for (size_t i = 0; i < n; ++i) out[i] = datamunge_algorithms_Rc4_next(&stream);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rc4_encrypt(datamunge_text key, datamunge_text data, char* out) {
  datamunge_algorithms_Rc4 stream;
  DATAMUNGE_TRY(datamunge_algorithms_Rc4_init(&stream, key, NULL));
  if (data.size > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RC4: default output policy");
  for (size_t i = 0; i < data.size; ++i)
    out[i] = (char)((uint8_t)data.data[i] ^ datamunge_algorithms_Rc4_next(&stream));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rc4_trace(datamunge_text key, size_t n, datamunge_algorithms_Rc4Options o,
                                                datamunge_algorithms_Rc4Trace* out) {
  if (key.size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RC4: key must be nonempty");
  if ((o.max_bytes && n > o.max_bytes) || n > SIZE_MAX - 772 || (o.max_trace_entries && n + 772 > o.max_trace_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RC4: output/history policy");
  if (n > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_Rc4Step))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::reserve");
  datamunge_algorithms_Rc4 stream;
  ksa(&stream, key, out->scheduling);
  out->scheduled = datamunge_algorithms_Rc4_state(&stream);
  out->steps = NULL;
  out->bytes = NULL;
  out->size = 0;
  if (n) {
    out->steps = (datamunge_algorithms_Rc4Step*)datamunge_alloc(n * sizeof *out->steps);
    out->bytes = (uint8_t*)datamunge_alloc(n);
    if (!out->steps || !out->bytes) {
      datamunge_algorithms_Rc4Trace_free(out);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const datamunge_algorithms_Rc4Step step = datamunge_algorithms_Rc4_next_step(&stream);
    out->bytes[i] = step.output;
    out->steps[i] = step;
  }
  out->size = n;
  out->final_state = datamunge_algorithms_Rc4_state(&stream);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_Rc4Trace_free(datamunge_algorithms_Rc4Trace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  datamunge_free(trace->bytes);
  trace->steps = NULL;
  trace->bytes = NULL;
  trace->size = 0;
}

datamunge_status datamunge_algorithms_rc4_second_byte_study(size_t count, size_t max_keys,
                                                            datamunge_algorithms_Rc4BiasStudy* out) {
  if (count > UINT32_MAX || (max_keys && count > max_keys))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RC4 bias: key policy");
  memset(out, 0, sizeof *out);
  out->keys = count;
  /* Keys are "k" + decimal(raw mod 10^6): distinct keys are distinct residues. */
  unsigned char* seen = NULL;
  if (count) {
    seen = (unsigned char*)datamunge_alloc(1000000 / 8 + 1);
    if (!seen) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    memset(seen, 0, 1000000 / 8 + 1);
  }
  size_t unique = 0;
  for (size_t k = 0; k < count; ++k) {
    const uint32_t raw = (uint32_t)k * (uint32_t)2654435761U;
    const uint32_t residue = raw % 1000000U;
    if (!(seen[residue >> 3] & (1u << (residue & 7)))) {
      seen[residue >> 3] |= (unsigned char)(1u << (residue & 7));
      ++unique;
    }
    char key[16];
    const int len = snprintf(key, sizeof key, "k%u", (unsigned)residue);
    datamunge_algorithms_Rc4 stream;
    ksa(&stream, datamunge_text_n(key, (size_t)len), NULL);
    (void)datamunge_algorithms_Rc4_next(&stream);
    const uint8_t byte = datamunge_algorithms_Rc4_next(&stream);
    ++out->counts[byte];
    ++out->groups[byte >> 4];
  }
  datamunge_free(seen);
  out->unique_keys = unique;
  return DATAMUNGE_OK;
}
