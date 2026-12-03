/** @file tea.c
 *  @brief Modulo 2^32 TEA cycles shared by encryption and decryption (C port of tea.cpp). */
#include <datamunge/algorithms/tea.h>
#include <string.h>

static void execute(const uint32_t v[2], const uint32_t k[4], int decrypt, int capture,
                    datamunge_algorithms_TEARun* r) {
  uint32_t v0 = v[0], v1 = v[1], sum = decrypt ? 0xC6EF3720u : 0, i;
  const uint32_t delta = 0x9E3779B9u;
  memset(r, 0, sizeof *r);
  r->decrypting = decrypt != 0;
  for (i = 0; i < 32; ++i) {
    uint32_t b0 = v0, b1 = v1, first, used;
    if (decrypt) {
      used = sum;
      v1 -= ((v0 << 4) + k[2]) ^ (v0 + sum) ^ ((v0 >> 5) + k[3]);
      first = v1;
      v0 -= ((v1 << 4) + k[0]) ^ (v1 + sum) ^ ((v1 >> 5) + k[1]);
      sum -= delta;
    } else {
      sum += delta;
      used = sum;
      v0 += ((v1 << 4) + k[0]) ^ (v1 + sum) ^ ((v1 >> 5) + k[1]);
      first = v0;
      v1 += ((v0 << 4) + k[2]) ^ (v0 + sum) ^ ((v0 >> 5) + k[3]);
    }
    ++r->cycles;
    r->half_updates += 2;
    if (capture) {
      datamunge_algorithms_TEAStep* s = &r->steps[r->step_count++];
      s->cycle = i + 1;
      s->sum = used;
      s->before[0] = b0;
      s->before[1] = b1;
      s->first_updated = first;
      s->after[0] = v0;
      s->after[1] = v1;
    }
  }
  r->value[0] = v0;
  r->value[1] = v1;
}

void datamunge_algorithms_tea_encrypt_run(const uint32_t v[2], const uint32_t k[4], datamunge_algorithms_TEARun* out) {
  execute(v, k, 0, 0, out);
}

void datamunge_algorithms_tea_encrypt_trace(const uint32_t v[2], const uint32_t k[4], datamunge_algorithms_TEARun* out) {
  execute(v, k, 0, 1, out);
}

void datamunge_algorithms_tea_encrypt(const uint32_t v[2], const uint32_t k[4], uint32_t out[2]) {
  datamunge_algorithms_TEARun r;
  execute(v, k, 0, 0, &r);
  out[0] = r.value[0];
  out[1] = r.value[1];
}

void datamunge_algorithms_tea_decrypt_run(const uint32_t v[2], const uint32_t k[4], datamunge_algorithms_TEARun* out) {
  execute(v, k, 1, 0, out);
}

void datamunge_algorithms_tea_decrypt_trace(const uint32_t v[2], const uint32_t k[4], datamunge_algorithms_TEARun* out) {
  execute(v, k, 1, 1, out);
}

void datamunge_algorithms_tea_decrypt(const uint32_t v[2], const uint32_t k[4], uint32_t out[2]) {
  datamunge_algorithms_TEARun r;
  execute(v, k, 1, 0, &r);
  out[0] = r.value[0];
  out[1] = r.value[1];
}
