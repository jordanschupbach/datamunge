/* C tests for datamunge/algorithms/tea.h */
#include <datamunge/algorithms/tea.h>

#include "../check.h"

int main(void) {
  const uint32_t zero[2] = {0, 0}, key0[4] = {0, 0, 0, 0};
  const uint32_t key[4] = {0x01234567u, 0x89abcdefu, 0xfedcba98u, 0x76543210u};
  const uint32_t plain[2] = {0xdeadbeefu, 0x0badf00du};
  uint32_t c[2], p[2];
  datamunge_algorithms_TEARun r;
  datamunge_algorithms_tea_encrypt(zero, key0, c);
  CHECK(c[0] == 0x41EA3A0Au && c[1] == 0x94BAA940u); /* published all-zero vector */
  datamunge_algorithms_tea_encrypt(plain, key, c);
  datamunge_algorithms_tea_decrypt(c, key, p);
  CHECK(p[0] == plain[0] && p[1] == plain[1]);
  datamunge_algorithms_tea_decrypt(c, key, c); /* aliasing */
  CHECK(c[0] == plain[0] && c[1] == plain[1]);

  datamunge_algorithms_tea_encrypt_trace(plain, key, &r);
  CHECK(!r.decrypting && r.cycles == 32 && r.half_updates == 64 && r.step_count == 32);
  CHECK(r.steps[0].cycle == 1 && r.steps[0].sum == 0x9E3779B9u && r.steps[0].before[0] == plain[0]);
  CHECK(r.steps[31].sum == 0xC6EF3720u && r.steps[31].after[0] == r.value[0] && r.steps[31].after[1] == r.value[1]);
  CHECK(r.steps[0].first_updated == r.steps[0].after[0]);
  datamunge_algorithms_tea_encrypt_run(plain, key, &r);
  CHECK(r.step_count == 0 && r.cycles == 32);
  datamunge_algorithms_tea_decrypt_trace(c, key, &r);
  CHECK(r.decrypting && r.step_count == 32 && r.steps[0].sum == 0xC6EF3720u);
  CHECK(r.steps[0].first_updated == r.steps[0].after[1]);
  datamunge_algorithms_tea_decrypt_run(c, key, &r);
  CHECK(r.step_count == 0 && r.half_updates == 64);
  return check_finish();
}
