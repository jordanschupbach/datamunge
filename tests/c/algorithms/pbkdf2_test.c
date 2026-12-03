/** @file pbkdf2_test.c
 *  @brief C tests for PBKDF2-HMAC-SHA-256. */
#include <datamunge/algorithms/pbkdf2.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

int main(void) {
  char* hex = NULL;
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_hex("password", 8, "salt", 4, 1, 32, &hex));
  CHECK_STR(hex, "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b");
  datamunge_free(hex);
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_hex("password", 8, "salt", 4, 2, 32, &hex));
  CHECK_STR(hex, "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43");
  datamunge_free(hex);
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_hex("password", 8, "salt", 4, 4096, 32, &hex));
  CHECK_STR(hex, "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a");
  datamunge_free(hex);
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_hex("password", 8, "salt", 4, 1, 0, &hex));
  CHECK_STR(hex, "");
  datamunge_free(hex);

  datamunge_algorithms_Pbkdf2Run r;
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_run("pw", 2, "s", 1, 3, 40, NULL, true, &r));
  CHECK(r.key_size == 40 && r.hmac_calls == 6 && r.step_count == 6);
  CHECK(r.steps[0].block == 1 && r.steps[0].round == 1 && r.steps[5].block == 2 && r.steps[5].round == 3);
  CHECK(memcmp(r.steps[0].u, r.steps[0].accumulator, 32) == 0);
  CHECK(memcmp(r.key, r.steps[2].accumulator, 32) == 0);
  CHECK(memcmp(r.key + 32, r.steps[5].accumulator, 8) == 0);
  datamunge_algorithms_Pbkdf2Run_free(&r);
  CHECK(r.key == NULL && r.steps == NULL);
  CHECK_OK(datamunge_algorithms_pbkdf2_hmac_sha256_run("pw", 2, "s", 1, 3, 40, NULL, false, &r));
  CHECK(r.steps == NULL && r.step_count == 0 && r.hmac_calls == 6);
  datamunge_algorithms_Pbkdf2Run_free(&r);

  CHECK_STATUS(datamunge_algorithms_pbkdf2_hmac_sha256_run("pw", 2, "s", 1, 0, 40, NULL, false, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "PBKDF2 iterations must be positive");
  datamunge_algorithms_Pbkdf2Options o = datamunge_algorithms_Pbkdf2Options_default();
  o.max_hmac_calls = 5;
  CHECK_STATUS(datamunge_algorithms_pbkdf2_hmac_sha256_run("pw", 2, "s", 1, 3, 40, &o, false, &r),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PBKDF2 work/history policy");
  CHECK_STATUS(datamunge_algorithms_pbkdf2_hmac_sha256_run("pw", 2, "s", 1, 1, SIZE_MAX, NULL, false, &r),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PBKDF2 standard length/work range");
  CHECK_STATUS(datamunge_algorithms_pbkdf2_hmac_sha256_hex("pw", 2, "s", 1, 1, SIZE_MAX, &hex), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PBKDF2 hex capacity");
  return check_finish();
}
