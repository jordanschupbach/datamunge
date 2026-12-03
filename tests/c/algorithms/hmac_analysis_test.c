/** @file hmac_analysis_test.c
 *  @brief C tests for RFC 4231 vectors and HMAC key avalanche. */
#include <datamunge/algorithms/hmac_analysis.h>
#include <datamunge/algorithms/hex_encoding.h>
#include <datamunge/algorithms/hmac.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

int main(void) {
  const datamunge_algorithms_HmacReferenceCase* c = datamunge_algorithms_hmac_rfc4231_cases();
  for (size_t i = 0; i < DATAMUNGE_ALGORITHMS_HMAC_RFC4231_CASES; ++i) {
    CHECK(c[i].case_number == i + 1);
    datamunge_algorithms_HmacRun r;
    CHECK_OK(datamunge_algorithms_hmac_sha256_run(c[i].key, c[i].key_size, c[i].message, c[i].message_size, 0, &r, NULL));
    char hex[65];
    datamunge_text t = {(const char*)r.tag, 32};
    datamunge_algorithms_to_hex_into(t, hex);
    hex[64] = '\0';
    CHECK(strncmp(hex, c[i].expected_hex, strlen(c[i].expected_hex)) == 0);
  }
  CHECK(c[3].key_size == 25 && c[3].key[24] == 25);
  CHECK(c[5].key_size == 131 && c[4].message_size == 20);

  uint8_t a[32] = {0}, b[32] = {0};
  CHECK(datamunge_algorithms_hmac_tag_distance(a, b) == 0);
  b[0] = 0xff;
  b[31] = 0x01;
  CHECK(datamunge_algorithms_hmac_tag_distance(a, b) == 9);

  datamunge_algorithms_HmacKeyAvalanche av;
  CHECK_OK(datamunge_algorithms_hmac_key_avalanche("Jefe", 4, "msg", 3, 4096, 1000000, &av));
  CHECK(av.has_flips && av.distance_count == 32);
  size_t total = 0, sum = 0;
  for (size_t d = 0; d <= 256; ++d) total += av.histogram[d], sum += d * av.histogram[d];
  CHECK(total == 32);
  CHECK(av.mean == (double)sum / 32.0);
  CHECK(av.minimum <= av.maximum && av.minimum > 64 && av.maximum < 192);
  datamunge_algorithms_HmacKeyAvalanche_free(&av);
  CHECK(av.distances == NULL);
  CHECK_OK(datamunge_algorithms_hmac_key_avalanche("", 0, "msg", 3, 4096, 1000000, &av));
  CHECK(!av.has_flips && av.distance_count == 0 && av.mean == 0.0);
  datamunge_algorithms_HmacKeyAvalanche_free(&av);
  CHECK_STATUS(datamunge_algorithms_hmac_key_avalanche("Jefe", 4, "msg", 3, 31, 1000000, &av), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "HMAC complete flip cap");
  CHECK_STATUS(datamunge_algorithms_hmac_key_avalanche("Jefe", 4, "msg", 3, 0, 5, &av), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
