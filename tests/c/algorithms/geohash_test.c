/** @file geohash_test.c
 *  @brief C tests for datamunge/algorithms/geohash.h. */
#include <datamunge/algorithms/geohash.h>
#include <math.h>
#include <string.h>

#include "../check.h"

static datamunge_text txt(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  datamunge_algorithms_GeohashRun r;
  CHECK_OK(datamunge_algorithms_geohash_encode(57.64911, 10.40744, 11, &r));
  CHECK(r.length == 11 && strcmp(r.hash, "u4pruydqqvj") == 0);
  datamunge_algorithms_GeohashRun_free(&r);
  CHECK_OK(datamunge_algorithms_geohash_encode(0, 0, -3, &r));
  CHECK(r.length == 0 && r.hash[0] == '\0');
  datamunge_algorithms_GeohashRun_free(&r);
  CHECK_STATUS(datamunge_algorithms_geohash_encode(91, 0, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_geohash_encode_run(0, 0, -1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geohash: negative analysis precision");
  CHECK_OK(datamunge_algorithms_geohash_encode_run(0, 0, 4, &r));
  CHECK(r.work.bisections == 20 && r.work.longitude_steps == 10 && r.work.emissions == 4);
  datamunge_algorithms_GeohashRun_free(&r);

  size_t records = 0;
  CHECK_OK(datamunge_algorithms_geohash_trace_records(3, &records));
  CHECK(records == 19);
  datamunge_algorithms_GeohashTrace t;
  CHECK_OK(datamunge_algorithms_geohash_encode_trace(10, 20, 3, 0, &t));
  CHECK(t.bit_count == 15 && t.emission_count == 3 && t.captured_records == 19);
  CHECK(t.bits[0].longitude && t.bits[0].midpoint == 0 && t.bits[0].upper && t.emissions[2].characters == 3);
  CHECK(t.emissions[2].symbol == t.run.hash[2]);
  datamunge_algorithms_GeohashTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_geohash_encode_trace(10, 20, 3, 18, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "geohash: whole record cap");

  datamunge_algorithms_GeohashCell c;
  CHECK_OK(datamunge_algorithms_geohash_decode(txt("u4pruydqqvj"), &c));
  CHECK(fabs(c.latitude - 57.64911) < 1e-5 && fabs(c.longitude - 10.40744) < 1e-5);
  CHECK(c.latitude_bits == 27 && c.longitude_bits == 28 && !c.limited);
  CHECK_STATUS(datamunge_algorithms_geohash_decode(txt("u4a"), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "geohash: invalid alphabet byte");

  datamunge_algorithms_GeohashResolution res;
  CHECK_OK(datamunge_algorithms_geohash_resolution(1, &res));
  CHECK(res.longitude_bits == 3 && res.latitude_bits == 2 && res.longitude_degrees == 45 && res.latitude_degrees == 45);
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_geohash_common_prefix(txt("u4pr"), txt("u4px"), &n));
  CHECK(n == 3);
  CHECK_STATUS(datamunge_algorithms_geohash_common_prefix(txt("u4"), txt("A"), &n), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
