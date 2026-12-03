/** @file fnv_hash_test.c
 *  @brief C tests for datamunge/algorithms/fnv_hash.h. */
#include <datamunge/algorithms/fnv_hash.h>
#include <string.h>

#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

int main(void) {
  /* Reference vectors (RFC 9923). */
  CHECK(datamunge_algorithms_fnv1a_64(T("")) == 0xcbf29ce484222325ULL);
  CHECK(datamunge_algorithms_fnv1a_64(T("a")) == 0xaf63dc4c8601ec8cULL);
  CHECK(datamunge_algorithms_fnv1a_64(T("foobar")) == 0x85944171f73967e8ULL);
  CHECK(datamunge_algorithms_fnv1a_32(T("")) == 0x811c9dc5u);
  CHECK(datamunge_algorithms_fnv1a_32(T("a")) == 0xe40c292cu);
  CHECK(datamunge_algorithms_fnv1a_32(T("foobar")) == 0xbf9cf968u);

  datamunge_algorithms_FNVTrace t;
  CHECK_OK(datamunge_algorithms_fnv1a_trace(T("foobar"), 32, 0, &t));
  CHECK(t.bits == 32 && t.value == 0xbf9cf968u && t.step_count == 6);
  CHECK(t.steps[0].before == 0x811c9dc5u && t.steps[0].xored == (0x811c9dc5u ^ 'f') && t.steps[5].after == t.value);
  datamunge_algorithms_FNVTrace_free(&t);
  CHECK_OK(datamunge_algorithms_fnv1a_trace(T("a"), 64, 0, &t));
  CHECK(t.value == 0xaf63dc4c8601ec8cULL);
  datamunge_algorithms_FNVTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_fnv1a_trace(T("a"), 16, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fnv1a_trace: bits must be 32 or 64");
  CHECK_STATUS(datamunge_algorithms_fnv1a_trace(T("abc"), 64, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "fnv1a_trace: complete byte-record quota");
  return check_finish();
}
