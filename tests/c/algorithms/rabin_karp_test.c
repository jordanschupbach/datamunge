/** @file rabin_karp_test.c
 *  @brief C tests for the Rabin-Karp matcher (rabin_karp.h). */
#include <datamunge/algorithms/rabin_karp.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_RabinKarpOptions o = {1000000007u, 256u, 0, 0};
  datamunge_algorithms_RabinKarpResult r;
  CHECK_OK(datamunge_algorithms_rabin_karp("ababa", 5, "aba", 3, &o, false, &r));
  CHECK(r.match_count == 2 && r.matches[0] == 0 && r.matches[1] == 2);
  CHECK(r.visited_windows == 3 && r.high == 65536 && r.pattern_hash == ('a' * 65536u + 'b' * 256u + 'a'));
  CHECK(r.operations == r.visited_windows + r.hash_updates + r.compared_bytes);
  datamunge_algorithms_RabinKarpResult_free(&r);

  /* Empty pattern matches every position; longer pattern visits nothing. */
  CHECK_OK(datamunge_algorithms_rabin_karp("ab", 2, "", 0, &o, true, &r));
  CHECK(r.match_count == 3 && r.window_count == 3 && r.windows[2].start == 2 && r.windows[2].matched);
  datamunge_algorithms_RabinKarpResult_free(&r);
  CHECK_OK(datamunge_algorithms_rabin_karp("ab", 2, "abc", 3, &o, false, &r));
  CHECK(r.match_count == 0 && r.visited_windows == 0 && r.high == 0);
  datamunge_algorithms_RabinKarpResult_free(&r);

  /* Tiny modulus: every window collides, verification rejects the false candidate. */
  const datamunge_algorithms_RabinKarpOptions tiny = {2, 1, 0, 0};
  CHECK_OK(datamunge_algorithms_rabin_karp("ca", 2, "a", 1, &tiny, true, &r));
  CHECK(r.match_count == 1 && r.matches[0] == 1);
  CHECK(r.windows[0].candidate && !r.windows[0].matched && r.windows[0].compared_bytes == 1);
  datamunge_algorithms_RabinKarpResult_free(&r);

  /* Embedded NUL and high bytes. */
  const char t[] = {'x', '\0', (char)0xff, '\0', (char)0xff};
  const char p[] = {'\0', (char)0xff};
  CHECK_OK(datamunge_algorithms_rabin_karp(t, 5, p, 2, &o, false, &r));
  CHECK(r.match_count == 2 && r.matches[0] == 1 && r.matches[1] == 3);
  datamunge_algorithms_RabinKarpResult_free(&r);

  const datamunge_algorithms_RabinKarpOptions bad = {7, 7, 0, 0};
  CHECK_STATUS(datamunge_algorithms_rabin_karp("a", 1, "a", 1, &bad, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rabin_karp: hash parameters");
  o.max_operations = 3;
  CHECK_STATUS(datamunge_algorithms_rabin_karp("aaaa", 4, "aa", 2, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rabin_karp: work policy");
  CHECK(r.matches == NULL);
  o.max_operations = 0;
  o.max_trace_entries = 1;
  CHECK_STATUS(datamunge_algorithms_rabin_karp("aaa", 3, "a", 1, &o, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "rabin_karp: window history policy");
  return check_finish();
}
