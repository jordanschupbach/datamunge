/** @file soundex_test.c
 *  @brief The C Soundex encoder: classic keys, H/W transparency, padding, history and policies. */
#include <datamunge/algorithms/soundex.h>

#include <string.h>

#include "../check.h"

int main(void) {
  char key[5];
  datamunge_algorithms_soundex(datamunge_text_of("Robert"), key);
  CHECK_STR(key, "R163");
  datamunge_algorithms_soundex(datamunge_text_of("Rupert"), key);
  CHECK_STR(key, "R163");
  datamunge_algorithms_soundex(datamunge_text_of("Ashcraft"), key);
  CHECK_STR(key, "A261");
  datamunge_algorithms_soundex(datamunge_text_of("Lee"), key);
  CHECK_STR(key, "L000");
  datamunge_algorithms_soundex(datamunge_text_of(""), key);
  CHECK_STR(key, "");

  datamunge_algorithms_SoundexRun r;
  CHECK_OK(datamunge_algorithms_soundex_run(datamunge_text_of("Lee"), datamunge_algorithms_SoundexOptions_default(), 1, &r));
  CHECK_STR(r.code, "L000");
  CHECK(r.padding == 3 && r.emitted_digits == 0 && r.scanned_bytes == 3 && r.history_size == 4);
  CHECK_STR(r.history[0].action, "retain-first");
  CHECK_STR(r.history[1].action, "reset");
  CHECK_STR(r.history[3].action, "pad");
  CHECK(r.history[3].offset == 3 && r.history[3].partial_size == 4);
  datamunge_algorithms_SoundexRun_free(&r);
  datamunge_algorithms_SoundexRun_free(NULL);
  CHECK_OK(datamunge_algorithms_soundex_run(datamunge_text_of("Ashcraft"), datamunge_algorithms_SoundexOptions_default(), 1, &r));
  CHECK_STR(r.history[2].action, "transparent");
  CHECK_STR(r.history[3].action, "suppress");
  CHECK_STR(r.history[2].partial, "A2");
  datamunge_algorithms_SoundexRun_free(&r);

  size_t n = 0;
  const char* const* names = datamunge_algorithms_soundex_example_names(&n);
  CHECK(n == 20 && strcmp(names[0], "Robert") == 0 && strcmp(names[19], "Ashcroft") == 0);

  datamunge_algorithms_SoundexOptions o = {3, 0};
  CHECK_STATUS(datamunge_algorithms_soundex_run(datamunge_text_of("Robert"), o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "soundex: bytes");
  o.max_bytes = 0;
  o.max_history_values = 10;
  CHECK_STATUS(datamunge_algorithms_soundex_run(datamunge_text_of("Robert"), o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "soundex: history policy");
  return check_finish();
}
