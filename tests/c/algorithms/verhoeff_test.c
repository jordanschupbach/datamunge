/** @file verhoeff_test.c
 *  @brief The C Verhoeff code: reference check digit, validation, transitions and detection. */
#include <datamunge/algorithms/verhoeff.h>

#include "../check.h"

int main(void) {
  int d = -1, ok = -1;
  CHECK_OK(datamunge_algorithms_verhoeff_check_digit(datamunge_text_of("236"), &d));
  CHECK(d == 3);
  CHECK_OK(datamunge_algorithms_verhoeff_check_digit(datamunge_text_of("75872"), &d));
  CHECK(d == 2);
  CHECK_OK(datamunge_algorithms_verhoeff_check_digit(datamunge_text_of(""), &d));
  CHECK(d == 0);
  CHECK_OK(datamunge_algorithms_verhoeff_validate(datamunge_text_of("2363"), &ok));
  CHECK(ok == 1);
  CHECK_OK(datamunge_algorithms_verhoeff_validate(datamunge_text_of("2364"), &ok));
  CHECK(ok == 0);
  CHECK_OK(datamunge_algorithms_verhoeff_validate(datamunge_text_of(""), &ok));
  CHECK(ok == 0);
  CHECK_OK(datamunge_algorithms_verhoeff_validate(datamunge_text_of("23a"), &ok));
  CHECK(ok == 0);

  datamunge_algorithms_VerhoeffWork w;
  CHECK_OK(datamunge_algorithms_verhoeff_trace(datamunge_text_of("236"), 0, &w));
  CHECK(w.step_count == 3 && w.check_digit == 3 && !w.valid);
  CHECK(w.steps[0].digit == 6 && w.steps[0].before == 0 && w.steps[2].after == w.residue);
  datamunge_algorithms_VerhoeffWork_free(&w);
  CHECK_OK(datamunge_algorithms_verhoeff_trace(datamunge_text_of("2363"), 1, &w));
  CHECK(w.valid && w.residue == 0);
  datamunge_algorithms_VerhoeffWork_free(&w);
  CHECK_STATUS(datamunge_algorithms_verhoeff_trace(datamunge_text_of("2-3"), 0, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Verhoeff decimal text");

  /* Verhoeff catches every single substitution and every adjacent transposition. */
  datamunge_algorithms_VerhoeffDetection det;
  CHECK_OK(datamunge_algorithms_verhoeff_detection(datamunge_text_of("1234567"), &det));
  CHECK(det.full_size == 8 && det.substitutions == 72 && det.substitutions_caught == 72);
  CHECK(det.transpositions == det.transpositions_caught && det.transpositions >= 6);
  datamunge_algorithms_VerhoeffDetection_free(&det);
  CHECK(det.full == NULL);
  datamunge_algorithms_VerhoeffDetection_free(NULL);
  return check_finish();
}
