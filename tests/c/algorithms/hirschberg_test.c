/* C tests for datamunge/algorithms/hirschberg.h. */
#include <datamunge/algorithms/hirschberg.h>

#include <limits.h>
#include <string.h>

#include "../check.h"

/* Removes '-' from s into out. */
static void strip(const char* s, char* out) {
  for (; *s; ++s)
    if (*s != '-') *out++ = *s;
  *out = '\0';
}

int main(void) {
  const datamunge_algorithms_AlignmentScoring sc = datamunge_algorithms_AlignmentScoring_default();
  datamunge_algorithms_Alignment al;
  /* Wikipedia's Hirschberg example: optimal score 1. */
  CHECK_OK(datamunge_algorithms_hirschberg("AGTACGCA", 8, "TATGC", 5, sc, &al));
  CHECK(al.score == 1 && al.a_size == al.b_size && strlen(al.a_aligned) == al.a_size);
  char buf[32];
  strip(al.a_aligned, buf);
  CHECK_STR(buf, "AGTACGCA");
  strip(al.b_aligned, buf);
  CHECK_STR(buf, "TATGC");
  datamunge_algorithms_Alignment_free(&al);
  CHECK_OK(datamunge_algorithms_hirschberg("", 0, "AB", 2, sc, &al));
  CHECK(al.score == -4);
  CHECK_STR(al.a_aligned, "--");
  CHECK_STR(al.b_aligned, "AB");
  datamunge_algorithms_Alignment_free(&al);

  datamunge_algorithms_HirschbergOptions o = {true, 1000000, 10000000, 1000000};
  datamunge_algorithms_HirschbergRun run;
  CHECK_OK(datamunge_algorithms_hirschberg_run("AC", 2, "AGTC", 4, sc, o, &run));
  CHECK(run.transposed && run.alignment.score == 0 && run.work.calls >= 1 && run.work.max_depth >= 1);
  strip(run.alignment.a_aligned, buf);
  CHECK_STR(buf, "AC");
  datamunge_algorithms_HirschbergRun_free(&run);

  datamunge_algorithms_HirschbergTrace t;
  CHECK_OK(datamunge_algorithms_hirschberg_trace("AGTACGCA", 8, "TATGC", 5, sc, o, &t));
  CHECK(t.split_count >= 1 && t.splits[0].depth == 1 && t.splits[0].width == 6 && t.splits[0].a_mid == 4);
  CHECK(t.captured_entries >= 19 && t.values_size >= 18);
  const int* v = t.values + t.splits[0].values_offset;
  CHECK(v[0] == -8); /* forward[0] = mid * gap */
  for (size_t j = 0; j < 6; ++j) CHECK(v[12 + j] == v[j] + v[6 + j]);
  CHECK(t.run.alignment.score == 1);
  datamunge_algorithms_HirschbergTrace_free(&t);
  o.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_hirschberg_trace("AGTACGCA", 8, "TATGC", 5, sc, o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hirschberg online split limit");

  CHECK_STATUS(datamunge_algorithms_hirschberg("A-", 2, "A", 1, sc, &al), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hirschberg input '-' reserved for inserted gaps");
  datamunge_algorithms_AlignmentScoring big = {INT_MAX, 0, 0};
  CHECK_STATUS(datamunge_algorithms_hirschberg("A", 1, "A", 1, big, &al), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Hirschberg conservative int score domain");
  o.max_input_bytes = 3;
  CHECK_STATUS(datamunge_algorithms_hirschberg_run("AC", 2, "AGTC", 4, sc, o, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hirschberg complete input limit");
  o.max_input_bytes = 0;
  o.max_work_cells = 2;
  CHECK_STATUS(datamunge_algorithms_hirschberg_run("ACGT", 4, "AGTC", 4, sc, o, &run), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hirschberg online work limit");
  return check_finish();
}
