/* C tests for datamunge/stats/factorial_design.h. */
#include <datamunge/stats/factorial_design.h>

#include "../check.h"

#include <string.h>

static datamunge_text t(const char* s) {
  datamunge_text x;
  x.data = s;
  x.size = strlen(s);
  return x;
}

int main(void) {
  datamunge_stats_TwoLevelDesign d;
  CHECK_OK(datamunge_stats_full_factorial_design(3, &d));
  CHECK(d.run_count == 8 && d.factor_count == 3 && d.resolution == 0);
  CHECK(d.defining_relation_count == 0 && d.generator_count == 0);
  CHECK(d.word_length_pattern_size == 1 && d.word_length_pattern[0] == 0);
  CHECK_STR(d.factors[2], "C");
  /* Standard order: run r has level +1 for factor j when bit j of r is set. */
  CHECK(d.runs[0] == -1 && d.runs[1 * 3 + 0] == 1 && d.runs[1 * 3 + 1] == -1 && d.runs[7 * 3 + 2] == 1);
  datamunge_stats_TwoLevelDesign_clear(&d);

  /* 2^(5-2) with D = AB, E = AC: defining relation ABD, ACE, BCDE; resolution III. */
  const datamunge_text gens[] = {t("AB"), t("AC")};
  CHECK_OK(datamunge_stats_fractional_factorial_design(5, gens, 2, &d));
  CHECK(d.run_count == 8 && d.factor_count == 5 && d.resolution == 3);
  CHECK_STR(d.generators[0], "D=AB");
  CHECK_STR(d.generators[1], "E=AC");
  CHECK(d.defining_relation_count == 3);
  CHECK_STR(d.defining_relation[0], "ABD");
  CHECK_STR(d.defining_relation[1], "ACE");
  CHECK_STR(d.defining_relation[2], "BCDE");
  CHECK(d.word_length_pattern[0] == 2 && d.word_length_pattern[1] == 1 && d.word_length_pattern[2] == 0);
  for (size_t r = 0; r < 8; ++r) {
    const double* row = d.runs + r * 5;
    CHECK(row[3] == row[0] * row[1] && row[4] == row[0] * row[2]);
  }
  /* Main effects aliased with two-factor interactions. */
  datamunge_stats_AliasSets a;
  const datamunge_text rel[] = {t("ABD"), t("ACE"), t("BCDE")};
  CHECK_OK(datamunge_stats_alias_sets(5, rel, 3, 2, &a));
  CHECK(a.group_count > 0 && a.offsets[0] == 0 && a.offsets[a.group_count] == a.word_count);
  CHECK_STR(a.words[0], "A");
  CHECK_STR(a.words[1], "BD");
  CHECK_STR(a.words[2], "CE");
  CHECK(a.offsets[1] == 3);
  datamunge_stats_AliasSets_clear(&a);
  datamunge_stats_TwoLevelDesign_clear(&d);
  datamunge_stats_TwoLevelDesign_clear(NULL);

  CHECK_STATUS(datamunge_stats_full_factorial_design(21, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "full_factorial_design: need 1 to 20 factors");
  const datamunge_text bad1[] = {t("AD")};
  CHECK_STATUS(datamunge_stats_fractional_factorial_design(4, bad1, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fractional_factorial_design: generator letters must name base factors");
  const datamunge_text bad2[] = {t("AA")};
  CHECK_STATUS(datamunge_stats_fractional_factorial_design(4, bad2, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fractional_factorial_design: repeated letter in a generator");
  const datamunge_text bad3[] = {t("A")};
  CHECK_STATUS(datamunge_stats_fractional_factorial_design(4, bad3, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fractional_factorial_design: generator words need at least two letters");
  const datamunge_text bad4[] = {t("AB"), t("BA")};
  CHECK_STATUS(datamunge_stats_fractional_factorial_design(5, bad4, 2, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fractional_factorial_design: generator words must be distinct");
  CHECK_STATUS(datamunge_stats_fractional_factorial_design(3, gens, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fractional_factorial_design: need between 1 and k-1 generators");
  CHECK_STATUS(datamunge_stats_alias_sets(5, rel, 3, 6, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alias_sets: max_order must be between 1 and the number of factors");
  return check_finish();
}
