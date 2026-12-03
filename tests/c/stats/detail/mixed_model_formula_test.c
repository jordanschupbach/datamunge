/* C tests for stats/detail/mixed_model_formula (random-effects grammar). */
#include <datamunge/stats/detail/mixed_model_formula.h>

#include "../../check.h"

#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_stats_RandomTermSpan   span  = {0, 0};
  datamunge_stats_RandomEffectSpec spec;
  int                              found = -1;
  const double                     theta[3] = {1.0, 2.0, 3.0};
  double                           lambda[4] = {9, 9, 9, 9};

  CHECK(text_is(datamunge_stats_detail_mixed_model_trim(datamunge_text_of("  ab c\t\n")), "ab c"));
  CHECK(datamunge_stats_detail_mixed_model_trim(datamunge_text_of(" \t ")).size == 0);

  CHECK_OK(datamunge_stats_detail_find_random_effect_span(datamunge_text_of("y ~ x + (1 + x | g)"), &found, &span));
  CHECK(found == 1 && span.start == 8 && span.end == 18);
  CHECK_OK(datamunge_stats_detail_find_random_effect_span(datamunge_text_of("y ~ (x + z)"), &found, &span));
  CHECK(found == 0);
  CHECK_STATUS(datamunge_stats_detail_find_random_effect_span(datamunge_text_of("y ~ (1 | g"), &found, &span),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mixed model: unbalanced parentheses in formula 'y ~ (1 | g'");
  CHECK_STATUS(datamunge_stats_detail_find_random_effect_span(datamunge_text_of("(1|a) + (1|b)"), &found, &span),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mixed model: only a single random-effects term '(... | group)' is supported");

  CHECK_OK(datamunge_stats_detail_parse_random_effect_rhs(datamunge_text_of(" 1 + x1 +x2 "), &spec));
  CHECK(spec.intercept == 1 && spec.count == 2);
  CHECK(text_is(spec.slope_vars[0], "x1") && text_is(spec.slope_vars[1], "x2"));
  datamunge_stats_RandomEffectSpec_free(&spec);
  CHECK(spec.slope_vars == NULL && spec.count == 0);
  CHECK_OK(datamunge_stats_detail_parse_random_effect_rhs(datamunge_text_of("0 + x1"), &spec));
  CHECK(spec.intercept == 0 && spec.count == 1);
  datamunge_stats_RandomEffectSpec_free(&spec);
  datamunge_stats_RandomEffectSpec_free(NULL);

  CHECK_OK(datamunge_stats_detail_build_lambda(theta, 3, 2, datamunge_mat_f64_of(lambda, 2, 2)));
  CHECK(lambda[0] == 1.0 && lambda[1] == 0.0 && lambda[2] == 2.0 && lambda[3] == 3.0);
  CHECK_STATUS(datamunge_stats_detail_build_lambda(theta, 2, 2, datamunge_mat_f64_of(lambda, 2, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "build_lambda: theta has fewer than q(q+1)/2 entries");
  CHECK_STATUS(datamunge_stats_detail_build_lambda(theta, 3, 2, datamunge_mat_f64_of(lambda, 1, 2)),
               DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
