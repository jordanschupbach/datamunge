/** @file matching_test.c
 *  @brief Native propensity scores, directional ties, replacement and caliper checks.
 */
#include "../check.h"

#include <datamunge/causal/matching.h>

/** @brief Exercises probability estimates through strided output. */
static void propensity_fit(void) {
  const int32_t y[] = {0, 1, 0, 1, 0, 1};
  const double x[] = {1, 2, 3, 4, 5, 6};
  double result[11] = {0};
  const datamunge_cvec_i32 a = datamunge_cvec_i32_of(y, 6);
  CHECK_OK(datamunge_causal_propensity_scores(a, datamunge_cmat_f64_of(x, 6, 1),
      (datamunge_vec_f64){result, 6, 2}));
  CHECK(result[0] < .5 && result[10] > .5 && result[1] == 0);
  CHECK_NEAR(result[0] + result[10], 1, 1e-14);
  datamunge_causal_PropensityMatch match = {0};
  CHECK_OK(datamunge_causal_propensity_score_match(a, datamunge_cmat_f64_of(x, 6, 1), NULL, &match));
  CHECK(match.matched_treated == 3 && match.matched_controls == 3);
  if (match.propensity) CHECK_NEAR(match.propensity[0], result[0], 0);
  datamunge_causal_PropensityMatch_clear(&match);
}

/** @brief Exercises ties on both score sides, nonreplacement rounds and replacement reuse. */
static void supplied_scores(void) {
  const int32_t y[] = {1, 0, 0, 0, 0, 1};
  const double probabilities[] = {.5, .375, .375, .625, .625, .5};
  const double outcome[] = {5, 1, 3, 4, 2, 6};
  const datamunge_cvec_i32 a = datamunge_cvec_i32_of(y, 6);
  const datamunge_cvec_f64 p = datamunge_cvec_f64_of(probabilities, 6);
  datamunge_causal_PropensityMatchOptions options = datamunge_causal_PropensityMatchOptions_default();
  options.ratio = 2;
  datamunge_causal_PropensityMatch match = {0};
  CHECK_OK(datamunge_causal_match_on_propensity(a, p, (datamunge_cmat_f64){0}, &options, &match));
  CHECK(match.matched_controls == 4 && match.matched_treated == 2);
  if (match.controls) {
    CHECK(match.offsets[0] == 0 && match.offsets[1] == 2 && match.offsets[5] == 2 && match.offsets[6] == 4);
    CHECK(match.controls[0] == 2 && match.controls[1] == 3);
    CHECK(match.controls[2] == 1 && match.controls[3] == 4);
    CHECK(match.subclass[2] == 0 && match.subclass[4] == 5);
    datamunge_causal_MatchedEffect effect;
    CHECK_OK(datamunge_causal_matched_effect(datamunge_cvec_f64_of(outcome, 6), a,
          datamunge_cvec_f64_of(match.weights, 6), datamunge_cvec_sz_of(match.subclass, 6), .95, &effect));
    CHECK_NEAR(effect.estimate, 3, 1e-14);
  }
  datamunge_causal_PropensityMatch_clear(&match);
  options.replace = 1;
  CHECK_OK(datamunge_causal_match_on_propensity(a, p, (datamunge_cmat_f64){0}, &options, &match));
  CHECK(match.matched_controls == 2 && match.matched_treated == 2);
  if (match.controls) {
    CHECK(match.controls[0] == 2 && match.controls[1] == 1);
    CHECK(match.controls[2] == 2 && match.controls[3] == 1);
    CHECK(match.subclass[0] == SIZE_MAX);
  }
  datamunge_causal_PropensityMatch_clear(&match);
  options.has_caliper = 1;
  options.caliper = .01;
  CHECK_STATUS(datamunge_causal_match_on_propensity(a, p, (datamunge_cmat_f64){0}, &options, &match),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "match_on_propensity: no treated unit has a match within the caliper");
  CHECK(!match.controls);
}

int main(void) {
  propensity_fit();
  supplied_scores();
  return check_finish();
}
