/** @file hausman_test_test.c
 *  @brief The C Hausman test: a closed-form one-term case, term matching and error codes. */
#include <datamunge/stats/hausman_test.h>
#include <math.h>

#include "../check.h"

int main(void) {
  /* One shared term: diff = 1, Var(FE) - Var(RE) = 4 - 3 = 1 -> statistic 1 with 1 df. */
  const datamunge_text ft[] = {datamunge_text_of("x"), datamunge_text_of("z")};
  const double fc[] = {3, 9}, fv[] = {4, 0, 0, 1};
  const datamunge_text rt[] = {datamunge_text_of("w"), datamunge_text_of("x")};
  const double rc[] = {5, 2}, rv[] = {1, 0, 0, 3};
  datamunge_stats_HausmanEstimates fe = {ft, 2, fc, 2, {fv, 2, 2, 2, 1}};
  datamunge_stats_HausmanEstimates re = {rt, 2, rc, 2, {rv, 2, 2, 2, 1}};
  datamunge_stats_HausmanTestResult r;
  CHECK_OK(datamunge_stats_hausman_test(&fe, &re, 1e-10, &r));
  CHECK(r.count == 1 && r.fixed_index[0] == 0 && r.df == 1);
  CHECK(r.difference[0] == 1);
  CHECK_NEAR(r.statistic, 1.0, 1e-15);
  CHECK_NEAR(r.covariance_difference[0], 1.0, 1e-15);
  CHECK_NEAR(r.p_value, erfc(sqrt(0.5)), 1e-12); /* P(chi2_1 > 1) */
  CHECK(r.untested_difference[0] == 0);
  datamunge_stats_HausmanTestResult_free(&r);

  CHECK_STATUS(datamunge_stats_hausman_test(&fe, &re, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  /* Equal covariances: zero-rank difference. */
  datamunge_stats_HausmanEstimates same = {ft, 2, rc, 2, {fv, 2, 2, 2, 1}};
  CHECK_STATUS(datamunge_stats_hausman_test(&fe, &same, 1e-10, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Hausman test: covariance difference has zero numerical rank");
  /* RE variance larger than FE: indefinite difference. */
  CHECK_STATUS(datamunge_stats_hausman_test(&re, &fe, 1e-10, &r), DATAMUNGE_DOMAIN_ERROR);
  const datamunge_text dup[] = {datamunge_text_of("x"), datamunge_text_of("x")};
  datamunge_stats_HausmanEstimates bad = {dup, 2, fc, 2, {fv, 2, 2, 2, 1}};
  CHECK_STATUS(datamunge_stats_hausman_test(&bad, &re, 1e-10, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hausman test: terms must be nonempty and unique within a model");
  const datamunge_text other[] = {datamunge_text_of("p"), datamunge_text_of("q")};
  datamunge_stats_HausmanEstimates disjoint = {other, 2, rc, 2, {rv, 2, 2, 2, 1}};
  CHECK_STATUS(datamunge_stats_hausman_test(&fe, &disjoint, 1e-10, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hausman test: models have no common terms");
  return check_finish();
}
