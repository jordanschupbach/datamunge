/** @file agreement_test.c
 *  @brief C tests for stats/agreement.h (closed forms, invariants, error messages). */
#include "../check.h"

#include <datamunge/stats/agreement.h>

int main(void) {
  datamunge_stats_KappaAgreement       k;
  datamunge_stats_BlandAltmanAgreement b;
  datamunge_stats_LinConcordance       l;
  const size_t r0[2] = {20, 5}, r1[2] = {10, 15}, z0[2] = {0, 0}, z1[2] = {0, 0};
  const size_t* table[2] = {r0, r1};
  const size_t* zeros[2] = {z0, z1};
  const size_t  sizes[2] = {2, 2}, ragged[2] = {2, 1};
  const size_t  f0[3] = {3, 0, 0}, f1[3] = {0, 3, 0}, f2[3] = {0, 0, 3}, f3[3] = {1, 1, 1};
  const size_t* fl[4] = {f0, f1, f2, f3};
  const size_t  fs[4] = {3, 3, 3, 3};
  const double  x[5] = {1, 2, 3, 4, 5}, y[5] = {1.5, 2.5, 3.5, 4.5, 5.5}, w[5] = {1, 2.2, 2.9, 4.1, 5};

  /* po = 35/50, pe = (25*30 + 25*20)/2500 = 0.5, kappa = 0.4. */
  CHECK_OK(datamunge_stats_cohen_kappa(table, sizes, 2, DATAMUNGE_STATS_KAPPA_UNWEIGHTED, &k));
  CHECK_NEAR(k.kappa, 0.4, 1e-15);
  CHECK_NEAR(k.observed_agreement, 0.7, 1e-15);
  CHECK_NEAR(k.expected_agreement, 0.5, 1e-15);
  CHECK_OK(datamunge_stats_cohen_kappa(table, sizes, 2, DATAMUNGE_STATS_KAPPA_QUADRATIC, &k));
  CHECK_NEAR(k.kappa, 0.4, 1e-15); /* two categories: every weighting agrees */
  CHECK_STATUS(datamunge_stats_cohen_kappa(table, ragged, 2, DATAMUNGE_STATS_KAPPA_LINEAR, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cohen kappa: count table must be square");
  CHECK_STATUS(datamunge_stats_cohen_kappa(zeros, sizes, 2, DATAMUNGE_STATS_KAPPA_LINEAR, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cohen kappa: count table is empty");
  CHECK_STATUS(datamunge_stats_cohen_kappa(table, sizes, 1, DATAMUNGE_STATS_KAPPA_LINEAR, &k),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Cohen kappa: invalid categories or weight mode");

  /* Fleiss: three unanimous items and one split item; P = (3 + 0) / 4 = .75, pe = 1/3. */
  CHECK_OK(datamunge_stats_fleiss_kappa(fl, fs, 4, &k));
  CHECK_NEAR(k.observed_agreement, 0.75, 1e-15);
  CHECK_NEAR(k.expected_agreement, 1.0 / 3.0, 1e-15);
  CHECK_NEAR(k.kappa, (0.75 - 1.0 / 3.0) / (1 - 1.0 / 3.0), 1e-15);
  CHECK_STATUS(datamunge_stats_fleiss_kappa(table, ragged, 2, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fleiss kappa: ragged rating table");
  CHECK_STATUS(datamunge_stats_fleiss_kappa(fl, fs, 0, &k), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fleiss kappa: need items and at least two categories");

  /* Constant offset: zero spread, all limits at the bias. */
  CHECK_OK(datamunge_stats_bland_altman(x, 5, y, 5, .95, .95, &b));
  CHECK_NEAR(b.bias, -0.5, 1e-15);
  CHECK(b.difference_sd == 0 && b.limits.first == b.bias && b.upper_interval.second == b.bias);
  CHECK_OK(datamunge_stats_bland_altman(x, 5, w, 5, .95, .95, &b));
  CHECK(b.limits.first < b.bias && b.bias < b.limits.second);
  CHECK(b.bias_interval.first < b.bias && b.lower_interval.first < b.limits.first);
  CHECK_STATUS(datamunge_stats_bland_altman(x, 5, w, 4, .95, .95, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "agreement: measurement vectors must have equal lengths");

  CHECK_OK(datamunge_stats_lin_concordance(x, 5, x, 5, .95, &l));
  CHECK(l.concordance == 1 && l.standard_error == 0 && l.interval.first == 1);
  CHECK_OK(datamunge_stats_lin_concordance(x, 5, w, 5, .95, &l));
  CHECK(l.concordance > 0.97 && l.concordance < 1);
  CHECK(l.interval.first < l.concordance && l.concordance < l.interval.second);
  {
    const double c[3] = {2, 2, 2};
    CHECK_STATUS(datamunge_stats_lin_concordance(c, 3, c, 3, .95, &l), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Lin concordance: zero concordance denominator");
  }
  return check_finish();
}
