/** @file elementary_test.c
 *  @brief C tests for datamunge/algorithms/elementary.h.
 */
#include "../check.h"

#include <datamunge/algorithms/elementary.h>

int main(void) {
  const datamunge_algorithms_AlphaBetaCoefficients mm = datamunge_algorithms_alpha_max_beta_min_minimax();
  CHECK_NEAR(mm.alpha, 0.96043387010342, 1e-13);
  CHECK_NEAR(mm.beta, 0.397824734759316, 1e-13);
  const datamunge_algorithms_AlphaBetaCoefficients nu = datamunge_algorithms_alpha_max_beta_min_no_underestimate();
  CHECK(nu.alpha == 1.0);
  CHECK_NEAR(nu.beta, sqrt(2.0) - 1.0, 1e-15);
  const datamunge_algorithms_AlphaBetaCoefficients ls = datamunge_algorithms_alpha_max_beta_min_least_squares();
  CHECK(ls.alpha > 0.9 && ls.alpha < 1.0 && ls.beta > 0.3 && ls.beta < 0.5);

  CHECK(datamunge_algorithms_alpha_max_beta_min(3.0, -4.0) == mm.alpha * 4.0 + mm.beta * 3.0);
  CHECK_NEAR(datamunge_algorithms_alpha_max_beta_min(3.0, 4.0), 5.0, 5.0 * 0.0396);
  const datamunge_algorithms_AlphaBetaCoefficients unit = {1.0, 0.5};
  CHECK(datamunge_algorithms_alpha_max_beta_min_with_coefficients(-2.0, 1.0, unit) == 2.5);

  /* Minimax: equal over- and underestimate, peak error about 3.96%. */
  const datamunge_algorithms_AlphaBetaErrorRange e = datamunge_algorithms_alpha_max_beta_min_error(mm);
  CHECK_NEAR(1.0 - e.min_ratio, e.max_ratio - 1.0, 1e-12);
  CHECK_NEAR(e.peak_error, 0.0395661298965, 1e-12);
  const datamunge_algorithms_AlphaBetaErrorRange en = datamunge_algorithms_alpha_max_beta_min_error(nu);
  CHECK(en.min_ratio >= 1.0 - 1e-15);

  datamunge_algorithms_AlphaBetaCoefficients lines[4];
  CHECK_OK(datamunge_algorithms_alpha_max_beta_min_polygon(1, lines));
  CHECK_NEAR(lines[0].alpha, mm.alpha, 1e-15);
  CHECK_NEAR(lines[0].beta, mm.beta, 1e-15);
  CHECK_OK(datamunge_algorithms_alpha_max_beta_min_polygon(4, lines));
  double est = 0.0;
  CHECK_OK(datamunge_algorithms_alpha_max_beta_min_lines(3.0, 4.0, lines, 4, &est));
  CHECK_NEAR(est, 5.0, 5.0 * 0.003);
  CHECK_STATUS(datamunge_algorithms_alpha_max_beta_min_polygon(0, lines), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alpha_max_beta_min_polygon: lines must be at least 1");
  CHECK_STATUS(datamunge_algorithms_alpha_max_beta_min_lines(3.0, 4.0, lines, 0, &est), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "alpha_max_beta_min: need at least one line");
  return check_finish();
}
