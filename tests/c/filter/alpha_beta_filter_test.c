/** @file alpha_beta_filter_test.c
 *  @brief C tests for datamunge/filter/alpha_beta_filter.h. */
#include <datamunge/filter/alpha_beta_filter.h>

#include "../check.h"

int main(void) {
  datamunge_filter_AlphaBetaFilter f;
  CHECK_OK(datamunge_filter_AlphaBetaFilter_init(&f, 0.5, 0.25, 1.0, 0.0, 1.0));
  /* x_pred = 1, residual = 1: x = 1.5, v = 1.25. */
  datamunge_filter_AlphaBetaFilter_update(&f, 2.0);
  CHECK(f.x == 1.5 && f.v == 1.25);
  /* A target moving exactly at the current velocity is tracked with zero residual. */
  datamunge_filter_AlphaBetaFilter g;
  CHECK_OK(datamunge_filter_AlphaBetaFilter_init(&g, 0.3, 0.1, 0.5, 0.0, 2.0));
  const double z[4] = {1.0, 2.0, 3.0, 4.0};
  datamunge_filter_AlphaBetaState st[4];
  datamunge_filter_AlphaBetaFilter_filter(&g, z, 4, st);
  for (int i = 0; i < 4; ++i) CHECK(st[i].position == z[i] && st[i].velocity == 2.0);

  CHECK_STATUS(datamunge_filter_AlphaBetaFilter_init(&f, 1.0, 0.1, 1.0, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlphaBetaFilter: alpha must be in (0, 1)");
  CHECK_STATUS(datamunge_filter_AlphaBetaFilter_init(&f, 0.5, 0.0, 1.0, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlphaBetaFilter: beta must be positive");
  CHECK_STATUS(datamunge_filter_AlphaBetaFilter_init(&f, 0.5, 0.1, -1.0, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlphaBetaFilter: dt must be positive");

  datamunge_filter_AlphaBetaGammaFilter h;
  CHECK_OK(datamunge_filter_AlphaBetaGammaFilter_init(&h, 0.5, 0.4, 0.1, 1.0, 0.0, 0.0, 2.0));
  /* Constant acceleration 2 from rest: z(t) = t^2 is tracked exactly. */
  const double zz[3] = {1.0, 4.0, 9.0};
  datamunge_filter_AlphaBetaGammaState s3[3];
  datamunge_filter_AlphaBetaGammaFilter_filter(&h, zz, 3, s3);
  CHECK(s3[0].position == 1.0 && s3[0].velocity == 2.0 && s3[0].acceleration == 2.0);
  CHECK(s3[2].position == 9.0 && s3[2].velocity == 6.0 && s3[2].acceleration == 2.0);
  CHECK_STATUS(datamunge_filter_AlphaBetaGammaFilter_init(&h, 0.5, 0.4, 0.0, 1.0, 0, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlphaBetaGammaFilter: gamma must be positive");
  CHECK_STATUS(datamunge_filter_AlphaBetaGammaFilter_init(&h, 0.5, 0.4, 0.1, 0.0, 0, 0, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "AlphaBetaGammaFilter: dt must be positive");
  return check_finish();
}
