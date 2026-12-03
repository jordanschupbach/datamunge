/** @file weak_iv_test.c
 *  @brief C tests for weak-instrument-robust IV inference. */
#include <datamunge/causal/weak_iv.h>
#include <math.h>
#include "../check.h"

int main(void) {
  enum { N = 40 };
  double y[N], d[N], z[N], z2[2 * N], x[N];
  unsigned s = 12345u;
  for (int i = 0; i < N; ++i) {
    s = s * 1103515245u + 12345u;
    const double u = (double)((s >> 8) % 1000) / 1000.0 - 0.5;
    s = s * 1103515245u + 12345u;
    const double e = (double)((s >> 8) % 1000) / 1000.0 - 0.5;
    z[i] = (double)(i % 7) - 3;
    x[i] = (double)(i % 5);
    d[i] = 0.8 * z[i] + u;
    y[i] = 2.0 * d[i] + 0.5 * x[i] + u + 0.3 * e;
    z2[2 * i] = z[i];
    z2[2 * i + 1] = 2 * z[i];
  }
  datamunge_causal_WeakIvInference r;
  CHECK_OK(datamunge_causal_weak_iv_inference(y, N, d, N, z, N, 1, x, N, 1, NULL, &r));
  CHECK(r.df1 == 1 && r.df2 == N - 1 - 2);
  CHECK(r.first_stage_f > 10);
  CHECK(fabs(r.tsls.estimate - 2.0) < 0.5);
  CHECK(r.tsls.k == 1.0);
  CHECK(r.tsls.lower < r.tsls.estimate && r.tsls.estimate < r.tsls.upper);
  CHECK(r.ar_set.shape == DATAMUNGE_CAUSAL_CONFIDENCE_SET_INTERVAL && r.ar_set.piece_count == 1);
  CHECK(r.ar_set.pieces[0][0] < 2.0 && 2.0 < r.ar_set.pieces[0][1]);
  CHECK(r.ar_p_value < 0.05); /* null 0 is rejected */
  /* just identified: LIML equals 2SLS (k = 1 up to rounding) */
  CHECK_NEAR(r.liml.k, 1.0, 1e-9);
  CHECK_NEAR(r.liml.estimate, r.tsls.estimate, 1e-8);

  datamunge_causal_WeakIvOptions o = datamunge_causal_WeakIvOptions_default();
  CHECK(o.alpha == 0.05 && o.intercept && o.null_value == 0);
  o.null_value = r.tsls.estimate;
  CHECK_OK(datamunge_causal_weak_iv_inference(y, N, d, N, z, N, 1, NULL, 0, 0, &o, &r));
  CHECK(r.ar_p_value > 0.5);

  CHECK_STATUS(datamunge_causal_weak_iv_inference(y, N, d, N, z2, N, 2, NULL, 0, 0, NULL, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "weak_iv_inference: collinear instruments");
  CHECK_STATUS(datamunge_causal_weak_iv_inference(y, N, d, N - 1, z, N, 1, NULL, 0, 0, NULL, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "weak_iv_inference: input sizes differ or no instruments");
  CHECK_STATUS(datamunge_causal_weak_iv_inference(y, 3, d, 3, z, 3, 1, NULL, 0, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "weak_iv_inference: too few observations");
  o.alpha = 1;
  CHECK_STATUS(datamunge_causal_weak_iv_inference(y, N, d, N, z, N, 1, NULL, 0, 0, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  y[3] = NAN;
  CHECK_STATUS(datamunge_causal_weak_iv_inference(y, N, d, N, z, N, 1, NULL, 0, 0, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "weak_iv_inference: inputs must be finite");
  return check_finish();
}
