/* C tests for datamunge/algorithms/hermite.h */
#include "../check.h"
#include <datamunge/algorithms/hermite.h>

int main(void) {
  /* f(x) = x^3 with exact slopes 3x^2: cubic Hermite reproduces it. */
  const double xs[] = {0.0, 1.0, 2.0, 4.0};
  const double ys[] = {0.0, 1.0, 8.0, 64.0};
  const double ms[] = {0.0, 3.0, 12.0, 48.0};
  const double q[] = {0.5, 1.5, 3.0, -1.0, 5.0};
  double out[5];
  datamunge_algorithms_HermiteEvaluation e;
  size_t i;
  CHECK_OK(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 4, 4, 1.5, &e));
  CHECK(e.interval == 1 && e.width == 1.0 && e.t == 0.5 && e.t2 == 0.25 && e.t3 == 0.125);
  CHECK_NEAR(e.value, 3.375, 1e-12);
  CHECK(!e.extrapolated);
  CHECK_OK(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 4, 4, 2.0, &e));
  CHECK(e.interval == 2 && e.value == 8.0);
  CHECK_OK(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 4, 4, -1.0, &e));
  CHECK(e.interval == 0 && e.extrapolated && e.value == -1.0);
  CHECK_OK(datamunge_algorithms_hermite_evaluate_many(xs, ys, ms, 4, 4, 4, q, 5, 0, out));
  for (i = 0; i < 5; ++i) CHECK_NEAR(out[i], q[i] * q[i] * q[i], 1e-9);
  CHECK_STATUS(datamunge_algorithms_hermite_evaluate_many(xs, ys, ms, 4, 4, 4, q, 5, 4, out), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hermite complete query limit");
  CHECK_STATUS(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 1, 1, 1, 0.0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hermite shape mismatch");
  CHECK_STATUS(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 3, 4, 0.0, &e), DATAMUNGE_INVALID_ARGUMENT);
  {
    const double bad[] = {0.0, 0.0, 1.0, 2.0};
    const double nanv[] = {0.0, NAN, 1.0, 2.0};
    const double wide[] = {-1e308, 1e308};
    const double z[] = {0.0, 0.0};
    CHECK_STATUS(datamunge_algorithms_hermite_evaluate(bad, ys, ms, 4, 4, 4, 0.0, &e), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Hermite nodes must strictly increase");
    CHECK_STATUS(datamunge_algorithms_hermite_evaluate(xs, nanv, ms, 4, 4, 4, 0.0, &e), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Hermite finite inputs required");
    CHECK_STATUS(datamunge_algorithms_hermite_evaluate(wide, z, z, 2, 2, 2, 0.0, &e), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "Hermite width overflow");
    CHECK_STATUS(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 4, 4, INFINITY, &e), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Hermite query must be finite");
    CHECK_STATUS(datamunge_algorithms_hermite_evaluate(xs, ys, ms, 4, 4, 4, 1e300, &e), DATAMUNGE_OVERFLOW);
    CHECK_STR(datamunge_last_error(), "Hermite evaluation overflow");
  }
  return check_finish();
}
