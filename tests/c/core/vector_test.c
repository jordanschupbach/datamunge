/* C tests for vector.h: R rounding, element-wise kernels, summaries, factor codes and the
 * seeded global generator. */
#include <datamunge/vector.h>

#include "../check.h"

int main(void) {
  /* R's round(): nearest to the stored value, ties to even */
  CHECK(datamunge_vector_round(2.5, 0) == 2);
  CHECK(datamunge_vector_round(3.5, 0) == 4);
  CHECK(datamunge_vector_round(0.15, 1) == 0.1);
  CHECK(datamunge_vector_round(1234.5678, -2) == 1200);
  CHECK(signbit(datamunge_vector_round(-0.4, 0)));
  double v[4] = {1, 4, 9, 16};
  datamunge_vector_unary_f64(DATAMUNGE_VECTOR_SQRT, v, 4);
  CHECK(v[0] == 1 && v[3] == 4);
  datamunge_vector_scalar_f64(DATAMUNGE_VECTOR_SUBTRACT, v, 4, 10, 1); /* 10 - x */
  CHECK(v[0] == 9 && v[3] == 6);
  datamunge_vector_pow_f64(v, 4, 2);
  CHECK(v[1] == 64);

  double seq[5];
  datamunge_vector_seql(0, 1, 5, seq);
  CHECK(seq[0] == 0 && seq[2] == 0.5 && seq[4] == 1);
  const double x[] = {3, 1, 4, 1, 5, 9};
  CHECK(datamunge_vector_sum(x, 6) == 23);
  CHECK_NEAR(datamunge_vector_mean(x, 6), 23.0 / 6, 1e-15);
  double m = 0;
  CHECK_OK(datamunge_vector_median(x, 6, &m));
  CHECK(m == 3.5);
  CHECK_OK(datamunge_vector_median(x, 5, &m));
  CHECK(m == 3);
  const double with_nan[] = {1, NAN, 2};
  CHECK_OK(datamunge_vector_median(with_nan, 3, &m));
  CHECK(isnan(m));
  CHECK(isnan(datamunge_vector_mean(x, 0)));
  CHECK_NEAR(datamunge_vector_sd(x, 6), 2.9944392908634274, 1e-15);
  CHECK(isnan(datamunge_vector_sd(x, 1)));

  const datamunge_text words[] = {{"b", 1}, {"a", 1}, {"b", 1}, {"", 0}, {"ab", 2}};
  int codes[5];
  CHECK_OK(datamunge_vector_factor(words, 5, codes));
  CHECK(codes[0] == 4 && codes[1] == 2 && codes[2] == 4 && codes[3] == 1 && codes[4] == 3);

  char text[32];
  datamunge_vector_scalar_text(-0.0, text, sizeof text);
  CHECK_STR(text, "0");
  datamunge_vector_scalar_text(0.1, text, sizeof text);
  CHECK_STR(text, "0.1");
  datamunge_vector_scalar_text(1e300, text, sizeof text);
  CHECK_STR(text, "1e+300");
  datamunge_vector_scalar_text(-INFINITY, text, sizeof text);
  CHECK_STR(text, "-Inf");

  /* the global generator replays after set_seed; the normal spare is reset too */
  double a[5], b[5];
  datamunge_vector_set_seed(42);
  CHECK_OK(datamunge_vector_rnorm(0, 1, 3, a));
  CHECK_OK(datamunge_vector_runif(-1, 1, 2, a + 3));
  datamunge_vector_set_seed(42);
  CHECK_OK(datamunge_vector_rnorm(0, 1, 3, b));
  CHECK_OK(datamunge_vector_runif(-1, 1, 2, b + 3));
  for (int i = 0; i < 5; ++i) CHECK(a[i] == b[i]);
  CHECK(a[3] >= -1 && a[3] < 1);

  const size_t shape[] = {3, 4, 5}, huge[] = {(size_t)1 << 40, (size_t)1 << 40};
  size_t size = 0;
  CHECK_OK(datamunge_vector_shape_size(shape, 3, &size));
  CHECK(size == 60);
  CHECK_STATUS(datamunge_vector_shape_size(huge, 2, &size), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "runif: tensor shape overflows");
  return check_finish();
}
