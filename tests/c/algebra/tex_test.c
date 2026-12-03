/** @file tex_test.c
 *  @brief C tests for TeX number and polynomial serialization (algebra/tex.h). */
#include "../check.h"

#include <datamunge/algebra/tex.h>
#include <datamunge/base/alloc.h>
#include <locale.h>

/** @brief tex_number(value, precision) as a freshly allocated string (NULL on failure). */
static char* number(double value, int precision) {
  char* out = NULL;
  size_t size = 0;
  if (datamunge_algebra_tex_number(value, precision, &out, &size) != DATAMUNGE_OK) return NULL;
  CHECK(strlen(out) == size);
  return out;
}

/** @brief Checks tex_number(value, precision) == expected. */
static void check_number(double value, int precision, const char* expected) {
  char* text = number(value, precision);
  CHECK_STR(text, expected);
  datamunge_free(text);
}

/** @brief Checks polynomial_tex == expected. */
static void check_poly(const double* c, size_t n, const char* var, int precision, const char* expected) {
  char* out = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algebra_polynomial_tex(c, n, var, strlen(var), precision, &out, &size));
  CHECK_STR(out, expected);
  CHECK(out && strlen(out) == size);
  datamunge_free(out);
}

int main(void) {
  const double p1[3] = {1.0, -1.0, 2.5}, p2[4] = {0.0, 0.0, 0.0, -1.0}, p3[2] = {-3.0, 0.0}, zero[2] = {0.0, 0.0};
  char* out = NULL;

  check_number(0.0, 6, "0");
  check_number(-0.0, 6, "0");
  check_number(NAN, 6, "\\mathrm{NaN}");
  check_number(INFINITY, 6, "\\infty");
  check_number(-INFINITY, 6, "-\\infty");
  check_number(1.5, 6, "1.5");
  check_number(-2.0, 6, "-2");
  check_number(1.0 / 3.0, 3, "0.333");
  check_number(123456789.0, 6, "1.23457 \\times 10^{8}");
  check_number(1.25e-7, 17, "1.2499999999999999 \\times 10^{-7}");
  check_number(1e100, 1, "1 \\times 10^{100}");

  check_poly(p1, 3, "x", 6, "2.5\\,{x}^{2} - x + 1");
  check_poly(p2, 4, "\\theta", 6, "-{\\theta}^{3}");
  check_poly(p3, 2, "h", 6, "-3");
  check_poly(zero, 2, "x", 6, "0");
  check_poly(NULL, 0, "x", 6, "0");

  CHECK_OK(datamunge_algebra_validate_tex_precision(1));
  CHECK_OK(datamunge_algebra_validate_tex_precision(17));
  CHECK_STATUS(datamunge_algebra_validate_tex_precision(0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "to_tex: precision must be between 1 and double's max_digits10");
  CHECK_STATUS(datamunge_algebra_tex_number(1.0, 18, &out, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algebra_polynomial_tex(p1, 3, "x", 1, 0, &out, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "to_tex: precision must be between 1 and double's max_digits10");
  CHECK_STATUS(datamunge_algebra_polynomial_tex(p1, 3, "", 0, 6, &out, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "to_tex: variable must not be empty");

  /* Locale independence: a comma decimal separator is not used. */
  if (setlocale(LC_NUMERIC, "de_DE.UTF-8") || setlocale(LC_NUMERIC, "de_DE.utf8") || setlocale(LC_NUMERIC, "de_DE")) {
    check_number(2.5, 6, "2.5");
    check_number(-1.25e-9, 6, "-1.25 \\times 10^{-9}");
    setlocale(LC_NUMERIC, "C");
  }
  return check_finish();
}
