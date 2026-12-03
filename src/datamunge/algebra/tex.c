/** @file tex.c
 *  @brief TeX serialization of numbers and polynomials (tex.h). */
#include <datamunge/algebra/tex.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

datamunge_status datamunge_algebra_validate_tex_precision(int precision) {
  if (precision < 1 || precision > DATAMUNGE_ALGEBRA_TEX_MAX_PRECISION)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_tex: precision must be between 1 and double's max_digits10");
  return DATAMUNGE_OK;
}

/** @brief Appends tex_number(value) to @p b (precision already validated). */
static void append_number(datamunge_text_buffer* b, double value, int precision) {
  char text[64];
  char* exponent;
  if (isnan(value)) {
    datamunge_text_append(b, datamunge_text_of("\\mathrm{NaN}"));
    return;
  }
  if (isinf(value)) {
    datamunge_text_append(b, datamunge_text_of(value < 0 ? "-\\infty" : "\\infty"));
    return;
  }
  if (value == 0) {
    datamunge_text_append(b, datamunge_text_of("0"));
    return;
  }
  /* The C++ original printed in the classic locale. */
  datamunge_text_snprintf(text, sizeof text, "%.*g", precision, value);
  exponent = strpbrk(text, "eE");
  if (!exponent) {
    datamunge_text_append(b, datamunge_text_of(text));
    return;
  }
  *exponent = '\0';
  datamunge_text_appendf(b, "%s \\times 10^{%d}", text, atoi(exponent + 1));
}

/** @brief Hands over @p b as @p out, reporting its length through @p size (may be NULL). */
static datamunge_status take(datamunge_text_buffer* b, char** out, size_t* size) {
  const size_t n = b->size;
  DATAMUNGE_TRY(datamunge_text_take(b, out));
  if (size) *size = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_tex_number(double value, int precision, char** out, size_t* size) {
  datamunge_text_buffer b = {0};
  DATAMUNGE_TRY(datamunge_algebra_validate_tex_precision(precision));
  append_number(&b, value, precision);
  return take(&b, out, size);
}

datamunge_status datamunge_algebra_polynomial_tex(const double* coefficients, size_t size, const char* variable,
                                                  size_t variable_size, int precision, char** out, size_t* out_size) {
  datamunge_text_buffer b = {0};
  const datamunge_text var = datamunge_text_n(variable, variable_size);
  size_t degree;
  DATAMUNGE_TRY(datamunge_algebra_validate_tex_precision(precision));
  if (variable_size == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "to_tex: variable must not be empty");
  for (degree = size; degree-- > 0;) {
    const double coefficient = coefficients[degree];
    int negative;
    double magnitude;
    if (coefficient == 0) continue;
    negative = coefficient < 0;
    if (b.size != 0) datamunge_text_append(&b, datamunge_text_of(negative ? " - " : " + "));
    else if (negative) datamunge_text_append(&b, datamunge_text_of("-"));
    magnitude = fabs(coefficient);
    if (degree == 0 || magnitude != 1) {
      append_number(&b, magnitude, precision);
      if (degree != 0) datamunge_text_append(&b, datamunge_text_of("\\,"));
    }
    if (degree != 0) {
      if (degree == 1) {
        datamunge_text_append(&b, var);
      } else {
        datamunge_text_append(&b, datamunge_text_of("{"));
        datamunge_text_append(&b, var);
        datamunge_text_appendf(&b, "}^{%zu}", degree);
      }
    }
  }
  if (b.size == 0 && !b.failed) datamunge_text_append(&b, datamunge_text_of("0"));
  return take(&b, out, out_size);
}
