/** @file text_locale_test.c
 *  @brief Locale-independent number formatting and parsing in base/text: under a locale whose
 *         decimal separator is ',' (de_DE), output still uses '.', and parsing reads '.' and
 *         never ','. Skips (exit 77) when no de_DE locale is installed. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <errno.h>
#include <float.h>
#include <locale.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../check.h"

/** @brief Switches LC_NUMERIC to de_DE; returns 0 when no such locale exists. */
static int enter_german(void) {
  return setlocale(LC_NUMERIC, "de_DE.UTF-8") || setlocale(LC_NUMERIC, "de_DE.utf8") ||
         setlocale(LC_NUMERIC, "de_DE");
}

static char formatted[512];
static const char* fmt_g(const char* format, double v) {
  datamunge_text_snprintf(formatted, sizeof formatted, format, v);
  return formatted;
}

static datamunge_status err_with(double v) {
  return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "x = %g outside [%.2f, %.1e]", v, 0.25, 1500.0);
}

/** @brief Every check, run once per locale; results must not depend on it. */
static void run_checks(void) {
  const char* grouping = "%'.1f";
  char buf[64], *end = NULL;
  /* formatting conversions */
  CHECK_STR(fmt_g("%g", 0.1), "0.1");
  CHECK_STR(fmt_g("%.17g", 0.1), "0.10000000000000001");
  CHECK_STR(fmt_g("%e", 1.5), "1.500000e+00");
  CHECK_STR(fmt_g("%f", -2.25), "-2.250000");
  CHECK_STR(fmt_g("%a", 1.5), "0x1.8p+0");
  CHECK_STR(fmt_g("%#.0f", 3.0), "3.");
  CHECK_STR(fmt_g("%10.3f|", 3.14159), "     3.142|");
  CHECK_STR(fmt_g("%-10.3f|", 3.14159), "3.142     |");
  CHECK_STR(fmt_g("%+010.2f", 3.14159), "+000003.14");
  CHECK_STR(fmt_g("%015a", 1.5), "0x00000001.8p+0");
  CHECK_STR(fmt_g("%08.2f", -INFINITY), "    -inf");
  CHECK_STR(fmt_g("%G", 1e-10), "1E-10");
  CHECK_STR(fmt_g(grouping, 1234567.5), "1234567.5"); /* POSIX flag: no grouping in C */
  datamunge_text_snprintf(buf, sizeof buf, "%.3Lf", 2.5L);
  CHECK_STR(buf, "2.500");
  /* text arguments are copied untouched, mixed formats */
  datamunge_text_snprintf(buf, sizeof buf, "%s=%.1f;%d,%zu", "a,b", 0.5, -3, (size_t)7);
  CHECK_STR(buf, "a,b=0.5;-3,7");
  /* truncation and length */
  CHECK(datamunge_text_snprintf(buf, 4, "%.3f", 1.0) == 5);
  CHECK_STR(buf, "1.0");
  CHECK(datamunge_text_snprintf(NULL, 0, "%g", 0.5) == 3);
  char wide[320];
  CHECK(datamunge_text_snprintf(wide, sizeof wide, "%0300d", 7) == 300);
  CHECK_STR(wide + 293, "0000007");
  CHECK(datamunge_text_snprintf(wide, sizeof wide, "%.*f", 280, 0.5) == 282);
  CHECK(memcmp(wide, "0.500", 5) == 0 && wide[281] == '0' && wide[282] == '\0');
  const char* invalid = "%y"; /* through a variable: not a valid printf format */
  CHECK(datamunge_text_snprintf(buf, sizeof buf, invalid, 1.0) < 0);

  /* the growable buffer and error messages */
  datamunge_text_buffer b = {0};
  char* out = NULL;
  datamunge_text_appendf(&b, "[%g, %.2e]", 0.5, 1234.5);
  CHECK_OK(datamunge_text_take(&b, &out));
  CHECK_STR(out, "[0.5, 1.23e+03]");
  datamunge_free(out);
  CHECK_STATUS(err_with(0.75), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "x = 0.75 outside [0.25, 1.5e+03]");

  /* shortest round trip */
  datamunge_text_format_double(0.1, buf, sizeof buf);
  CHECK_STR(buf, "0.1");
  datamunge_text_format_double(-1.25e-7, buf, sizeof buf);
  CHECK_STR(buf, "-1.25e-07");
  datamunge_text_format_double(123456.75, buf, sizeof buf);
  CHECK_STR(buf, "123456.75");

  /* parsing: '.' accepted, ',' never */
  CHECK(datamunge_text_strtod("2.5", &end) == 2.5 && *end == '\0');
  CHECK(datamunge_text_strtod("1,5", &end) == 1.0 && strcmp(end, ",5") == 0);
  CHECK(datamunge_text_strtod("  -0.125e2xyz", &end) == -12.5 && strcmp(end, "xyz") == 0);
  CHECK(datamunge_text_strtod("0x1.8p1", &end) == 3.0 && *end == '\0');
  CHECK(datamunge_text_strtod(".5,7", &end) == 0.5 && strcmp(end, ",7") == 0);
  CHECK(datamunge_text_strtod("1.5.6", &end) == 1.5 && strcmp(end, ".6") == 0);
  CHECK(isinf(datamunge_text_strtod("-Infinity", &end)) && *end == '\0');
  CHECK(isnan(datamunge_text_strtod("nan(1)", &end)) && *end == '\0');
  const char* none = " ,5";
  CHECK(datamunge_text_strtod(none, &end) == 0.0 && end == none);
  CHECK(datamunge_text_strtod(".", &end) == 0.0);
  errno = 0;
  CHECK(isinf(datamunge_text_strtod("1.5e999", &end)) && errno == ERANGE && *end == '\0');
  errno = 0;
  CHECK(datamunge_text_strtod("2.25e-999", &end) == 0.0 && errno == ERANGE);
  errno = 0;
  CHECK(datamunge_text_strtod("4.9e-324", NULL) == 4.9e-324);
  CHECK(datamunge_text_strtof("0x1.8p1", &end) == 3.0f && *end == '\0');
  CHECK(datamunge_text_strtof("1,5", &end) == 1.0f && strcmp(end, ",5") == 0);
  CHECK(datamunge_text_strtof("1.000000059604644775390625000001", &end) == nextafterf(1.0f, 2.0f) &&
        *end == '\0');
  errno = 0;
  CHECK(isinf(datamunge_text_strtof("1.5e99", &end)) && errno == ERANGE && *end == '\0');
  /* long input (heap copy in non-'.' locales) */
  char longnum[400];
  memset(longnum, '0', sizeof longnum);
  longnum[0] = '1';
  longnum[1] = '.';
  strcpy(longnum + 300, "5,9");
  CHECK(datamunge_text_strtod(longnum, &end) == 1.0 && strcmp(end, ",9") == 0);
  CHECK(datamunge_text_strtof(longnum, &end) == 1.0f && strcmp(end, ",9") == 0);
  /* every double survives format -> parse */
  uint64_t s = 0x9E3779B97F4A7C15u;
  int mismatches = 0;
  for (int i = 0; i < 20000; ++i) {
    double v;
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    memcpy(&v, &s, sizeof v);
    if (!isfinite(v)) continue;
    datamunge_text_snprintf(buf, sizeof buf, i % 2 ? "%.17g" : "%a", v);
    if (strchr(buf, ',') || datamunge_text_strtod(buf, &end) != v || *end) ++mismatches;
    datamunge_text_format_double(v, buf, sizeof buf);
    if (strchr(buf, ',') || datamunge_text_strtod(buf, NULL) != v) ++mismatches;
  }
  CHECK(mismatches == 0);
}

int main(void) {
  char* saved = NULL;
  const char* current = setlocale(LC_NUMERIC, NULL);
  if (current) CHECK_OK(datamunge_text_dup(datamunge_text_of(current), &saved));

  run_checks(); /* C locale */
  if (!enter_german()) {
    fprintf(stderr, "de_DE locale not installed; skipping the de_DE half\n");
    datamunge_free(saved);
    return check_failures ? check_finish() : 77;
  }
  {
    char probe[16];
    snprintf(probe, sizeof probe, "%.1f", 0.5);
    CHECK_STR(probe, "0,5"); /* the plain C library does follow the locale */
  }
  run_checks(); /* de_DE: identical results */
  setlocale(LC_NUMERIC, saved ? saved : "C");
  datamunge_free(saved);
  return check_finish();
}
