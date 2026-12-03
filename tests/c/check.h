/** @file check.h
 *  @brief Minimal assertions for the C tests (no framework; plain C17).
 *
 *  Each test is a program: call the CHECK macros, then `return check_finish();` from main.
 *  A failed check prints its location and the test continues; the exit status is 1 if any
 *  check failed. Exit status 77 means skipped (CTest SKIP_RETURN_CODE).
 */
#ifndef DATAMUNGE_TESTS_C_CHECK_H
#define DATAMUNGE_TESTS_C_CHECK_H

#include <datamunge/base/status.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static int check_failures = 0;
static int check_count = 0;

static void check_report(int ok, const char* file, int line, const char* what) {
  ++check_count;
  if (!ok) {
    ++check_failures;
    fprintf(stderr, "%s:%d: check failed: %s\n", file, line, what);
  }
}

/** @brief Checks a condition. */
#define CHECK(cond) check_report((cond) != 0, __FILE__, __LINE__, #cond)

/** @brief Checks that a call returns @p expected; on mismatch prints both and the last error. */
#define CHECK_STATUS(expr, expected)                                                            \
  do {                                                                                          \
    datamunge_status check_s_ = (expr);                                                         \
    check_report(check_s_ == (expected), __FILE__, __LINE__, #expr " == " #expected);           \
    if (check_s_ != (expected))                                                                 \
      fprintf(stderr, "  got %s (%s)\n", datamunge_status_name(check_s_), datamunge_last_error()); \
  } while (0)

/** @brief Checks that a call succeeds. */
#define CHECK_OK(expr) CHECK_STATUS(expr, DATAMUNGE_OK)

/** @brief Checks |a - b| <= tol. */
#define CHECK_NEAR(a, b, tol)                                                                   \
  do {                                                                                          \
    double check_a_ = (a), check_b_ = (b);                                                      \
    check_report(fabs(check_a_ - check_b_) <= (tol), __FILE__, __LINE__, #a " ~= " #b);         \
    if (!(fabs(check_a_ - check_b_) <= (tol))) fprintf(stderr, "  %.17g vs %.17g\n", check_a_, check_b_); \
  } while (0)

/** @brief Checks two NUL-terminated strings are equal. */
#define CHECK_STR(a, b)                                                                         \
  do {                                                                                          \
    const char *check_a_ = (a), *check_b_ = (b);                                                \
    int check_ok_ = check_a_ && check_b_ && strcmp(check_a_, check_b_) == 0;                    \
    check_report(check_ok_, __FILE__, __LINE__, #a " == " #b);                                  \
    if (!check_ok_) fprintf(stderr, "  \"%s\" vs \"%s\"\n", check_a_ ? check_a_ : "(null)", check_b_ ? check_b_ : "(null)"); \
  } while (0)

/** @brief Checks that @p haystack contains @p needle. */
#define CHECK_CONTAINS(haystack, needle)                                                        \
  do {                                                                                          \
    const char* check_h_ = (haystack);                                                          \
    int check_ok_ = check_h_ && strstr(check_h_, (needle)) != NULL;                             \
    check_report(check_ok_, __FILE__, __LINE__, #haystack " contains " #needle);                \
    if (!check_ok_) fprintf(stderr, "  \"%s\"\n", check_h_ ? check_h_ : "(null)");              \
  } while (0)

/** @brief Prints a summary; returns the process exit status. */
static int check_finish(void) {
  if (check_failures) fprintf(stderr, "%d of %d checks failed\n", check_failures, check_count);
  else printf("%d checks passed\n", check_count);
  return check_failures ? 1 : 0;
}

#endif /* DATAMUNGE_TESTS_C_CHECK_H */
