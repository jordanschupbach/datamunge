/** @file tex_test.c
 *  @brief Checks TeX composition and escaping through the C API.
 */
#include "check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/tex.h>

static void check_fragment(char* actual, size_t size, datamunge_text expected) {
  CHECK(actual != NULL);
  CHECK(size == expected.size);
  if (actual && size == expected.size) {
    CHECK(memcmp(actual, expected.data, size) == 0);
    CHECK(actual[size] == '\0');
  }
  datamunge_free(actual);
}

int main(void) {
  const datamunge_text x = datamunge_text_of("x+y");
  const datamunge_text label = datamunge_text_of("i");
  const struct {
    datamunge_status (*compose)(datamunge_text, datamunge_text, char**, size_t*);
    const char* expected;
  } labeled[] = {
      {datamunge_tex_underset, "\\underset{i}{x+y}"},
      {datamunge_tex_overset, "\\overset{i}{x+y}"},
      {datamunge_tex_underbrace, "\\underbrace{x+y}_{i}"},
      {datamunge_tex_overbrace, "\\overbrace{x+y}^{i}"},
      {datamunge_tex_subscript, "{x+y}_{i}"},
      {datamunge_tex_superscript, "{x+y}^{i}"},
      {datamunge_tex_frac, "\\frac{x+y}{i}"},
      {datamunge_tex_concat, "x+yi"},
  };
  const struct {
    datamunge_status (*compose)(datamunge_text, char**, size_t*);
    const char* expected;
  } wrapped[] = {
      {datamunge_tex_sqrt, "\\sqrt{x+y}"},
      {datamunge_tex_display, "$$\nx+y\n$$"},
      {datamunge_tex_inline_math, "$x+y$"},
      {datamunge_tex_text, "\\text{x+y}"},
  };
  for (size_t i = 0; i < sizeof(labeled) / sizeof(*labeled); ++i) {
    char* out = NULL;
    size_t size = 0;
    CHECK_OK(labeled[i].compose(x, label, &out, &size));
    check_fragment(out, size, datamunge_text_of(labeled[i].expected));
  }
  for (size_t i = 0; i < sizeof(wrapped) / sizeof(*wrapped); ++i) {
    char* out = NULL;
    size_t size = 0;
    CHECK_OK(wrapped[i].compose(x, &out, &size));
    check_fragment(out, size, datamunge_text_of(wrapped[i].expected));
  }

  char* out = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_tex_delimit(x, datamunge_text_of("\\langle"), datamunge_text_of("."),
                                &out, &size));
  check_fragment(out, size, datamunge_text_of("\\left\\langle x+y \\right."));
  const datamunge_text literal = datamunge_text_of("\\{}$&#%_^~\r\n\t caf\xc3\xa9");
  CHECK_OK(datamunge_tex_text(literal, &out, &size));
  check_fragment(out, size,
      datamunge_text_of("\\text{\\textbackslash{}\\{\\}\\$\\&\\#\\%\\_"
                        "\\textasciicircum{}\\textasciitilde{}    caf\xc3\xa9}"));

  const datamunge_text empty = datamunge_text_n(NULL, 0);
  const datamunge_text bytes = datamunge_text_n("a\0a", 3);
  const datamunge_text needle = datamunge_text_n("\0a", 2);
  CHECK_OK(datamunge_tex_concat(empty, empty, &out, &size));
  check_fragment(out, size, datamunge_text_of(""));
  CHECK_OK(datamunge_tex_text(bytes, &out, &size));
  check_fragment(out, size, datamunge_text_n("\\text{a\0a}", 10));
  CHECK_OK(datamunge_tex_frac(bytes, needle, &out, &size));
  check_fragment(out, size, datamunge_text_n("\\frac{a\0a}{\0a}", 14));
  CHECK(datamunge_tex_equal(bytes, datamunge_text_n("a\0a", 3)));
  CHECK(!datamunge_tex_equal(bytes, datamunge_text_n("a\0b", 3)));
  CHECK(!datamunge_tex_equal(bytes, datamunge_text_of("a")));
  CHECK(datamunge_tex_equal(empty, datamunge_text_of("")));
  CHECK(datamunge_tex_find(bytes, needle, 0) == 1);
  CHECK(datamunge_tex_find(bytes, datamunge_text_of("a"), 1) == 2);
  CHECK(datamunge_tex_find(bytes, datamunge_text_of("b"), 0) == SIZE_MAX);
  CHECK(datamunge_tex_find(bytes, needle, 2) == SIZE_MAX);
  CHECK(datamunge_tex_find(bytes, empty, 3) == 3);
  CHECK(datamunge_tex_find(bytes, empty, SIZE_MAX) == SIZE_MAX);
  CHECK(datamunge_tex_find(empty, empty, 0) == 0);
  CHECK_STATUS(datamunge_tex_text(empty, NULL, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_tex_concat(x, empty, NULL, &size), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_tex_text(empty, &out, NULL));
  CHECK_STR(out, "\\text{}");
  datamunge_free(out);
  return check_finish();
}
