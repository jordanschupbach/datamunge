/** @file karatsuba_test.c
 *  @brief C tests for decimal Karatsuba multiplication. */
#include <datamunge/algorithms/karatsuba.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <stdlib.h>
#include "../check.h"

static datamunge_text T(const char* s) {
  datamunge_text t = {s, strlen(s)};
  return t;
}

int main(void) {
  char* p = NULL;
  CHECK_OK(datamunge_algorithms_karatsuba_multiply(T("1234"), T("5678"), &p));
  CHECK_STR(p, "7006652");
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_karatsuba_multiply(T(""), T("0099"), &p));
  CHECK_STR(p, "0");
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_karatsuba_multiply(T("007"), T("6"), &p));
  CHECK_STR(p, "42");
  datamunge_free(p);
  CHECK_STATUS(datamunge_algorithms_karatsuba_multiply(T("12a"), T("1"), &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Karatsuba decimal input");
  CHECK(p == NULL);

  /* (10^40 - 1)^2 = 10^80 - 2*10^40 + 1, exercising recursion */
  char nines[41];
  memset(nines, '9', 40);
  nines[40] = '\0';
  datamunge_algorithms_KaratsubaOptions o = {1000000, 1000000, 1024};
  datamunge_algorithms_KaratsubaTrace t;
  CHECK_OK(datamunge_algorithms_karatsuba_trace(T(nines), T(nines), o, &t));
  char expect[81];
  memset(expect, '9', 39);
  expect[39] = '8';
  memset(expect + 40, '0', 39);
  expect[79] = '1';
  expect[80] = '\0';
  CHECK_STR(t.product, expect);
  CHECK(t.product_size == 80);
  CHECK(t.call_count == 4 && t.work.recursive_calls == 4 && t.work.schoolbook_leaves == 3 && t.work.max_depth == 1);
  CHECK(t.calls[0].parent == SIZE_MAX && t.calls[0].role == DATAMUNGE_ALGORITHMS_KARATSUBA_ROOT && !t.calls[0].leaf);
  CHECK(t.calls[0].split == 20 && t.calls[0].product_digits == 80);
  CHECK(t.calls[1].role == DATAMUNGE_ALGORITHMS_KARATSUBA_LOW && t.calls[3].role == DATAMUNGE_ALGORITHMS_KARATSUBA_SUM);
  datamunge_algorithms_KaratsubaTrace_free(&t);
  CHECK(t.product == NULL && t.calls == NULL);

  o.max_calls = 2;
  CHECK_STATUS(datamunge_algorithms_karatsuba_trace(T(nines), T(nines), o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Karatsuba actual recursion admission");
  CHECK(t.calls == NULL);
  o.max_calls = 0;
  o.max_input_digits = 79;
  CHECK_STATUS(datamunge_algorithms_karatsuba_trace(T(nines), T(nines), o, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Karatsuba complete input ceiling");
  datamunge_algorithms_KaratsubaTrace_free(NULL);
  return check_finish();
}
