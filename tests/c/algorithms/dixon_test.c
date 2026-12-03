/** @file dixon_test.c
 *  @brief The C Dixon kernels: collection, elimination, dependencies, factor and errors. */
#include <datamunge/algorithms/dixon.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_DixonCollection c;
  CHECK_OK(datamunge_algorithms_dixon_collect(84923, 4, 200, 0, &c));
  CHECK(c.start == 292 && c.scanned == 200 && c.base_size == 4 && c.base[3] == 7);
  for (size_t r = 0; r < c.relation_count; ++r) {
    uint64_t v = 1;
    for (size_t p = 0; p < c.base_size; ++p)
      for (unsigned e = 0; e < c.exponents[r * c.base_size + p]; ++e) v *= c.base[p];
    CHECK(v == c.relations[r].residue);
    CHECK(c.relations[r].x == c.start + c.relations[r].offset);
  }
  datamunge_algorithms_DixonCollection_free(&c);
  CHECK(c.base == NULL);

  uint64_t f = 0;
  CHECK_OK(datamunge_algorithms_dixon_factor(84923, 8, &f));
  CHECK(f == 163 || f == 521);
  datamunge_algorithms_DixonTrace t;
  CHECK_OK(datamunge_algorithms_dixon_factor_trace(84923, 8, 2000000, 0, &t));
  CHECK(t.factor == f && t.dependency_count >= 1 && t.collection.relation_count == 9 && t.rank <= 8);
  const datamunge_algorithms_DixonDependency* d = &t.dependencies[t.dependency_count - 1];
  CHECK(d->index_count >= 1 && (d->gcd_minus == f || d->gcd_plus == f));
  for (size_t p = 0; p < t.collection.base_size; ++p) CHECK(t.exponent_sums[(t.dependency_count - 1) * 8 + p] % 2 == 0);
  datamunge_algorithms_DixonTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_dixon_factor(1, 4, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Dixon needs n>=2 and 1<=base_size<=4096");
  CHECK_STATUS(datamunge_algorithms_dixon_collect(UINT64_MAX, 4, SIZE_MAX, 0, &c), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Dixon candidate endpoint overflow");
  CHECK_STATUS(datamunge_algorithms_dixon_factor_trace(84923, 8, 2000000, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Dixon capture cap exceeded");
  CHECK(t.dependencies == NULL);
  return check_finish();
}
