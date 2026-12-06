#include <datamunge/base/alloc.h>
#include <datamunge/cad/predicates.h>
#include <stdlib.h>

#include "../check.h"

static void check_predicates(void) {
  CHECK(datamunge_cad_predicates_self_test());
  const double a[] = {0, 0}, b[] = {1, 1}, c[] = {2, 2};
  const double nudged[] = {2, nextafter(2, INFINITY)};
  int          sign     = 99;
  CHECK_OK(datamunge_cad_orient2d(a, b, c, &sign));
  CHECK(sign == 0);
  CHECK_OK(datamunge_cad_orient2d(a, b, nudged, &sign));
  CHECK(sign == 1);
  CHECK_OK(datamunge_cad_orient2d(b, a, nudged, &sign));
  CHECK(sign == -1);
  CHECK_STATUS(datamunge_cad_orient2d(NULL, b, c, &sign), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(sign == -1);

  const double x[] = {1, 0}, y[] = {0, 1}, neg_x[] = {-1, 0};
  const double circle[] = {0, -1}, inside_circle[] = {0, nextafter(-1, 0)},
               outside_circle[] = {0, nextafter(-1, -2)};
  CHECK_OK(datamunge_cad_in_circle(x, y, neg_x, circle, &sign));
  CHECK(sign == 0);
  CHECK_OK(datamunge_cad_in_circle(x, y, neg_x, inside_circle, &sign));
  CHECK(sign == 1);
  CHECK_OK(datamunge_cad_in_circle(x, y, neg_x, outside_circle, &sign));
  CHECK(sign == -1);

  const double origin[] = {0, 0, 0}, ex[] = {1, 0, 0}, ey[] = {0, 1, 0}, ez[] = {0, 0, 1};
  const double coplanar[] = {1, 1, 0}, sphere[] = {1, 1, 1};
  const double inside_sphere[]  = {1, 1, nextafter(1, 0)},
               outside_sphere[] = {1, 1, nextafter(1, 2)};
  CHECK_OK(datamunge_cad_orient3d(origin, ex, ey, coplanar, &sign));
  CHECK(sign == 0);
  CHECK_OK(datamunge_cad_orient3d(origin, ex, ey, ez, &sign));
  CHECK(sign == -1);
  CHECK_OK(datamunge_cad_in_sphere(origin, ex, ey, ez, sphere, &sign));
  CHECK(sign == 0);
  CHECK_OK(datamunge_cad_in_sphere(origin, ex, ey, ez, inside_sphere, &sign));
  CHECK(sign == -1);
  CHECK_OK(datamunge_cad_in_sphere(origin, ex, ey, ez, outside_sphere, &sign));
  CHECK(sign == 1);
}

static void check_expansion(void) {
  const double                      small = 1.0, large = ldexp(1.0, 60);
  const datamunge_cad_ExpansionView a = {&large, 1}, b = {&small, 1};
  datamunge_cad_Expansion           sum = {0}, difference = {0}, negative = {0};
  CHECK_OK(datamunge_cad_expansion_add(a, b, &sum));
  CHECK(sum.data && sum.count == 2);
  if (sum.data && sum.count == 2) {
    CHECK(sum.data[0] == small && sum.data[1] == large);
    const datamunge_cad_ExpansionView view = {sum.data, sum.count};
    CHECK_OK(datamunge_cad_expansion_subtract(view, a, &difference));
    const datamunge_cad_ExpansionView diff = {difference.data, difference.count};
    CHECK(difference.count == 1);
    CHECK_NEAR(datamunge_cad_expansion_estimate(diff), 1.0, 0);
    CHECK(datamunge_cad_expansion_sign(diff) == 1);
    CHECK_OK(datamunge_cad_expansion_negate(diff, &negative));
    CHECK(
        datamunge_cad_expansion_sign(
            (datamunge_cad_ExpansionView){negative.data, negative.count}) == -1);
  }
  datamunge_free(sum.data);
  datamunge_free(difference.data);
  datamunge_free(negative.data);

  const double            aa = 1.0 + ldexp(1.0, -30), bb = 1.0 + ldexp(1.0, -31);
  datamunge_cad_Expansion product = {0};
  CHECK_OK(datamunge_cad_expansion_multiply(
      (datamunge_cad_ExpansionView){&aa, 1}, (datamunge_cad_ExpansionView){&bb, 1}, &product));
  CHECK(product.data && product.count == 2);
  if (product.data && product.count == 2) {
    CHECK(product.data[0] == ldexp(1.0, -61));
    CHECK(product.data[1] == aa * bb);
  }
  datamunge_free(product.data);
}

typedef struct AllocationBudget {
  size_t remaining;
  size_t live;
} AllocationBudget;

static void* budget_allocate(size_t size, void* context) {
  AllocationBudget* budget = context;
  if (!budget->remaining)
    return NULL;
  --budget->remaining;
  void* pointer = malloc(size);
  if (pointer)
    ++budget->live;
  return pointer;
}

static void* budget_reallocate(void* pointer, size_t size, void* context) {
  if (!pointer)
    return budget_allocate(size, context);
  AllocationBudget* budget = context;
  if (!budget->remaining)
    return NULL;
  --budget->remaining;
  return realloc(pointer, size);
}

static void budget_release(void* pointer, void* context) {
  AllocationBudget* budget = context;
  --budget->live;
  free(pointer);
}

static void check_workspace_failures(void) {
  double components[65];
  for (size_t i = 0; i < sizeof(components) / sizeof(*components); ++i) {
    components[i] = ldexp(1.0, 4 * (int)i - 128);
  }
  const datamunge_cad_ExpansionView value  = {components, sizeof(components) / sizeof(*components)};
  AllocationBudget                  budget = {0};
  const datamunge_allocator         allocator = {
      budget_allocate, budget_reallocate, budget_release, &budget};
  datamunge_set_allocator(&allocator);
  size_t complete = 0;
  for (size_t limit = 0; limit < 100; ++limit) {
    budget.remaining               = limit;
    datamunge_cad_Expansion result = {NULL, 99};
    const datamunge_status  status = datamunge_cad_expansion_multiply(value, value, &result);
    if (status == DATAMUNGE_OK) {
      complete = limit;
      CHECK(
          datamunge_cad_expansion_sign((datamunge_cad_ExpansionView){result.data, result.count}) ==
          1);
      datamunge_free(result.data);
    } else {
      CHECK(status == DATAMUNGE_NO_MEMORY && result.data == NULL && result.count == 99);
    }
    CHECK(budget.live == 0);
    if (complete)
      break;
  }
  datamunge_set_allocator(NULL);
  CHECK(complete > 1);
}

int main(void) {
  check_predicates();
  check_expansion();
  check_workspace_failures();
  return check_finish();
}
