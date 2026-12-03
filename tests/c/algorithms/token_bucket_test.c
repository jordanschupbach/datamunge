/* C tests for datamunge/algorithms/token_bucket.h */
#include <datamunge/algorithms/token_bucket.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_TokenBucket b;
  datamunge_algorithms_TokenBucketStep s;
  CHECK_OK(datamunge_algorithms_TokenBucket_init(&b, 3, 1));
  CHECK(b.tokens == 3 && b.last == 0);
  CHECK_OK(datamunge_algorithms_TokenBucket_consume(&b, 0, 2, &s));
  CHECK(s.consumed && s.before == 3 && s.refilled == 0 && s.after == 1 && s.cost == 2);
  CHECK_OK(datamunge_algorithms_TokenBucket_consume(&b, 0.5, 2, &s));
  CHECK(!s.consumed && s.available == 1.5 && s.after == 1.5 && s.previous_time == 0);
  CHECK_OK(datamunge_algorithms_TokenBucket_peek(&b, 100, &s));
  CHECK(s.after == 3 && s.refilled == 1.5 && s.cost == 0 && !s.consumed); /* saturated at capacity */
  CHECK_STATUS(datamunge_algorithms_TokenBucket_peek(&b, 99, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "token bucket monotone finite time");
  CHECK(b.last == 100 && b.tokens == 3); /* unchanged */
  CHECK_STATUS(datamunge_algorithms_TokenBucket_consume(&b, 101, -1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "token bucket finite nonnegative cost");
  CHECK_STATUS(datamunge_algorithms_TokenBucket_consume(&b, NAN, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_TokenBucket_init(&b, -1, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "token bucket finite nonnegative configuration");
  /* Huge elapsed credit saturates without overflow. */
  CHECK_OK(datamunge_algorithms_TokenBucket_init(&b, 1, 1e300));
  CHECK_OK(datamunge_algorithms_TokenBucket_consume(&b, 0, 1, &s));
  CHECK_OK(datamunge_algorithms_TokenBucket_consume(&b, 1e300, 1, &s));
  CHECK(s.consumed && s.available == 1 && s.after == 0);
  return check_finish();
}
