/** @file leaky_bucket_test.c
 *  @brief C tests for the leaky-bucket meter. */
#include <datamunge/algorithms/leaky_bucket.h>
#include <math.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_LeakyBucket b;
  CHECK_STATUS(datamunge_algorithms_LeakyBucket_init(&b, 0.0, 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "leaky bucket capacity/rate");
  CHECK_OK(datamunge_algorithms_LeakyBucket_init(&b, 2.0, 0.5));
  datamunge_algorithms_LeakyBucketEvent e;
  CHECK_OK(datamunge_algorithms_LeakyBucket_add(&b, 0.0, 1.0, &e));
  CHECK(e.accepted && b.level == 1.0);
  CHECK_OK(datamunge_algorithms_LeakyBucket_add(&b, 0.0, 1.5, &e));
  CHECK(!e.accepted && e.after == 1.0);
  CHECK_OK(datamunge_algorithms_LeakyBucket_add(&b, 1.0, 1.5, &e));
  CHECK(e.accepted && e.leaked_level == 0.5 && b.level == 2.0 && e.previous_time == 0.0);
  double level;
  CHECK_OK(datamunge_algorithms_LeakyBucket_level(&b, 10.0, &level));
  CHECK(level == 0.0 && b.last == 10.0);
  CHECK_STATUS(datamunge_algorithms_LeakyBucket_add(&b, 9.0, 1.0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "leaky bucket requires ordered finite nonnegative events");
  CHECK_STATUS(datamunge_algorithms_LeakyBucket_add(&b, 11.0, -1.0, NULL), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_LeakyBucket w;
  CHECK_OK(datamunge_algorithms_LeakyBucket_init(&w, 1.0, 1.7e308));
  bool widened = false;
  CHECK(datamunge_algorithms_LeakyBucket_leak_value(&w, 1.7e308, &widened) == 0.0 && widened);

  const datamunge_algorithms_LeakyBucketArrival arr[] = {{0, 1}, {0, 1}, {0, 1}, {4, 1}};
  datamunge_algorithms_LeakyBucketTrace t;
  CHECK_OK(datamunge_algorithms_leaky_bucket_trace(2.0, 0.5, arr, 4, 1000000, &t));
  CHECK(t.event_count == 4 && t.accepted == 3 && t.rejected == 1 && t.captured_entries == 4);
  CHECK(!t.events[2].accepted && t.events[3].leaked_level == 0.0);
  datamunge_algorithms_LeakyBucketTrace_free(&t);
  CHECK(t.events == NULL);
  CHECK_STATUS(datamunge_algorithms_leaky_bucket_trace(2.0, 0.5, arr, 4, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "leaky bucket complete capture quota");
  const datamunge_algorithms_LeakyBucketArrival back[] = {{1, 1}, {0, 1}};
  CHECK_STATUS(datamunge_algorithms_leaky_bucket_trace(2.0, 0.5, back, 2, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_LeakyBucketTrace_free(NULL);
  return check_finish();
}
