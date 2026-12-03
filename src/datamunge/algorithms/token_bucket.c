/** @file token_bucket.c
 *  @brief Lazy-refill token bucket (C port of token_bucket.cpp). */
#include <datamunge/algorithms/token_bucket.h>
#include <math.h>
#include <string.h>

datamunge_status datamunge_algorithms_TokenBucket_init(datamunge_algorithms_TokenBucket* b, double capacity,
                                                       double rate) {
  if (!isfinite(capacity) || !isfinite(rate) || capacity < 0 || rate < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token bucket finite nonnegative configuration");
  b->capacity = capacity;
  b->rate = rate;
  b->tokens = capacity;
  b->last = 0;
  return DATAMUNGE_OK;
}

static datamunge_status refill(datamunge_algorithms_TokenBucket* b, double now,
                               datamunge_algorithms_TokenBucketStep* s) {
  double elapsed;
  if (!isfinite(now) || now < b->last)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token bucket monotone finite time");
  memset(s, 0, sizeof *s);
  s->time = now;
  s->previous_time = b->last;
  s->before = b->tokens;
  elapsed = now - b->last;
  if (b->rate > 0 && elapsed > 0) {
    long double credit = (long double)elapsed * b->rate;
    if (credit >= (long double)b->capacity - b->tokens) {
      b->tokens = b->capacity;
    } else {
      double t = b->tokens + elapsed * b->rate;
      b->tokens = t < b->capacity ? t : b->capacity; /* std::min(capacity, t) */
    }
  }
  b->last = now;
  s->refilled = b->tokens - s->before;
  s->available = s->after = b->tokens;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_TokenBucket_consume(datamunge_algorithms_TokenBucket* b, double now, double cost,
                                                          datamunge_algorithms_TokenBucketStep* out) {
  datamunge_algorithms_TokenBucketStep s;
  if (!isfinite(cost) || cost < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "token bucket finite nonnegative cost");
  DATAMUNGE_TRY(refill(b, now, &s));
  s.cost = cost;
  if (b->tokens >= cost) {
    b->tokens -= cost;
    s.consumed = true;
  }
  s.after = b->tokens;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_TokenBucket_peek(datamunge_algorithms_TokenBucket* b, double now,
                                                       datamunge_algorithms_TokenBucketStep* out) {
  return refill(b, now, out);
}
