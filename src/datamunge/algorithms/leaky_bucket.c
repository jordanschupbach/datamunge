/** @file leaky_bucket.c
 *  @brief Lazy meter transitions and checked event capture (see leaky_bucket.h). */
#include <datamunge/algorithms/leaky_bucket.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Validates one proposed event. */
static datamunge_status lb_event(double now, double amount, double last) {
  if (!isfinite(now) || now < last || !isfinite(amount) || amount < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "leaky bucket requires ordered finite nonnegative events");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_LeakyBucket_init(datamunge_algorithms_LeakyBucket* self, double capacity,
                                                       double leak_rate) {
  if (!isfinite(capacity) || capacity <= 0 || !isfinite(leak_rate) || leak_rate < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "leaky bucket capacity/rate");
  self->capacity = capacity;
  self->leak_rate = leak_rate;
  self->level = 0;
  self->last = 0;
  return DATAMUNGE_OK;
}

double datamunge_algorithms_LeakyBucket_leak_value(const datamunge_algorithms_LeakyBucket* self, double now,
                                                   bool* widened) {
  const double elapsed = now - self->last, drain = elapsed * self->leak_rate, value = self->level - drain;
  if (isfinite(drain) && isfinite(value)) return 0. < value ? value : 0.;
  *widened = true;
  const long double wide = (long double)self->level - ((long double)now - self->last) * self->leak_rate;
  return (double)(0.L < wide ? wide : 0.L);
}

datamunge_status datamunge_algorithms_LeakyBucket_add(datamunge_algorithms_LeakyBucket* self, double now,
                                                      double amount, datamunge_algorithms_LeakyBucketEvent* event) {
  DATAMUNGE_TRY(lb_event(now, amount, self->last));
  datamunge_algorithms_LeakyBucketEvent e;
  memset(&e, 0, sizeof e);
  e.time = now;
  e.amount = amount;
  e.previous_time = self->last;
  e.before = self->level;
  e.leaked_level = datamunge_algorithms_LeakyBucket_leak_value(self, now, &e.widened);
  const double candidate = e.leaked_level + amount;
  e.accepted = isfinite(candidate) && candidate <= self->capacity;
  e.after = e.accepted ? candidate : e.leaked_level;
  self->level = e.after;
  self->last = now;
  if (event) *event = e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_LeakyBucket_level(datamunge_algorithms_LeakyBucket* self, double now,
                                                        double* out) {
  DATAMUNGE_TRY(lb_event(now, 0, self->last));
  bool widened = false;
  self->level = datamunge_algorithms_LeakyBucket_leak_value(self, now, &widened);
  self->last = now;
  *out = self->level;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_leaky_bucket_trace(double capacity, double rate,
                                                         const datamunge_algorithms_LeakyBucketArrival* arrivals,
                                                         size_t count, size_t max_entries,
                                                         datamunge_algorithms_LeakyBucketTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_LeakyBucket bucket;
  DATAMUNGE_TRY(datamunge_algorithms_LeakyBucket_init(&bucket, capacity, rate));
  if ((max_entries && count > max_entries) || count > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_LeakyBucketEvent))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "leaky bucket complete capture quota");
  double last = 0;
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(lb_event(arrivals[i].time, arrivals[i].amount, last));
    last = arrivals[i].time;
  }
  out->events = datamunge_alloc(count ? count * sizeof *out->events : 1);
  if (!out->events) return DATAMUNGE_NO_MEMORY;
  out->capacity = capacity;
  out->rate = rate;
  for (size_t i = 0; i < count; ++i) {
    datamunge_algorithms_LeakyBucketEvent* e = &out->events[i];
    (void)datamunge_algorithms_LeakyBucket_add(&bucket, arrivals[i].time, arrivals[i].amount, e);
    if (e->accepted) ++out->accepted;
    else ++out->rejected;
  }
  out->event_count = count;
  out->captured_entries = count;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_LeakyBucketTrace_free(datamunge_algorithms_LeakyBucketTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->events);
  memset(trace, 0, sizeof *trace);
}
