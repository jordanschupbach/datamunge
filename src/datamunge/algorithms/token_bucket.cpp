/// @file token_bucket.cpp
/// @brief C++ wrapper over the C lazy-refill token bucket (token_bucket.h).
#include <datamunge/algorithms/token_bucket.h>
#include <datamunge/algorithms/token_bucket.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Convert a C step record.
TokenBucketStep convert(const datamunge_algorithms_TokenBucketStep& s) {
  return {s.time, s.previous_time, s.before, s.refilled, s.available, s.cost, s.consumed, s.after};
}
} // namespace
TokenBucket::TokenBucket(double capacity, double rate) {
  datamunge_algorithms_TokenBucket b{};
  base::check(datamunge_algorithms_TokenBucket_init(&b, capacity, rate));
  capacity_ = b.capacity;
  rate_     = b.rate;
  tokens_   = b.tokens;
  last_     = b.last;
}
TokenBucketStep TokenBucket::refill(double now) {
  datamunge_algorithms_TokenBucket     b{capacity_, rate_, tokens_, last_};
  datamunge_algorithms_TokenBucketStep s{};
  base::check(datamunge_algorithms_TokenBucket_peek(&b, now, &s));
  tokens_ = b.tokens;
  last_   = b.last;
  return convert(s);
}
TokenBucketStep TokenBucket::consume(double now, double cost) {
  datamunge_algorithms_TokenBucket     b{capacity_, rate_, tokens_, last_};
  datamunge_algorithms_TokenBucketStep s{};
  base::check(datamunge_algorithms_TokenBucket_consume(&b, now, cost, &s));
  tokens_ = b.tokens;
  last_   = b.last;
  return convert(s);
}
bool TokenBucket::allow(double now, double cost) {
  return consume(now, cost).consumed;
}
TokenBucketStep TokenBucket::peek(double now) {
  return refill(now);
}
double TokenBucket::available(double now) {
  return peek(now).after;
}
double TokenBucket::capacity() const noexcept {
  return capacity_;
}
double TokenBucket::rate() const noexcept {
  return rate_;
}
double TokenBucket::stored_tokens() const noexcept {
  return tokens_;
}
double TokenBucket::last_time() const noexcept {
  return last_;
}
} // namespace datamunge::algorithms
