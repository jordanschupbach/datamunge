/// @file leaky_bucket.cpp
/// @brief C++ API over the C leaky-bucket meter (datamunge/algorithms/leaky_bucket.h).
#include <datamunge/algorithms/leaky_bucket.h>
#include <datamunge/algorithms/leaky_bucket.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C event.
/// @param e The C event.
/// @return The C++ event.
LeakyBucketEvent convert(const datamunge_algorithms_LeakyBucketEvent& e) {
  LeakyBucketEvent out;
  out.time          = e.time;
  out.amount        = e.amount;
  out.previous_time = e.previous_time;
  out.before        = e.before;
  out.leaked_level  = e.leaked_level;
  out.after         = e.after;
  out.accepted      = e.accepted;
  out.widened       = e.widened;
  return out;
}
} // namespace
LeakyBucket::LeakyBucket(double capacity, double leak_rate)
    : capacity_(capacity), leak_rate_(leak_rate) {
  datamunge_algorithms_LeakyBucket c{};
  base::check(datamunge_algorithms_LeakyBucket_init(&c, capacity, leak_rate));
}
double LeakyBucket::leak_value(double now, bool& widened) const {
  const datamunge_algorithms_LeakyBucket c{capacity_, leak_rate_, level_, last_};
  return datamunge_algorithms_LeakyBucket_leak_value(&c, now, &widened);
}
LeakyBucketEvent LeakyBucket::add_detail(double now, double amount) {
  datamunge_algorithms_LeakyBucket      c{capacity_, leak_rate_, level_, last_};
  datamunge_algorithms_LeakyBucketEvent e{};
  base::check(datamunge_algorithms_LeakyBucket_add(&c, now, amount, &e));
  level_ = c.level;
  last_  = c.last;
  return convert(e);
}
bool LeakyBucket::add(double now, double amount) {
  return add_detail(now, amount).accepted;
}
double LeakyBucket::level(double now) {
  datamunge_algorithms_LeakyBucket c{capacity_, leak_rate_, level_, last_};
  double                           out = 0;
  base::check(datamunge_algorithms_LeakyBucket_level(&c, now, &out));
  level_ = c.level;
  last_  = c.last;
  return out;
}
LeakyBucketTrace leaky_bucket_trace(
    double                                 capacity,
    double                                 rate,
    const std::vector<LeakyBucketArrival>& arrivals,
    std::size_t                            max_entries) {
  std::vector<datamunge_algorithms_LeakyBucketArrival> in;
  in.reserve(arrivals.size());
  for (const auto& a : arrivals)
    in.push_back({a.time, a.amount});
  datamunge_algorithms_LeakyBucketTrace t{};
  base::check(datamunge_algorithms_leaky_bucket_trace(capacity, rate, in.data(), in.size(), max_entries, &t));
  struct Owner {
    datamunge_algorithms_LeakyBucketTrace* p;
    ~Owner() { datamunge_algorithms_LeakyBucketTrace_free(p); }
  } owner{&t};
  LeakyBucketTrace out;
  out.capacity = t.capacity;
  out.rate     = t.rate;
  out.events.reserve(t.event_count);
  for (std::size_t i = 0; i < t.event_count; ++i)
    out.events.push_back(convert(t.events[i]));
  out.accepted         = t.accepted;
  out.rejected         = t.rejected;
  out.captured_entries = t.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
