/// @file exponential_backoff.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/exponential_backoff.h).
#include <datamunge/algorithms/exponential_backoff.h>
#include <datamunge/algorithms/exponential_backoff.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

BackoffStep convert(const datamunge_algorithms_BackoffStep& s) {
  BackoffStep out;
  out.attempt = s.attempt;
  out.window  = s.window;
  out.u       = s.u;
  out.delay   = s.delay;
  out.capped  = s.capped;
  out.scaled  = s.scaled;
  return out;
}

/// @brief Owns a C schedule for the duration of the conversion.
struct ScheduleOwner {
  datamunge_algorithms_BackoffSchedule s{};
  ~ScheduleOwner() { datamunge_algorithms_BackoffSchedule_free(&s); }
};

BackoffSchedule convert(const datamunge_algorithms_BackoffSchedule& s) {
  BackoffSchedule out;
  out.steps.reserve(s.count);
  for (std::size_t i = 0; i < s.count; ++i) out.steps.push_back(convert(s.steps[i]));
  out.retry_times.assign(s.retry_times, s.retry_times + s.count);
  out.total_delay = s.total_delay;
  out.jittered    = s.jittered;
  return out;
}
} // namespace

BackoffStep exponential_backoff_step(int k, double base, double cap, double u) {
  datamunge_algorithms_BackoffStep out{};
  b::check(datamunge_algorithms_exponential_backoff_step(k, base, cap, u, &out));
  return convert(out);
}

std::vector<double> exponential_backoff_windows(int n, double base, double cap) {
  double* data = nullptr;
  std::size_t count = 0;
  b::check(datamunge_algorithms_exponential_backoff_windows(n, base, cap, &data, &count));
  b::CBuffer<double> owned(data);
  return std::vector<double>(data, data + count);
}

BackoffSchedule exponential_backoff_schedule(int n, double base, double cap, const std::vector<double>& uniforms) {
  ScheduleOwner o;
  b::check(datamunge_algorithms_exponential_backoff_schedule(n, base, cap, uniforms.data(), uniforms.size(), &o.s));
  return convert(o.s);
}

BackoffSchedule exponential_backoff_seeded(int n, double base, double cap, std::uint64_t seed) {
  ScheduleOwner o;
  b::check(datamunge_algorithms_exponential_backoff_seeded(n, base, cap, seed, &o.s));
  return convert(o.s);
}
} // namespace datamunge::algorithms
