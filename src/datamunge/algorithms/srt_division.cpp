/// @file srt_division.cpp
/// @brief C++ wrapper over the C SRT division recurrence (srt_division.h).
#include <datamunge/algorithms/srt_division.h>
#include <datamunge/algorithms/srt_division.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
SRTRun convert(datamunge_algorithms_SRTRun& c) {
  struct Guard {
    datamunge_algorithms_SRTRun* p;
    ~Guard() { datamunge_algorithms_SRTRun_free(p); }
  } guard{&c};
  SRTRun r;
  r.normalization_exponent = c.normalization_exponent;
  r.normalized_numerator   = c.normalized_numerator;
  r.normalized_divisor     = c.normalized_divisor;
  r.digits.assign(c.digits, c.digits + c.digit_count);
  r.value              = c.value;
  r.remainder          = c.remainder;
  r.nominal_tail_bound = c.nominal_tail_bound;
  for (int i = 0; i < 3; ++i) r.counts[i] = c.counts[i];
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.index, s.before, s.shifted, s.digit, s.after, s.weight, s.value});
  }
  return r;
}
datamunge_algorithms_SRTOptions copt(const SRTOptions& o) { return {o.max_bits, o.max_records}; }
} // namespace
SRTRun srt_division_run(double N, double D, int bits, const SRTOptions& o) {
  const auto opts = copt(o);
  datamunge_algorithms_SRTRun c{};
  base::check(datamunge_algorithms_srt_division_run(N, D, bits, &opts, &c));
  return convert(c);
}
SRTRun srt_division_trace(double N, double D, int bits, const SRTOptions& o) {
  const auto opts = copt(o);
  datamunge_algorithms_SRTRun c{};
  base::check(datamunge_algorithms_srt_division_trace(N, D, bits, &opts, &c));
  return convert(c);
}
std::vector<int> srt_quotient_digits(double N, double D, int bits) {
  return srt_division_run(N, D, bits).digits;
}
double srt_digits_to_value(const std::vector<int>& digits) {
  double value = 0;
  base::check(datamunge_algorithms_srt_digits_to_value(digits.data(), digits.size(), &value));
  return value;
}
double srt_divide(double N, double D, int bits) {
  return srt_division_run(N, D, bits).value;
}
} // namespace datamunge::algorithms
