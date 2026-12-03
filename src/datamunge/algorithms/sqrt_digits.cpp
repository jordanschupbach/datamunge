/// @file sqrt_digits.cpp
/// @brief C++ API over the C paired-digit square root (datamunge/algorithms/sqrt_digits.h).
#include <datamunge/algorithms/sqrt_digits.h>
#include <datamunge/algorithms/sqrt_digits.hpp>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical checked native producers and owned values.
namespace datamunge::algorithms {
/// @brief Private invocation-local checked producing helpers.
namespace {
/// @brief Runs the C extraction and converts its result.
/// @param n Radicand.
/// @param digits Requested fractional digits.
/// @param o Policies.
/// @param capture Retain actual transitions.
/// @return Actual exact output.
SqrtDigitsRun run(std::uint64_t n, int digits, const SqrtDigitsOptions& o, bool capture) {
  const datamunge_algorithms_SqrtDigitsOptions c{o.max_fractional_digits, o.max_history_characters};
  datamunge_algorithms_SqrtDigitsRun t{};
  base::check(datamunge_algorithms_sqrt_digits_run(n, digits, &c, capture, &t));
  struct Owner {
    datamunge_algorithms_SqrtDigitsRun* p;
    ~Owner() { datamunge_algorithms_SqrtDigitsRun_free(p); }
  } owner{&t};
  SqrtDigitsRun r;
  r.digits.assign(t.digits, t.digits_size);
  r.candidate_tests = t.candidate_tests;
  r.history.reserve(t.history_count);
  for (std::size_t i = 0; i < t.history_count; ++i) {
    const auto& h = t.history[i];
    r.history.push_back({h.step, h.pair, h.digit, std::string(h.prefix, h.prefix_size),
                         std::string(h.remainder, h.remainder_size)});
  }
  return r;
}
} // namespace
SqrtDigitsRun sqrt_digits_run(std::uint64_t n, int d, const SqrtDigitsOptions& o) {
  return run(n, d, o, false);
}
SqrtDigitsRun sqrt_digits_trace(std::uint64_t n, int d, const SqrtDigitsOptions& o) {
  return run(n, d, o, true);
}
std::string digit_by_digit_sqrt(std::uint64_t n, int d) {
  return sqrt_digits_run(n, d).digits;
}
} // namespace datamunge::algorithms
