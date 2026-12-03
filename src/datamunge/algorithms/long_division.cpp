/// @file long_division.cpp
/// @brief C++ wrapper over the C long division (datamunge/algorithms/long_division.h).
#include <datamunge/algorithms/long_division.h>
#include <datamunge/algorithms/long_division.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C result.
DivResult from_c(const datamunge_algorithms_DivResult& r) { return {r.quotient, r.remainder, r.iterations}; }
} // namespace
DivResult long_division(std::uint64_t dividend, std::uint64_t divisor) {
  datamunge_algorithms_DivResult r{};
  base::check(datamunge_algorithms_long_division(dividend, divisor, &r));
  return from_c(r);
}
LongDivisionTrace
long_division_trace(std::uint64_t dividend, std::uint64_t divisor, std::size_t max_entries) {
  datamunge_algorithms_DivResult r{};
  datamunge_algorithms_LongDivisionStep steps[64];
  base::check(datamunge_algorithms_long_division_trace(dividend, divisor, max_entries, &r, steps));
  LongDivisionTrace t{dividend, divisor, from_c(r), {}};
  t.steps.reserve(64);
  for (const auto& s : steps)
    t.steps.push_back({s.bit, s.before, s.trial, s.subtracted, s.quotient, s.remainder});
  return t;
}
} // namespace datamunge::algorithms
