/// @file luhn.cpp
/// @brief C++ wrapper over the C Luhn producer (datamunge/algorithms/luhn.h).
#include <datamunge/algorithms/luhn.h>
#include <datamunge/algorithms/luhn.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C analysis.
LuhnAnalysis from_c(const datamunge_algorithms_LuhnAnalysis& a) {
  LuhnAnalysis out;
  out.mode        = static_cast<LuhnMode>(a.mode);
  out.digits      = a.digits;
  out.doubled     = a.doubled;
  out.reductions  = a.reductions;
  out.remainder   = a.remainder;
  out.check_digit = a.check_digit;
  out.valid       = a.valid;
  return out;
}
} // namespace
int luhn_check_digit(const std::string& payload) {
  int d = 0;
  base::check(datamunge_algorithms_luhn_check_digit(payload.data(), payload.size(), &d));
  return d;
}
bool luhn_validate(const std::string& full) {
  bool v = false;
  base::check(datamunge_algorithms_luhn_validate(full.data(), full.size(), &v));
  return v;
}
LuhnAnalysis luhn_analyze(const std::string& digits, LuhnMode mode) {
  datamunge_algorithms_LuhnAnalysis a{};
  base::check(datamunge_algorithms_luhn_analyze(digits.data(), digits.size(), static_cast<int>(mode), &a));
  return from_c(a);
}
LuhnTrace luhn_trace(const std::string& digits, LuhnMode mode, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_LuhnTrace t{};
    ~Owner() { datamunge_algorithms_LuhnTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_luhn_trace(
      digits.data(), digits.size(), static_cast<int>(mode), max_entries, &o.t));
  LuhnTrace t;
  t.input.assign(o.t.input, o.t.input_size);
  t.steps.reserve(o.t.step_count);
  for (std::size_t i = 0; i < o.t.step_count; ++i) {
    const auto& s = o.t.steps[i];
    t.steps.push_back(
        {s.index, s.digit, s.doubled, s.raw, s.reduced, s.contribution, s.before, s.after});
  }
  t.analysis         = from_c(o.t.analysis);
  t.captured_entries = o.t.captured_entries;
  return t;
}
LuhnErrorStudy luhn_error_study(const std::string& payload, std::size_t max_entries) {
  struct Owner {
    datamunge_algorithms_LuhnErrorStudy s{};
    ~Owner() { datamunge_algorithms_LuhnErrorStudy_free(&s); }
  } o;
  base::check(
      datamunge_algorithms_luhn_error_study(payload.data(), payload.size(), max_entries, &o.s));
  const auto&    s = o.s;
  LuhnErrorStudy out;
  out.payload.assign(s.payload, s.payload_size);
  out.full.assign(s.full, s.full_size);
  out.cases.reserve(s.case_count);
  for (std::size_t i = 0; i < s.case_count; ++i) {
    const auto& c = s.cases[i];
    out.cases.push_back({static_cast<LuhnErrorKind>(c.kind), c.index, std::string(c.changed, s.full_size),
                         c.detected, c.remainder});
  }
  out.substitutions          = s.substitutions;
  out.substitutions_detected = s.substitutions_detected;
  out.swaps                  = s.swaps;
  out.swaps_detected         = s.swaps_detected;
  out.captured_entries       = s.captured_entries;
  return out;
}
} // namespace datamunge::algorithms
