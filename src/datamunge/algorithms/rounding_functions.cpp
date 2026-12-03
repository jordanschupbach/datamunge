/// @file rounding_functions.cpp
/// @brief C++ wrappers over the C rounding producer and widened error summaries (rounding_functions.h).
#include <datamunge/algorithms/rounding_functions.h>
#include <datamunge/algorithms/rounding_functions.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical scalar rounding implementation.
namespace datamunge::algorithms {
namespace {
/// @brief The C rule for @p mode.
datamunge_algorithms_RoundMode c_mode(RoundMode mode) {
  return static_cast<datamunge_algorithms_RoundMode>(static_cast<int>(mode));
}
/// @brief Run the C producer and convert the owned result.
RoundingRun
solve(const std::vector<double>& values, RoundMode mode, std::size_t cap, bool capture) {
  datamunge_algorithms_RoundingRun c{};
  base::check(datamunge_algorithms_rounding_run(values.data(), values.size(), c_mode(mode), cap, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_RoundingRun* r;
    ~Free() { datamunge_algorithms_RoundingRun_free(r); }
  } guard{&c};
  RoundingRun out;
  out.mode = mode;
  out.rounded.assign(c.rounded, c.rounded + c.size);
  out.mean_error = c.mean_error;
  out.ties       = c.ties;
  out.steps.reserve(c.steps_size);
  for (std::size_t i = 0; i < c.steps_size; ++i) {
    const auto& s = c.steps[i];
    out.steps.push_back({s.input, s.lower, s.fraction, s.tie, s.rounded, s.error, s.mean_error});
  }
  return out;
}
} // namespace
std::string_view round_mode_name(RoundMode mode) {
  const char* name = nullptr;
  base::check(datamunge_algorithms_round_mode_name(c_mode(mode), &name));
  return name;
}
double round_with(double x, RoundMode mode) {
  double out = 0;
  base::check(datamunge_algorithms_round_with(x, c_mode(mode), &out));
  return out;
}
double round_half_to_even(double x) {
  return datamunge_algorithms_round_half_to_even(x);
}
double round_half_away_from_zero(double x) {
  return datamunge_algorithms_round_half_away_from_zero(x);
}
double round_half_up(double x) {
  return datamunge_algorithms_round_half_up(x);
}
double round_half_down(double x) {
  return datamunge_algorithms_round_half_down(x);
}
double round_toward_zero(double x) {
  return datamunge_algorithms_round_toward_zero(x);
}
RoundingRun rounding_run(const std::vector<double>& v, RoundMode m, std::size_t cap) {
  return solve(v, m, cap, false);
}
RoundingRun rounding_trace(const std::vector<double>& v, RoundMode m, std::size_t cap) {
  return solve(v, m, cap, true);
}
double rounding_bias(const std::vector<double>& v, RoundMode m) {
  return solve(v, m, 1000000, false).mean_error;
}
std::vector<double> rounding_example_ties() {
  std::vector<double> values(60);
  datamunge_algorithms_rounding_example_ties(values.data());
  return values;
}
} // namespace datamunge::algorithms
