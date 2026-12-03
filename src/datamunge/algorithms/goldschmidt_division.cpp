/// @file goldschmidt_division.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/goldschmidt_division.h).
#include <datamunge/algorithms/goldschmidt_division.h>
#include <datamunge/algorithms/goldschmidt_division.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

GoldschmidtState convert(const datamunge_algorithms_GoldschmidtState& s) { return {s.numerator, s.denominator}; }

GoldschmidtRun convert(const datamunge_algorithms_GoldschmidtRun& r) {
  GoldschmidtRun out;
  out.quotient             = r.quotient;
  out.sign                 = r.sign;
  out.exponent             = r.exponent;
  out.initial              = convert(r.initial);
  out.final_state          = convert(r.final_state);
  out.updates              = r.updates;
  out.loop_multiplications = r.loop_multiplications;
  out.stop                 = static_cast<GoldschmidtStop>(r.stop);
  return out;
}
} // namespace

double goldschmidt_division(double numerator, double denominator) {
  double out = 0;
  b::check(datamunge_algorithms_goldschmidt_division(numerator, denominator, &out));
  return out;
}

GoldschmidtRun goldschmidt_run(double numerator, double denominator, int max_updates) {
  datamunge_algorithms_GoldschmidtRun r{};
  b::check(datamunge_algorithms_goldschmidt_run(numerator, denominator, max_updates, &r));
  return convert(r);
}

GoldschmidtTrace goldschmidt_trace(double numerator, double denominator, int max_updates, std::size_t max_records) {
  datamunge_algorithms_GoldschmidtTrace t{};
  b::check(datamunge_algorithms_goldschmidt_trace(numerator, denominator, max_updates, max_records, &t));
  GoldschmidtTrace out;
  out.run = convert(t.run);
  try {
    out.steps.reserve(t.step_count);
    for (std::size_t i = 0; i < t.step_count; ++i) {
      const auto& s = t.steps[i];
      out.steps.push_back({s.update, convert(s.before), s.factor, convert(s.after)});
    }
  } catch (...) {
    datamunge_algorithms_GoldschmidtTrace_free(&t);
    throw;
  }
  datamunge_algorithms_GoldschmidtTrace_free(&t);
  return out;
}
} // namespace datamunge::algorithms
