/// @file pratt_parser.cpp
/// @brief C++ API over the C Pratt evaluator (datamunge/algorithms/pratt_parser.h).
#include <datamunge/algorithms/pratt_parser.h>
#include <datamunge/algorithms/pratt_parser.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts C options.
/// @param o The C++ options.
/// @return The C options.
datamunge_algorithms_PrattOptions copts(const PrattOptions& o) {
  return {o.max_depth, o.max_operations, o.max_trace_records};
}
/// @brief Copies C counts.
/// @param c The C run.
/// @return The C++ run.
PrattRun to_run(const datamunge_algorithms_PrattRun& c) {
  PrattRun r;
  r.value             = c.value;
  r.numbers           = c.numbers;
  r.prefix_operations = c.prefix_operations;
  r.infix_operations  = c.infix_operations;
  r.groups            = c.groups;
  r.binding_checks    = c.binding_checks;
  r.maximum_depth     = c.maximum_depth;
  r.operations        = c.operations;
  r.bytes_consumed    = c.bytes_consumed;
  return r;
}
} // namespace
double pratt_eval(const std::string& expression) {
  return pratt_run(expression, {}).value;
}
PrattRun pratt_run(const std::string& expression, PrattOptions options) {
  datamunge_algorithms_PrattRun c{};
  base::check(datamunge_algorithms_pratt_run(expression.data(), expression.size(), copts(options), &c));
  return to_run(c);
}
PrattTrace pratt_trace(const std::string& expression, PrattOptions options) {
  datamunge_algorithms_PrattTrace c{};
  base::check(datamunge_algorithms_pratt_trace(expression.data(), expression.size(), copts(options), &c));
  struct Owner {
    datamunge_algorithms_PrattTrace* p;
    ~Owner() { datamunge_algorithms_PrattTrace_free(p); }
  } owner{&c};
  PrattTrace t;
  t.run = to_run(c.run);
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({static_cast<PrattEventKind>(e.kind), e.offset, e.end, e.depth, e.minimum_binding_power, e.op,
                        e.left_binding_power, e.right_binding_power, e.descend, e.lhs, e.rhs, e.value});
  }
  return t;
}
} // namespace datamunge::algorithms
