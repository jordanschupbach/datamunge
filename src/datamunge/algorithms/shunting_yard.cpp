/// @file shunting_yard.cpp
/// @brief C++ wrappers over the C shunting-yard parser and postfix evaluator (shunting_yard.h).
#include <datamunge/algorithms/shunting_yard.h>
#include <datamunge/algorithms/shunting_yard.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C converter/evaluator and convert the owned result.
ShuntingYardRun produce(const std::string& t, const ShuntingYardOptions& o, bool capture) {
  datamunge_algorithms_ShuntingYardRun c{};
  base::check(
      datamunge_algorithms_shunting_yard_run(base::text(t), {o.max_bytes, o.max_history_values}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_ShuntingYardRun* r;
    ~Free() { datamunge_algorithms_ShuntingYardRun_free(r); }
  } guard{&c};
  ShuntingYardRun r;
  r.postfix       = c.postfix;
  r.value         = c.value;
  r.tokens        = c.tokens;
  r.operator_pops = c.operator_pops;
  r.conversion.reserve(c.conversion_size);
  for (std::size_t i = 0; i < c.conversion_size; ++i)
    r.conversion.push_back({c.conversion[i].token, c.conversion[i].operators, c.conversion[i].output});
  r.evaluation.reserve(c.evaluation_size);
  for (std::size_t i = 0; i < c.evaluation_size; ++i) {
    const auto& e = c.evaluation[i];
    r.evaluation.push_back({e.token, std::vector<double>(e.stack, e.stack + e.stack_size)});
  }
  return r;
}
} // namespace
ShuntingYardRun shunting_yard_run(const std::string& t, const ShuntingYardOptions& o) {
  return produce(t, o, false);
}
ShuntingYardRun shunting_yard_trace(const std::string& t, const ShuntingYardOptions& o) {
  return produce(t, o, true);
}
std::string shunting_yard_to_postfix(const std::string& t) {
  char* out = nullptr;
  base::check(datamunge_algorithms_shunting_yard_to_postfix(base::text(t), &out));
  return base::take_string(out);
}
double evaluate_rpn(const std::string& t) {
  double out = 0;
  base::check(datamunge_algorithms_evaluate_rpn(base::text(t), &out));
  return out;
}
double shunting_yard_evaluate(const std::string& t) {
  return shunting_yard_run(t).value;
}
} // namespace datamunge::algorithms
