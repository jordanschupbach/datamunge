/// @file toom3.cpp
/// @brief C++ wrapper over the C exact Toom-3 recursion (toom3.h).
#include <datamunge/algorithms/toom3.h>
#include <datamunge/algorithms/toom3.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy captured coefficient strings.
std::vector<std::string> strings(const datamunge_algorithms_ToomCoefficients& c) {
  return std::vector<std::string>(c.values, c.values + c.count);
}
/// @brief Run the C kernel and convert its owned result.
ToomRun execute(const std::string& a, const std::string& b, const ToomOptions& o, bool capture) {
  const datamunge_algorithms_ToomOptions co{o.max_digits,     o.toom_leaf,   o.karatsuba_leaf,
                                            o.max_operations, o.max_records, o.max_history_values};
  datamunge_algorithms_ToomRun           c{};
  base::check(capture ? datamunge_algorithms_toom3_trace(a.data(), a.size(), b.data(), b.size(), &co, &c)
                      : datamunge_algorithms_toom3_run(a.data(), a.size(), b.data(), b.size(), &co, &c));
  struct Guard {
    datamunge_algorithms_ToomRun* p;
    ~Guard() { datamunge_algorithms_ToomRun_free(p); }
  } guard{&c};
  ToomRun r;
  r.value            = c.value;
  r.toom_calls       = c.toom_calls;
  r.karatsuba_calls  = c.karatsuba_calls;
  r.schoolbook_calls = c.schoolbook_calls;
  r.scalar_products  = c.scalar_products;
  r.operations       = c.operations;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    ToomStep    step;
    step.kind  = s.kind;
    step.depth = s.depth;
    step.split = s.split;
    step.left  = strings(s.left);
    step.right = strings(s.right);
    for (std::size_t i = 0; i < s.product_count; ++i) step.products.push_back(strings(s.products[i]));
    for (std::size_t i = 0; i < s.interpolated_count; ++i) step.interpolated.push_back(strings(s.interpolated[i]));
    step.result = strings(s.result);
    r.steps.push_back(std::move(step));
  }
  return r;
}
} // namespace
ToomRun toom3_run(const std::string& a, const std::string& b, const ToomOptions& options) {
  return execute(a, b, options, false);
}
ToomRun toom3_trace(const std::string& a, const std::string& b, const ToomOptions& options) {
  return execute(a, b, options, true);
}
std::string toom3_mul(const std::string& a, const std::string& b) {
  return toom3_run(a, b).value;
}
} // namespace datamunge::algorithms
