/// @file ternary_search.cpp
/// @brief C++ wrapper over the C bracket narrowing (ternary_search.h).
#include <datamunge/algorithms/ternary_search.h>
#include <datamunge/algorithms/ternary_search.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief C trampoline calling the borrowed std::function (exceptions held by base::guard).
datamunge_status trampoline(double x, double* value, void* user) {
  return base::guard([&] { *value = (*static_cast<const std::function<double(double)>*>(user))(x); });
}
/// @brief C entry point type shared by the four variants.
using Entry = datamunge_status (*)(
    datamunge_algorithms_TernaryObjective,
    void*,
    double,
    double,
    const datamunge_algorithms_TernaryOptions*,
    datamunge_algorithms_TernaryRun*);
/// @brief Run one C variant and convert its owned result.
TernaryRun execute(
    Entry                                entry,
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    const TernaryOptions&                o) {
  const datamunge_algorithms_TernaryOptions co{o.tolerance, o.max_iterations, o.max_records};
  datamunge_algorithms_TernaryRun           c{};
  // An empty function is passed as a null callback so the C validation reports it.
  base::check(entry(f ? trampoline : nullptr, const_cast<std::function<double(double)>*>(&f), lo, hi, &co, &c));
  struct Guard {
    datamunge_algorithms_TernaryRun* p;
    ~Guard() { datamunge_algorithms_TernaryRun_free(p); }
  } guard{&c};
  TernaryRun r;
  r.result            = {c.result.x, c.result.value, c.result.iterations};
  r.lo                = c.lo;
  r.hi                = c.hi;
  r.converged         = c.converged;
  r.precision_limited = c.precision_limited;
  r.evaluations       = c.evaluations;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.lo_before, s.hi_before, s.first, s.second, s.first_value, s.second_value,
                       s.kept_left, s.lo_after, s.hi_after});
  }
  return r;
}
} // namespace
TernaryRun ternary_search_max_run(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    const TernaryOptions&                options) {
  return execute(datamunge_algorithms_ternary_search_max_run, f, lo, hi, options);
}
TernaryRun ternary_search_max_trace(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    const TernaryOptions&                options) {
  return execute(datamunge_algorithms_ternary_search_max_trace, f, lo, hi, options);
}
TernaryResult ternary_search_max(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    double                               tol,
    int                                  max_iter) {
  return ternary_search_max_run(f, lo, hi, {tol, max_iter}).result;
}
TernaryRun ternary_search_min_run(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    const TernaryOptions&                options) {
  return execute(datamunge_algorithms_ternary_search_min_run, f, lo, hi, options);
}
TernaryRun ternary_search_min_trace(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    const TernaryOptions&                options) {
  return execute(datamunge_algorithms_ternary_search_min_trace, f, lo, hi, options);
}
TernaryResult ternary_search_min(
    const std::function<double(double)>& f,
    double                               lo,
    double                               hi,
    double                               tol,
    int                                  max_iter) {
  return ternary_search_min_run(f, lo, hi, {tol, max_iter}).result;
}
} // namespace datamunge::algorithms
