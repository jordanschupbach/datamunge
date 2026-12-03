/// @file bisection.cpp
/// @brief C++ wrapper over the C bisection loop (bisection.h).
#include <datamunge/algorithms/bisection.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const std::function<double(double)>*>(ctx))(x); });
}
/// @brief The C callback for @p f (NULL when f is empty, which C rejects).
datamunge_algorithms_BisectionFunction callback(const std::function<double(double)>& f) {
  return f ? &call : nullptr;
}
/// @brief Converts a C root result.
RootResult convert(const datamunge_algorithms_RootResult& r) { return {r.converged, r.root, r.iterations, r.residual}; }
} // namespace

std::string_view bisection_stop_name(BisectionStop stop) {
  return datamunge_algorithms_bisection_stop_name(static_cast<datamunge_algorithms_BisectionStop>(stop));
}

RootResult bisection(const std::function<double(double)>& f,double a,double b,double tol,int max_iter) {
  datamunge_algorithms_RootResult r{};
  base::check(datamunge_algorithms_bisection(callback(f), const_cast<std::function<double(double)>*>(&f), a, b, tol,
                                             max_iter, &r));
  return convert(r);
}

BisectionTrace bisection_trace(const std::function<double(double)>& f,double a,double b,BisectionOptions options) {
  datamunge_algorithms_BisectionTrace t{};
  base::check(datamunge_algorithms_bisection_trace(
      callback(f), const_cast<std::function<double(double)>*>(&f), a, b,
      {options.x_tolerance, options.residual_tolerance, options.max_iterations}, 1, &t));
  base::CBuffer<datamunge_algorithms_BisectionStep> hold(t.steps);
  BisectionTrace out;
  out.result = convert(t.result);
  out.stop = static_cast<BisectionStop>(t.stop);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back({s.lower, s.upper, s.f_lower, s.f_upper, s.midpoint, s.f_midpoint, s.radius});
  }
  out.evaluations = t.evaluations;
  out.lower = t.lower;
  out.upper = t.upper;
  out.radius = t.radius;
  return out;
}
} // namespace datamunge::algorithms
