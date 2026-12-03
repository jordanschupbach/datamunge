/// @file halley.cpp
/// @brief C++ wrapper over the C Halley iteration (halley.h).
#include <datamunge/algorithms/halley.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Fn = std::function<double(double)>;
static_assert(sizeof(HalleyStep) == 72, "halley.c HALLEY_CXX_STEP_SIZE must match sizeof(HalleyStep)");
/// @brief The three borrowed callbacks.
struct Callbacks {
  const Fn* f;   ///< Function.
  const Fn* df;  ///< First derivative.
  const Fn* d2f; ///< Second derivative.
};
/// @brief Trampoline calling member @p M of the Callbacks context.
template <const Fn* Callbacks::*M>
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*(static_cast<Callbacks*>(ctx)->*M))(x); });
}
/// @brief Runs the C kernel (empty callbacks become NULL, which C rejects).
HalleyRun execute(const Fn& f, const Fn& df, const Fn& d2f, double x0, double tol, int max_iter,
                  std::vector<HalleyStep>* steps, std::size_t cap) {
  Callbacks cb{&f, &df, &d2f};
  const datamunge_algorithms_HalleyFunction cf = f ? &call<&Callbacks::f> : nullptr;
  const datamunge_algorithms_HalleyFunction cdf = df ? &call<&Callbacks::df> : nullptr;
  const datamunge_algorithms_HalleyFunction cd2f = d2f ? &call<&Callbacks::d2f> : nullptr;
  datamunge_algorithms_HalleyRun r{};
  if (steps) {
    datamunge_algorithms_HalleyTrace t{};
    base::check(datamunge_algorithms_halley_trace(cf, cdf, cd2f, &cb, x0, tol, max_iter, cap, &t));
    base::CBuffer<datamunge_algorithms_HalleyStep> hold(t.steps);
    r = t.run;
    steps->reserve(t.step_count);
    for (std::size_t i = 0; i < t.step_count; ++i) {
      const auto& s = t.steps[i];
      steps->push_back({s.inspection, s.x, s.fx, s.derivatives_evaluated, s.derivative, s.second_derivative,
                        s.denominator, s.next, s.updated});
    }
  } else {
    base::check(datamunge_algorithms_halley_run(cf, cdf, cd2f, &cb, x0, tol, max_iter, &r));
  }
  HalleyRun run;
  run.result = {r.result.converged, r.result.root, r.result.iterations, r.result.residual};
  run.stop   = static_cast<HalleyStop>(r.stop);
  run.work   = {r.work.f_calls, r.work.df_calls, r.work.d2f_calls, r.work.updates};
  return run;
}
} // namespace
RootResult halley(const Fn& f, const Fn& df, const Fn& d2f, double x0, double tol, int max_iter) {
  return execute(f, df, d2f, x0, tol, max_iter, nullptr, 0).result;
}
HalleyRun halley_run(const Fn& f, const Fn& df, const Fn& d2f, double x0, double tol, int max_iter) {
  return execute(f, df, d2f, x0, tol, max_iter, nullptr, 0);
}
HalleyTrace halley_trace(const Fn& f, const Fn& df, const Fn& d2f, double x0, double tol, int max_iter,
                         std::size_t max_entries) {
  HalleyTrace t;
  t.run = execute(f, df, d2f, x0, tol, max_iter, &t.steps, max_entries);
  return t;
}
} // namespace datamunge::algorithms
