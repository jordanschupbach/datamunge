/// @file itp.cpp
/// @brief C++ wrapper over the C ITP loop (itp.h).
#include <datamunge/algorithms/itp.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Fn = std::function<double(double)>;
static_assert(sizeof(ItpStep) == sizeof(datamunge_algorithms_ItpStep), "ItpStep layout must match the C record");
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const Fn*>(ctx))(x); });
}
/// @brief The C callback for @p f (NULL when empty, which C rejects).
datamunge_algorithms_ItpFunction callback(const Fn& f) { return f ? &call : nullptr; }
/// @brief Mutable context pointer for a borrowed callable.
void* context(const Fn& f) { return const_cast<Fn*>(&f); }
/// @brief Converts C++ options.
datamunge_algorithms_ItpOptions convert(const ItpOptions& o) {
  return {o.x_tolerance, o.residual_tolerance, o.max_iterations, o.extra_iterations, o.max_records};
}
/// @brief Converts a C run.
ItpRun convert(const datamunge_algorithms_ItpRun& r) {
  ItpRun out;
  out.result           = {r.result.converged, r.result.root, r.result.iterations, r.result.residual};
  out.stop             = static_cast<ItpStop>(r.stop);
  out.evaluations      = r.evaluations;
  out.bisection_bound  = r.bisection_bound;
  out.projection_bound = r.projection_bound;
  out.lower            = r.lower;
  out.upper            = r.upper;
  out.radius           = r.radius;
  return out;
}
} // namespace
std::string_view itp_stop_name(ItpStop stop) {
  return datamunge_algorithms_itp_stop_name(static_cast<datamunge_algorithms_ItpStop>(stop));
}
RootResult itp(const Fn& f, double a, double b, double tol, int max_iter) {
  datamunge_algorithms_RootResult r{};
  base::check(datamunge_algorithms_itp(callback(f), context(f), a, b, tol, max_iter, &r));
  return {r.converged, r.root, r.iterations, r.residual};
}
ItpRun itp_run(const Fn& f, double a, double b, ItpOptions options) {
  datamunge_algorithms_ItpRun r{};
  base::check(datamunge_algorithms_itp_run(callback(f), context(f), a, b, convert(options), &r));
  return convert(r);
}
ItpTrace itp_trace(const Fn& f, double a, double b, ItpOptions options) {
  datamunge_algorithms_ItpTrace t{};
  base::check(datamunge_algorithms_itp_trace(callback(f), context(f), a, b, convert(options), &t));
  base::CBuffer<datamunge_algorithms_ItpStep> hold(t.steps);
  ItpTrace out;
  out.run = convert(t.run);
  out.steps.reserve(t.step_count);
  for (std::size_t i = 0; i < t.step_count; ++i) {
    const auto& s = t.steps[i];
    out.steps.push_back({s.iteration, s.projected, s.lower, s.upper, s.f_lower, s.f_upper, s.midpoint,
                         s.interpolated, s.delta, s.truncated, s.projection_radius, s.x, s.f_x, s.radius,
                         s.rounding_adjusted});
  }
  return out;
}
} // namespace datamunge::algorithms
