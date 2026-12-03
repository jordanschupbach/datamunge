/// @file muller.cpp
/// @brief C++ wrapper over the C Muller iteration (muller.h).
#include <datamunge/algorithms/muller.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
using Fn = std::function<double(double)>;
/// @brief C callback trampoline over a borrowed std::function.
datamunge_status call(void* ctx, double x, double* out) {
  return base::guard([&] { *out = (*static_cast<const Fn*>(ctx))(x); });
}
/// @brief The C callback for @p f (NULL when empty, which C rejects).
datamunge_algorithms_MullerFunction callback(const Fn& f) { return f ? &call : nullptr; }
/// @brief Mutable context pointer for a borrowed callable.
void* context(const Fn& f) { return const_cast<Fn*>(&f); }
/// @brief Converts a C run.
MullerRun convert(const datamunge_algorithms_MullerRun& r) {
  MullerRun out;
  out.result                = {r.result.converged, r.result.root, r.result.iterations, r.result.residual};
  out.stop                  = static_cast<MullerStop>(r.stop);
  out.evaluations           = r.evaluations;
  out.inspections           = r.inspections;
  out.updates               = r.updates;
  out.clamped_discriminants = r.clamped_discriminants;
  return out;
}
} // namespace
std::string_view muller_stop_name(MullerStop stop) noexcept {
  return datamunge_algorithms_muller_stop_name(static_cast<datamunge_algorithms_MullerStop>(stop));
}
RootResult muller(const Fn& f, double x0, double x1, double x2, double tol, int budget) {
  return muller_run(f, x0, x1, x2, tol, budget).result;
}
MullerRun muller_run(const Fn& f, double x0, double x1, double x2, double tol, int budget) {
  datamunge_algorithms_MullerRun r{};
  base::check(datamunge_algorithms_muller_run(callback(f), context(f), x0, x1, x2, tol, budget, &r));
  return convert(r);
}
MullerTrace muller_trace(const Fn& f, double x0, double x1, double x2, double tol, int budget, std::size_t cap) {
  datamunge_algorithms_MullerTrace c{};
  base::check(datamunge_algorithms_muller_trace(callback(f), context(f), x0, x1, x2, tol, budget, cap, &c));
  base::CBuffer<datamunge_algorithms_MullerEvaluation> hold_e(c.evaluations);
  base::CBuffer<datamunge_algorithms_MullerStep> hold_s(c.steps);
  MullerTrace t;
  t.initial        = {c.initial[0], c.initial[1], c.initial[2]};
  t.tolerance      = c.tolerance;
  t.max_iterations = c.max_iterations;
  t.run            = convert(c.run);
  t.evaluations.reserve(c.evaluation_count);
  for (std::size_t i = 0; i < c.evaluation_count; ++i)
    t.evaluations.push_back({c.evaluations[i].x, c.evaluations[i].value, c.evaluations[i].initial});
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    MullerStep m;
    m.legacy_iteration  = s.legacy_iteration;
    m.at_limit          = s.at_limit;
    m.x                 = {s.x[0], s.x[1], s.x[2]};
    m.f                 = {s.f[0], s.f[1], s.f[2]};
    m.quadratic         = s.quadratic;
    m.h0                = s.h0;
    m.h1                = s.h1;
    m.a                 = s.a;
    m.b                 = s.b;
    m.c                 = s.c;
    m.discriminant_raw  = s.discriminant_raw;
    m.discriminant_used = s.discriminant_used;
    m.clamped           = s.clamped;
    m.denominator       = s.denominator;
    m.next              = s.next;
    m.updated           = s.updated;
    t.steps.push_back(m);
  }
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
