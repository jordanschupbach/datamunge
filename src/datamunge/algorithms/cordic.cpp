/// @file cordic.cpp
/// @brief C++ wrappers over the C circular CORDIC API (cordic.h), including cordic_sincos()
///        declared in pi_and_cordic.hpp.
#include <datamunge/algorithms/cordic.h>
#include <datamunge/algorithms/cordic.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
static_assert(cordic_rotation_limit == DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT);
namespace {
/// @brief C++ reduction from the C record.
CordicReduction from_c(const datamunge_algorithms_CordicReduction& r) {
  return {r.theta, r.period, r.principal, r.reduced, r.flipped};
}
/// @brief C++ stage constant from the C record.
CordicConstant from_c(const datamunge_algorithms_CordicConstant& c) {
  return {c.index, c.shift, c.angle, c.inverse_gain_step};
}
/// @brief C++ analysis from the C record.
CordicAnalysis from_c(const datamunge_algorithms_CordicAnalysis& c) {
  CordicAnalysis a;
  a.result       = {c.result.sin, c.result.cos};
  a.reduction    = from_c(c.reduction);
  a.iterations   = c.iterations;
  a.raw_x        = c.raw_x;
  a.raw_y        = c.raw_y;
  a.residual     = c.residual;
  a.inverse_gain = c.inverse_gain;
  a.work         = {c.work.range_reductions,      c.work.rotations,      c.work.constant_lookups,
                    c.work.inverse_gain_products, c.work.final_products, c.work.normalizations};
  return a;
}
} // namespace
CordicReduction cordic_reduce(double theta) {
  datamunge_algorithms_CordicReduction out;
  base::check(datamunge_algorithms_cordic_reduce(theta, &out));
  return from_c(out);
}
std::vector<CordicConstant> cordic_stage_constants(int iterations) {
  std::vector<datamunge_algorithms_CordicConstant> c(
      iterations > 0 && iterations <= cordic_rotation_limit ? static_cast<std::size_t>(iterations) : 0);
  base::check(datamunge_algorithms_cordic_stage_constants(iterations, c.data()));
  std::vector<CordicConstant> out;
  out.reserve(c.size());
  for (const auto& k : c) out.push_back(from_c(k));
  return out;
}
CordicAnalysis cordic_sincos_analyze(double theta, int iterations) {
  datamunge_algorithms_CordicAnalysis out;
  base::check(datamunge_algorithms_cordic_sincos_analyze(theta, iterations, &out));
  return from_c(out);
}
CordicTrace cordic_sincos_trace(double theta, int iterations, std::size_t max_steps) {
  datamunge_algorithms_CordicTrace c{};
  base::check(datamunge_algorithms_cordic_sincos_trace(theta, iterations, max_steps, &c));
  struct Release {
    datamunge_algorithms_CordicTrace* c;
    ~Release() { datamunge_algorithms_CordicTrace_free(c); }
  } release{&c};
  CordicTrace t;
  t.analysis = from_c(c.analysis);
  t.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    t.steps.push_back({from_c(s.constant), s.direction, s.x_before, s.y_before, s.z_before, s.gain_before, s.x, s.y,
                       s.z, s.inverse_gain, s.unit_x, s.unit_y});
  }
  return t;
}
SinCos cordic_sincos(double theta, int iterations) {
  datamunge_algorithms_SinCos out;
  base::check(datamunge_algorithms_cordic_sincos(theta, iterations, &out));
  return {out.sin, out.cos};
}
std::vector<CordicErrorRow> cordic_error_sweep(const std::vector<double>& angles, const std::vector<int>& counts,
                                               std::size_t max_evaluations) {
  std::vector<datamunge_algorithms_CordicErrorRow> rows(counts.size());
  base::check(datamunge_algorithms_cordic_error_sweep(angles.data(), angles.size(), counts.data(), counts.size(),
                                                      max_evaluations, rows.data()));
  std::vector<CordicErrorRow> out;
  out.reserve(rows.size());
  for (const auto& r : rows)
    out.push_back({r.iterations, r.samples, r.has_samples, r.max_sin_error, r.max_cos_error, r.max_component_error,
                   r.max_norm_error, r.worst_angle});
  return out;
}
} // namespace datamunge::algorithms
