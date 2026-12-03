/// @file linear_interpolation.cpp
/// @brief C++ wrapper over the C linear interpolation (datamunge/algorithms/linear_interpolation.h).
#include <datamunge/algorithms/linear_interpolation.h>
#include <datamunge/algorithms/linear_interpolation.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Converts a C evaluation.
LinearInterpolationEvaluation from_c(const datamunge_algorithms_LinearInterpolationEvaluation& e) {
  LinearInterpolationEvaluation out;
  out.query          = e.query;
  out.interval       = e.interval;
  out.left_x         = e.left_x;
  out.right_x        = e.right_x;
  out.left_y         = e.left_y;
  out.right_y        = e.right_y;
  out.fraction       = e.fraction;
  out.value          = e.value;
  out.extrapolated   = e.extrapolated;
  out.exact_node     = e.exact_node;
  out.widened        = e.widened;
  out.endpoint_tests = e.endpoint_tests;
  out.binary_tests   = e.binary_tests;
  return out;
}
} // namespace
LinearInterpolator::LinearInterpolator(
    const std::vector<double>& xs,
    const std::vector<double>& ys) {
  base::check(datamunge_algorithms_linear_interpolation_validate(xs.data(), xs.size(), ys.data(), ys.size()));
  xs_ = xs;
  ys_ = ys;
}
double LinearInterpolator::operator()(double x) const {
  return evaluate(x).value;
}
LinearInterpolationEvaluation LinearInterpolator::evaluate(double x) const {
  datamunge_algorithms_LinearInterpolationEvaluation e{};
  base::check(datamunge_algorithms_linear_interpolation_evaluate(xs_.data(), ys_.data(), xs_.size(), x, &e));
  return from_c(e);
}
LinearInterpolationTrace LinearInterpolator::trace(double x, std::size_t max_entries) const {
  struct Owner {
    datamunge_algorithms_LinearInterpolationTrace t{};
    ~Owner() { datamunge_algorithms_LinearInterpolationTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_linear_interpolation_trace(
      xs_.data(), ys_.data(), xs_.size(), x, max_entries, &o.t));
  LinearInterpolationTrace out;
  out.xs.assign(o.t.xs, o.t.xs + o.t.knot_count);
  out.ys.assign(o.t.ys, o.t.ys + o.t.knot_count);
  out.evaluation = from_c(o.t.evaluation);
  out.probes.reserve(o.t.probe_count);
  for (std::size_t i = 0; i < o.t.probe_count; ++i) {
    const auto& p = o.t.probes[i];
    out.probes.push_back({p.knot, p.abscissa, p.predicate, p.kind});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
double linear_interpolate(const std::vector<double>& xs, const std::vector<double>& ys, double x) {
  double v = 0;
  base::check(datamunge_algorithms_linear_interpolate(xs.data(), xs.size(), ys.data(), ys.size(), x, &v));
  return v;
}
LinearInterpolationSineStudy linear_interpolation_sine_study(
    std::size_t nodes,
    std::size_t grid_intervals) {
  struct Owner {
    datamunge_algorithms_LinearInterpolationSineStudy s{};
    ~Owner() { datamunge_algorithms_LinearInterpolationSineStudy_free(&s); }
  } o;
  base::check(datamunge_algorithms_linear_interpolation_sine_study(nodes, grid_intervals, &o.s));
  const auto&                  s = o.s;
  LinearInterpolationSineStudy out;
  out.xs.assign(s.xs, s.xs + s.node_count);
  out.ys.assign(s.ys, s.ys + s.node_count);
  out.queries.assign(s.queries, s.queries + s.query_count);
  out.exact.assign(s.exact, s.exact + s.query_count);
  out.interpolated.assign(s.interpolated, s.interpolated + s.query_count);
  out.spacing         = s.spacing;
  out.error_reference = s.error_reference;
  out.max_grid_error  = s.max_grid_error;
  return out;
}
} // namespace datamunge::algorithms
