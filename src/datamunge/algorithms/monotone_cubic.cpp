/// @file monotone_cubic.cpp
/// @brief C++ wrapper over the C prepared cubic (datamunge/algorithms/monotone_cubic.h).
#include <datamunge/algorithms/monotone_cubic.h>
#include <datamunge/algorithms/monotone_cubic.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
MonotoneCubic::MonotoneCubic(std::vector<double> xs, std::vector<double> ys, std::size_t cap)
    : xs_(std::move(xs)), ys_(std::move(ys)) {
  const auto n = xs_.size();
  if (n < 2 || ys_.size() != n)
    base::check(datamunge_algorithms_monotone_cubic_prepare(xs_.data(), n, ys_.data(), ys_.size(), cap, nullptr, nullptr));
  std::vector<datamunge_algorithms_MonotoneCubicDecision> c(n - 1);
  tangents_.resize(n);
  base::check(datamunge_algorithms_monotone_cubic_prepare(xs_.data(), n, ys_.data(), n, cap, tangents_.data(), c.data()));
  decisions_.reserve(n - 1);
  for (auto& r : c)
    decisions_.push_back({r.interval, r.secant, r.left_before, r.right_before, r.flat, r.left_clamped,
                          r.right_clamped, r.scaled, r.left_after, r.right_after});
}
double MonotoneCubic::evaluate(double x) const {
  double v = 0;
  base::check(datamunge_algorithms_monotone_cubic_evaluate(xs_.data(), ys_.data(), tangents_.data(), xs_.size(), x, &v));
  return v;
}
double
monotone_cubic_interpolate(const std::vector<double>& x, const std::vector<double>& y, double q) {
  return MonotoneCubic(x, y, 0).evaluate(q);
}
} // namespace datamunge::algorithms
