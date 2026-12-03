/// @file hermite.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/hermite.h).
#include <datamunge/algorithms/hermite.h>
#include <datamunge/algorithms/hermite.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
HermiteEvaluation hermite_evaluate(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& slopes,
    double                     x) {
  datamunge_algorithms_HermiteEvaluation c{};
  base::check(datamunge_algorithms_hermite_evaluate(xs.data(), ys.data(), slopes.data(), xs.size(), ys.size(),
                                                    slopes.size(), x, &c));
  HermiteEvaluation e;
  e.interval     = c.interval;
  e.x            = c.x;
  e.width        = c.width;
  e.t            = c.t;
  e.t2           = c.t2;
  e.t3           = c.t3;
  e.basis        = {c.basis[0], c.basis[1], c.basis[2], c.basis[3]};
  e.terms        = {c.terms[0], c.terms[1], c.terms[2], c.terms[3]};
  e.value        = c.value;
  e.extrapolated = c.extrapolated != 0;
  return e;
}
double hermite_interpolate(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& slopes,
    double                     x) {
  return hermite_evaluate(xs, ys, slopes, x).value;
}
std::vector<double> hermite_evaluate_many(
    const std::vector<double>& xs,
    const std::vector<double>& ys,
    const std::vector<double>& slopes,
    const std::vector<double>& queries,
    std::size_t                max_queries) {
  std::vector<double> out(queries.size());
  base::check(datamunge_algorithms_hermite_evaluate_many(xs.data(), ys.data(), slopes.data(), xs.size(), ys.size(),
                                                         slopes.size(), queries.data(), queries.size(), max_queries,
                                                         out.data()));
  return out;
}
} // namespace datamunge::algorithms
