/// @file birkhoff_interpolation.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/birkhoff_interpolation.h).
#include <datamunge/algorithms/birkhoff_interpolation.h>
#include <datamunge/algorithms/birkhoff_interpolation.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
/// @brief Private conversion helpers.
namespace {
/// @brief C copy of the constraints.
std::vector<datamunge_algorithms_BirkhoffConstraint> c_constraints(const std::vector<BirkhoffConstraint>& constraints) {
  std::vector<datamunge_algorithms_BirkhoffConstraint> out;
  out.reserve(constraints.size());
  for (const auto& c:constraints) out.push_back({c.node,c.order,c.value});
  return out;
}
} // namespace

namespace detail {
double birkhoff_entry(int k,int order,double node) {
  double out=0;
  base::check(datamunge_algorithms_birkhoff_entry(k,order,node,&out));
  return out;
}
} // namespace detail

std::vector<std::vector<double>> birkhoff_matrix(const std::vector<BirkhoffConstraint>& constraints) {
  const auto c=c_constraints(constraints);
  const auto n=c.size();
  std::vector<double> flat(n*n);
  base::check(datamunge_algorithms_birkhoff_matrix(c.data(),n,flat.data()));
  std::vector<std::vector<double>> matrix(n);
  for (std::size_t i=0;i<n;++i) matrix[i].assign(flat.begin()+static_cast<std::ptrdiff_t>(i*n),flat.begin()+static_cast<std::ptrdiff_t>((i+1)*n));
  return matrix;
}

std::vector<double> birkhoff_polynomial(const std::vector<BirkhoffConstraint>& constraints) {
  const auto c=c_constraints(constraints);
  std::vector<double> coefficients(c.size());
  std::size_t count=0;
  base::check(datamunge_algorithms_birkhoff_polynomial(c.data(),c.size(),coefficients.data(),&count));
  coefficients.resize(count);
  return coefficients;
}

double birkhoff_eval(const std::vector<double>& coeffs,double x) {
  double out=0;
  base::check(datamunge_algorithms_birkhoff_eval(coeffs.data(),coeffs.size(),x,&out));
  return out;
}

double birkhoff_eval_derivative(const std::vector<double>& coeffs,double x,int order) {
  double out=0;
  base::check(datamunge_algorithms_birkhoff_eval_derivative(coeffs.data(),coeffs.size(),x,order,&out));
  return out;
}
} // namespace datamunge::algorithms
