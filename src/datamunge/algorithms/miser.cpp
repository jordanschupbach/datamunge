/// @file miser.cpp
/// @brief C++ wrappers of the Gaussian fixture and native replicated comparison.
#include <datamunge/algorithms/miser.hpp>
namespace datamunge::algorithms {
double miser_gaussian(const std::vector<double>& p) {
  double v = 0;
  base::check(datamunge_algorithms_miser_gaussian(p.data(), p.size(), &v));
  return v;
}
double miser_gaussian_integral() { return datamunge_algorithms_miser_gaussian_integral(); }
std::vector<MiserComparison> miser_gaussian_comparison(const std::vector<long>& budgets, int reps) {
  std::vector<datamunge_algorithms_MiserComparison> c(budgets.size());
  base::check(datamunge_algorithms_miser_gaussian_comparison(budgets.data(), budgets.size(), reps, c.data()));
  std::vector<MiserComparison> out;
  out.reserve(c.size());
  for (auto& x : c)
    out.push_back({x.calls, x.replicates, x.miser_rms, x.plain_rms});
  return out;
}
} // namespace datamunge::algorithms
