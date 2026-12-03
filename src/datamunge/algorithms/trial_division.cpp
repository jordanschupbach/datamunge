/// @file trial_division.cpp
/// @brief C++ wrapper over the C trial division (trial_division.h).
#include <datamunge/algorithms/trial_division.h>
#include <datamunge/algorithms/trial_division.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Implement the checked canonical trial_division_work producer; contracts are declared in the matching header.
TrialDivisionWork trial_division_work(std::uint64_t n, std::size_t cap) {
  datamunge_algorithms_TrialDivisionWork c;
  base::check(datamunge_algorithms_trial_division_work(n, cap, &c));
  TrialDivisionWork r;
  r.factors.assign(c.factors, c.factors + c.factor_count);
  r.tests          = c.tests;
  r.odd_candidates = c.odd_candidates;
  return r;
}
/// @brief Implement the checked canonical trial_division_factorize producer; contracts are declared in the matching header.
std::vector<std::uint64_t> trial_division_factorize(std::uint64_t n) {
  return trial_division_work(n).factors;
}
} // namespace datamunge::algorithms
