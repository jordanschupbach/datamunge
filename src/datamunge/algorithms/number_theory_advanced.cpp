/// @file number_theory_advanced.cpp
/// @brief C++ wrapper over the C AKS verdict (number_theory_advanced.h); ECM has its own canonical producer.
#include <datamunge/algorithms/number_theory_advanced.h>
#include <datamunge/algorithms/number_theory_advanced.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
bool aks_is_prime(std::uint64_t n) {
  bool out = false;
  base::check(datamunge_algorithms_aks_is_prime(n, &out));
  return out;
}
} // namespace datamunge::algorithms
