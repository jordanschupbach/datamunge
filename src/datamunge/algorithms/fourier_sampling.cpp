/// @file fourier_sampling.cpp
/// @brief C++ wrappers over the C Fourier sampling API (fourier_sampling.h).

#include <datamunge/algorithms/fourier_sampling.h>
#include <datamunge/algorithms/fourier_sampling.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

std::vector<int> parity_truth_table(int n, std::size_t secret) {
  std::vector<int> f(n >= 0 && n <= 30 ? std::size_t{1} << n : 0);
  base::check(datamunge_algorithms_parity_truth_table(n, secret, f.data()));
  return f;
}

QuantumState fourier_sampling_state(const std::vector<int>& truth_table) {
  QuantumState psi(truth_table.size());
  base::check(datamunge_algorithms_fourier_sampling_state(truth_table.data(), truth_table.size(),
                                                          quantum_detail::c(psi)));
  return psi;
}

std::vector<double> walsh_spectrum(const std::vector<int>& truth_table) {
  std::vector<double> F(truth_table.size());
  base::check(datamunge_algorithms_walsh_spectrum(truth_table.data(), truth_table.size(), F.data()));
  return F;
}

std::vector<std::size_t> measure_shots(const QuantumState& state, std::size_t shots, std::uint64_t seed) {
  std::vector<std::size_t> out(shots);
  base::check(datamunge_algorithms_measure_shots(quantum_detail::c(state), state.size(), shots, seed, out.data()));
  return out;
}

std::size_t bernstein_vazirani_classical(int n, const std::function<int(std::size_t)>& oracle) {
  std::size_t s = 0;
  auto call = [](void* user, std::size_t x, int* out) {
    return base::guard([&] { *out = (*static_cast<const std::function<int(std::size_t)>*>(user))(x); });
  };
  base::check(datamunge_algorithms_bernstein_vazirani_classical(
      n, call, const_cast<void*>(static_cast<const void*>(&oracle)), &s));
  return s;
}

}  // namespace datamunge::algorithms
