/// @file binary_gcd.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/binary_gcd.h).
#include <datamunge/algorithms/binary_gcd.h>
#include <datamunge/algorithms/binary_gcd.hpp>

#include <memory>

namespace datamunge::algorithms {
std::uint64_t binary_gcd(std::uint64_t a,std::uint64_t b) {
  return datamunge_algorithms_binary_gcd(a,b);
}

BinaryGcdTrace binary_gcd_trace(std::uint64_t a,std::uint64_t b) {
  const auto c=std::make_unique<datamunge_algorithms_BinaryGcdTrace>();
  datamunge_algorithms_binary_gcd_trace(a,b,c.get());
  BinaryGcdTrace trace;
  trace.gcd=c->gcd;
  trace.common_twos=c->common_twos;
  trace.initial_odd_a=c->initial_odd_a;
  trace.steps.reserve(c->step_count);
  for (std::size_t k=0;k<c->step_count;++k)
    trace.steps.push_back({c->steps[k].smaller_odd,c->steps[k].larger_odd,c->steps[k].difference,c->steps[k].removed_twos});
  return trace;
}
} // namespace datamunge::algorithms
